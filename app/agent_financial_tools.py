"""Read-only, evidence-backed financial tools for the chat agent.

This module reads completed SQLite inventories/mappings. It never starts
extraction, mapping, Qdrant search, or a provider request.
"""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Any

from app.accounting_basis_models import AccountingBasisQualification
from app.analysis_models import AnalysisRequest
from app.analysis_service import analyze_financials
from app.concept_models import ConceptMappingRun
from app.fact_repository import FactRepository, FactResolution, company_id_for_name
from app.fact_store import FactVerificationStatus
from app.financial_facts import AccountingBasis, ConsolidationScope, DataStatus, FinancialConcept, FinancialFact
from app.financial_metrics import METRIC_DEFINITIONS, MetricName
from app import financial_metrics
from app.knowledge_compatibility import convert_mapping_run_to_financial_facts
from app.statement_extraction import DEFAULT_KNOWLEDGE_DATABASE
from app.statement_models import (ReportedAccountingBasis, ReportedConsolidationScope,
                                  StatementInventory, UnitKind, ValidationStatus)


class KnowledgeSnapshot:
    """One request-scoped view; knowledge and v4 are never blended for a company."""

    def __init__(self, inventories: list[StatementInventory], facts: list[FinancialFact],
                 issues: dict[tuple[str, int, FinancialConcept], list[str]],
                 production: FactRepository | None = None,
                 qualifications: dict[str, AccountingBasisQualification] | None = None) -> None:
        self.inventories = inventories
        self.facts = facts
        self.issues = issues
        self.production = production or FactRepository()
        self.qualifications = qualifications or {}
        self.by_key: dict[tuple[str, int, FinancialConcept], list[FinancialFact]] = defaultdict(list)
        self.knowledge_companies = {company_id_for_name(item.company) for item in inventories}
        for fact in facts:
            self.by_key[(company_id_for_name(fact.company), fact.fiscal_period.fiscal_year, fact.concept)].append(fact)

    def coverage(self) -> dict[str, tuple[str, list[int]]]:
        coverage = dict(self.production.coverage())
        for item in self.inventories:
            key = company_id_for_name(item.company)
            name, years = coverage.get(key, (item.company, []))
            coverage[key] = (name, sorted(set(years) | {item.reporting_year}))
        return coverage

    def origin(self, company_id: str) -> str:
        return "sqlite_knowledge" if company_id in self.knowledge_companies else "v4_fallback"

    def resolve(self, company_id: str, fiscal_year: int, concept: FinancialConcept, *,
                accounting_basis: AccountingBasis, consolidation_scope: ConsolidationScope) -> FactResolution:
        if company_id not in self.knowledge_companies:
            return self.production.resolve(company_id, fiscal_year, concept,
                                           accounting_basis=accounting_basis,
                                           consolidation_scope=consolidation_scope)
        key = (company_id, fiscal_year, concept)
        candidates = [fact for fact in self.by_key.get(key, ())
                      if fact.accounting_basis == accounting_basis
                      and fact.consolidation_scope == consolidation_scope
                      and fact.status == DataStatus.AVAILABLE]
        if not candidates:
            reasons = tuple(self.issues.get(key, ())) or ("no verified SQLite mapping",)
            status = (DataStatus.AMBIGUOUS if any("ambiguous" in reason or "conflict" in reason
                                                  for reason in reasons) else DataStatus.MISSING)
            return FactResolution(status, None, None, reasons)
        identities = {(fact.normalized_value(), fact.currency, fact.attribution_scope,
                       fact.fiscal_period) for fact in candidates}
        if len(identities) != 1:
            return FactResolution(DataStatus.AMBIGUOUS, None, None,
                                  ("verified SQLite mappings conflict",))
        candidate = sorted(candidates, key=lambda fact: (
            fact.source_document_year == fiscal_year, fact.source_document_year, fact.fact_id
        ), reverse=True)[0]
        old = self.production.resolve(company_id, fiscal_year, concept,
                                      accounting_basis=accounting_basis,
                                      consolidation_scope=consolidation_scope)
        if old.status == DataStatus.AVAILABLE and old.fact is not None and (
            old.fact.normalized_value(), old.fact.currency, old.fact.attribution_scope,
            old.fact.fiscal_period
        ) != (candidate.normalized_value(), candidate.currency, candidate.attribution_scope,
              candidate.fiscal_period):
            return FactResolution(DataStatus.AMBIGUOUS, None, None,
                                  ("SQLite and v4 verified facts conflict",))
        return FactResolution(DataStatus.AVAILABLE, candidate, FactVerificationStatus.VERIFIED)


def load_snapshot(database: Path = DEFAULT_KNOWLEDGE_DATABASE,
                  production: FactRepository | None = None) -> KnowledgeSnapshot:
    """Read only completed, exact-version mapping records from SQLite."""
    if not database.is_file():
        return KnowledgeSnapshot([], [], {}, production)
    connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "SELECT inventory_json FROM extraction_runs WHERE status = 'completed' "
            "AND inventory_json IS NOT NULL ORDER BY completed_at, created_at, run_id"
        ).fetchall()
        latest: dict[tuple[str, str], StatementInventory] = {}
        for (payload,) in rows:
            inventory = StatementInventory.model_validate_json(payload)
            latest[(inventory.document_id, inventory.statement_type.value)] = inventory
        facts: list[FinancialFact] = []
        issues: dict[tuple[str, int, FinancialConcept], list[str]] = defaultdict(list)
        qualifications: dict[str, AccountingBasisQualification] = {}
        for inventory in latest.values():
            mapping_row = connection.execute(
                "SELECT result_json FROM concept_mapping_runs WHERE status = 'completed' "
                "AND result_json IS NOT NULL AND statement_id = ? AND statement_source_sha256 = ? "
                "ORDER BY completed_at DESC, created_at DESC, mapping_run_id DESC LIMIT 1",
                (inventory.statement_id, inventory.source_sha256),
            ).fetchone()
            if mapping_row is None:
                continue
            mapping = ConceptMappingRun.model_validate_json(mapping_row[0])
            qualification_row = connection.execute(
                "SELECT result_json FROM accounting_basis_qualification_runs "
                "WHERE statement_id = ? AND statement_source_sha256 = ? "
                "AND validation_status = 'validated' ORDER BY created_at DESC, qualification_id DESC LIMIT 1",
                (inventory.statement_id, inventory.source_sha256),
            ).fetchone()
            qualification = (AccountingBasisQualification.model_validate_json(qualification_row[0])
                             if qualification_row else None)
            if qualification is not None:
                qualifications[inventory.statement_id] = qualification
            converted = convert_mapping_run_to_financial_facts(
                inventory, mapping, accounting_basis_qualification=qualification
            )
            facts.extend(converted.facts)
            for issue in converted.issues:
                relevant_concepts = ([issue.concept_id] if issue.concept_id else [])
                if issue.code == "mapping_ambiguous" and issue.reported_measure_id:
                    source_mapping = next((item for item in mapping.mappings
                                           if item.reported_measure_id == issue.reported_measure_id), None)
                    if source_mapping:
                        relevant_concepts.extend(source_mapping.alternative_concept_ids)
                measure = next((item for item in inventory.measures
                                if item.reported_measure_id == issue.reported_measure_id), None)
                years = ([issue.fiscal_year] if issue.fiscal_year else
                         [value.fiscal_year for value in measure.values] if measure else
                         [inventory.reporting_year])
                for concept_id in relevant_concepts:
                    if concept_id in FinancialConcept._value2member_map_:
                        for year in years:
                            key = (company_id_for_name(inventory.company), year,
                                   FinancialConcept(concept_id))
                            issues[key].append(issue.code)
    finally:
        connection.close()
    return KnowledgeSnapshot(list(latest.values()), facts, issues, production,
                             qualifications)


def _fact_payload(fact: FinancialFact, origin: str) -> dict[str, Any]:
    return {
        "fact_id": fact.fact_id, "concept": fact.concept.value,
        "company": fact.company, "fiscal_year": fact.fiscal_period.fiscal_year,
        "period": fact.fiscal_period.model_dump(mode="json"),
        "value": str(fact.value), "normalized_value": str(fact.normalized_value()),
        "currency": fact.currency, "scale": fact.scale.value if fact.scale else None,
        "accounting_basis": fact.accounting_basis.value,
        "consolidation_scope": fact.consolidation_scope.value,
        "attribution_scope": fact.attribution_scope.value,
        "origin": origin,
        "provenance": [source.model_dump(mode="json") for source in fact.provenance],
    }


def _availability(status: DataStatus, issues: tuple[str, ...]) -> str:
    if status == DataStatus.AMBIGUOUS:
        return "ambiguous"
    if status == DataStatus.AVAILABLE:
        return "verified"
    if any("not_verified" in issue or "unverified" in issue for issue in issues):
        return "unverified"
    return status.value


def get_validated_measures(company_id: str, fiscal_years: list[int],
                           concepts: list[FinancialConcept], *,
                           snapshot: KnowledgeSnapshot | None = None) -> dict[str, Any]:
    view = snapshot or load_snapshot()
    results = []
    for year in fiscal_years:
        for concept in concepts:
            resolution = view.resolve(company_id, year, concept,
                                      accounting_basis=AccountingBasis.IFRS,
                                      consolidation_scope=ConsolidationScope.CONSOLIDATED)
            results.append({"concept": concept.value, "fiscal_year": year,
                            "status": resolution.status.value,
                            "availability": _availability(resolution.status, resolution.issues),
                            "verification_status": resolution.verification_status.value if resolution.verification_status else None,
                            "origin": view.origin(company_id),
                            "fact": _fact_payload(resolution.fact, view.origin(company_id))
                            if resolution.status == DataStatus.AVAILABLE and resolution.fact else None,
                            "issues": list(resolution.issues)})
    return {"company_id": company_id, "measures": results}


def compare_financial_periods(company_id: str, prior_year: int, current_year: int,
                              concepts: list[FinancialConcept], *,
                              snapshot: KnowledgeSnapshot | None = None) -> dict[str, Any]:
    """Reconcile same-concept period movements from verified, compatible facts.

    A movement is arithmetic, not an explanation of the underlying cause. In
    particular, a loss-to-profit reversal has no meaningful growth percentage.
    """
    view = snapshot or load_snapshot()
    changes: list[dict[str, Any]] = []
    for concept in concepts:
        prior = view.resolve(company_id, prior_year, concept,
                             accounting_basis=AccountingBasis.IFRS,
                             consolidation_scope=ConsolidationScope.CONSOLIDATED)
        current = view.resolve(company_id, current_year, concept,
                               accounting_basis=AccountingBasis.IFRS,
                               consolidation_scope=ConsolidationScope.CONSOLIDATED)
        facts = (prior.fact, current.fact)
        issues = [*prior.issues, *current.issues]
        status = "available"
        if any(resolution.status != DataStatus.AVAILABLE or resolution.fact is None
               for resolution in (prior, current)):
            status = "ambiguous" if any(resolution.status == DataStatus.AMBIGUOUS
                                        for resolution in (prior, current)) else "missing"
        elif not (facts[0].currency == facts[1].currency
                  and facts[0].scale == facts[1].scale
                  and facts[0].accounting_basis == facts[1].accounting_basis
                  and facts[0].consolidation_scope == facts[1].consolidation_scope
                  and facts[0].attribution_scope == facts[1].attribution_scope
                  and facts[0].fiscal_period.period_type == facts[1].fiscal_period.period_type):
            status = "not_comparable"
            issues.append("period_inputs_not_comparable")
        delta = (facts[1].normalized_value() - facts[0].normalized_value()
                 if status == "available" else None)
        prior_value = facts[0].normalized_value() if facts[0] else None
        current_value = facts[1].normalized_value() if facts[1] else None
        change_kind = ("reversal" if prior_value is not None and current_value is not None
                       and prior_value < 0 < current_value else "ordinary")
        percent = (delta / prior_value * 100 if delta is not None
                   and prior_value is not None and prior_value > 0 else None)
        changes.append({
            "concept": concept.value, "status": status,
            "prior": _fact_payload(facts[0], view.origin(company_id)) if facts[0] else None,
            "current": _fact_payload(facts[1], view.origin(company_id)) if facts[1] else None,
            "absolute_change": (str(facts[1].value - facts[0].value)
                                if delta is not None else None),
            "absolute_change_normalized": str(delta) if delta is not None else None,
            "percentage_change": str(percent) if percent is not None else None,
            "display_percentage_change": (str(percent.quantize(Decimal("0.01")))
                                          if percent is not None else None),
            "change_kind": change_kind if status == "available" else None,
            "issues": issues,
        })
    return {"company_id": company_id, "prior_year": prior_year,
            "current_year": current_year, "changes": changes,
            "interpretation_limit": "Arithmetic movements are not a causal bridge; investigate report notes before attributing drivers."}


def explore_financial_statements(company_id: str, reporting_year: int, statement_type: str,
                                 *, snapshot: KnowledgeSnapshot | None = None) -> dict[str, Any]:
    view = snapshot or load_snapshot()
    statements = [item for item in view.inventories
                  if company_id_for_name(item.company) == company_id
                  and item.reporting_year == reporting_year
                  and item.statement_type.value == statement_type]
    output = []
    for item in statements:
        spans = {span.evidence_span_id: span for span in item.evidence_spans}
        rows = []
        for measure in sorted(item.measures, key=lambda row: row.row_order):
            rows.append({
                "reported_measure_id": measure.reported_measure_id,
                "label": measure.original_label, "row_order": measure.row_order,
                "presentation": measure.presentation.value,
                "attribution": measure.attribution.value,
                "validation_status": measure.validation_status.value,
                "values": [{"fiscal_year": value.fiscal_year,
                            "value": value.parsed_decimal if (
                                value.validation_status.value == "validated"
                                and measure.validation_status.value == "validated") else None,
                            "validation_status": value.validation_status.value,
                            "currency": value.currency, "scale": value.scale.value if value.scale else None,
                            "page_numbers": list(range(spans[value.evidence_span_id].page_start,
                                                       spans[value.evidence_span_id].page_end + 1))
                            if value.evidence_span_id in spans else [],
                            "evidence": ({"chunk_id": spans[value.evidence_span_id].chunk_id,
                                          "source_filename": item.source_filename,
                                          "page_numbers": list(range(spans[value.evidence_span_id].page_start,
                                                                     spans[value.evidence_span_id].page_end + 1)),
                                          "section_path": [item.statement_title],
                                          "evidence_text": spans[value.evidence_span_id].exact_text}
                                         if value.evidence_span_id in spans else None)}
                           for value in measure.values],
            })
        output.append({"statement_id": item.statement_id, "document_id": item.document_id,
                       "source_filename": item.source_filename, "statement_title": item.statement_title,
                       "accounting_basis": item.accounting_basis.value,
                       "consolidation_scope": item.consolidation_scope.value,
                       "validation_status": item.validation_status.value,
                       "semantic_mapping": "not_assessed_by_this_tool",
                       "page_numbers": list(range(item.page_start, item.page_end + 1)),
                       "rows": rows[:60], "omitted_rows": max(0, len(rows) - 60)})
    return {"company_id": company_id, "reporting_year": reporting_year,
            "statement_type": statement_type, "statements": output}


def reconcile_statement_rows(company_id: str, reporting_year: int,
                             target_measure_id: str, component_measure_ids: list[str], *,
                             snapshot: KnowledgeSnapshot | None = None) -> dict[str, Any]:
    """Test an exact arithmetic bridge across validated comparative statement rows.

    The model chooses the proposed row relationship. Python admits only exact
    source-bound values with matching periods/units and verifies each subtotal.
    A balanced bridge is accounting arithmetic, never proof of an economic cause.
    """
    view = snapshot or load_snapshot()
    selected = [item for item in view.inventories
                if company_id_for_name(item.company) == company_id
                and item.reporting_year == reporting_year
                and item.statement_type.value == "consolidated_income_statement"]
    unavailable = {"company_id": company_id, "reporting_year": reporting_year,
                   "status": "unavailable", "target": None, "components": [],
                   "residuals": {}, "issues": [],
                   "interpretation_limit": "A balanced accounting subtotal is not proof of an economic cause."}
    if len(selected) != 1:
        return {**unavailable, "issues": ["statement_not_unique_or_missing"]}
    statement = selected[0]
    qualification = view.qualifications.get(statement.statement_id)
    basis_verified = (statement.accounting_basis == ReportedAccountingBasis.IFRS
                      or (qualification is not None
                          and qualification.validation_status == ValidationStatus.VALIDATED
                          and qualification.accounting_basis == ReportedAccountingBasis.IFRS
                          and qualification.statement_source_sha256 == statement.source_sha256))
    if (statement.validation_status != ValidationStatus.VALIDATED
            or statement.consolidation_scope != ReportedConsolidationScope.CONSOLIDATED
            or not basis_verified):
        return {**unavailable, "issues": ["statement_scope_or_basis_unverified"]}
    rows = {row.reported_measure_id: row for row in statement.measures}
    def resolve_row(identifier: str):
        if identifier in rows:
            return rows[identifier]
        matches = [row for row in statement.measures
                   if row.original_label.strip().casefold() == identifier.strip().casefold()]
        return matches[0] if len(matches) == 1 else None
    requested = [resolve_row(identifier) for identifier in
                 [target_measure_id, *component_measure_ids]]
    if (any(row is None for row in requested)
            or len({row.reported_measure_id for row in requested}) != len(requested)):
        return {**unavailable, "issues": ["row_identity_invalid"]}
    spans = {span.evidence_span_id: span for span in statement.evidence_spans}
    serialized: list[dict[str, Any]] = []
    period_signatures: dict[int, set[tuple[Any, ...]]] = defaultdict(set)
    for row in requested:
        row_id = row.reported_measure_id
        if row.validation_status != ValidationStatus.VALIDATED or row.unit_kind != UnitKind.MONETARY:
            return {**unavailable, "issues": ["row_unverified_or_nonmonetary"]}
        values = []
        for value in row.values:
            span = spans.get(value.evidence_span_id)
            if (value.validation_status != ValidationStatus.VALIDATED
                    or value.parsed_decimal is None or span is None or not span.chunk_id):
                return {**unavailable, "issues": ["value_or_provenance_unverified"]}
            period_signatures[value.fiscal_year].add((
                value.period_start, value.period_end, value.period_type,
                value.currency, value.scale))
            values.append({
                "fiscal_year": value.fiscal_year, "value": value.parsed_decimal,
                "currency": value.currency,
                "scale": value.scale.value if value.scale else None,
                "evidence": {"chunk_id": span.chunk_id,
                             "source_filename": statement.source_filename,
                             "page_numbers": list(range(span.page_start, span.page_end + 1)),
                             "section_path": [statement.statement_title],
                             "evidence_text": span.exact_text},
            })
        if len(values) != 2 or len({value["fiscal_year"] for value in values}) != 2:
            return {**unavailable, "issues": ["comparative_values_missing"]}
        serialized.append({"reported_measure_id": row_id, "label": row.original_label,
                           "values": sorted(values, key=lambda item: item["fiscal_year"])})
    years = {value["fiscal_year"] for value in serialized[0]["values"]}
    if (len(years) != 2 or reporting_year not in years
            or any({value["fiscal_year"] for value in row["values"]} != years
                   for row in serialized)
            or any(len(signatures) != 1 for signatures in period_signatures.values())
            or len({next(iter(signatures))[3:] for signatures in period_signatures.values()}) != 1):
        return {**unavailable, "issues": ["period_or_units_not_comparable"]}
    residuals = {}
    for year in sorted(years):
        target = Decimal(next(value["value"] for value in serialized[0]["values"]
                              if value["fiscal_year"] == year))
        components = sum(Decimal(next(value["value"] for value in row["values"]
                                      if value["fiscal_year"] == year))
                         for row in serialized[1:])
        residuals[year] = str(target - components)
    for row in serialized:
        row["change"] = str(Decimal(row["values"][1]["value"])
                            - Decimal(row["values"][0]["value"]))
    return {"company_id": company_id, "reporting_year": reporting_year,
            "status": "reconciled" if all(Decimal(value) == 0 for value in residuals.values())
            else "partial", "target": serialized[0], "components": serialized[1:],
            "residuals": residuals, "issues": [] if all(Decimal(value) == 0
                                                        for value in residuals.values())
            else ["nonzero_residual"],
            "interpretation_limit": "A balanced accounting subtotal is not proof of an economic cause."}


_METRIC_FUNCTIONS = {
    MetricName.REVENUE_GROWTH: financial_metrics.calculate_revenue_growth,
    MetricName.OPERATING_MARGIN: financial_metrics.calculate_operating_margin,
    MetricName.NET_MARGIN: financial_metrics.calculate_net_margin,
    MetricName.ROA: financial_metrics.calculate_roa,
    MetricName.ROE: financial_metrics.calculate_roe,
    MetricName.DEBT_RATIO: financial_metrics.calculate_debt_ratio,
    MetricName.DEBT_TO_EQUITY: financial_metrics.calculate_debt_to_equity,
    MetricName.CURRENT_RATIO: financial_metrics.calculate_current_ratio,
    MetricName.OPERATING_CASH_FLOW_MARGIN: financial_metrics.calculate_operating_cash_flow_margin,
    MetricName.OPERATING_CASH_FLOW_MARGIN: financial_metrics.calculate_operating_cash_flow_margin,
}


def calculate_financial_ratio(company_id: str, fiscal_year: int, metric_name: MetricName,
                              *, snapshot: KnowledgeSnapshot | None = None) -> dict[str, Any]:
    view = snapshot or load_snapshot()
    definition = METRIC_DEFINITIONS[metric_name]
    inputs = []
    input_details = []
    for requirement in definition.inputs:
        year = fiscal_year - 1 if requirement.name.startswith(("prior_", "opening_")) else fiscal_year
        resolved = view.resolve(company_id, year, requirement.concept,
                                accounting_basis=AccountingBasis.IFRS,
                                consolidation_scope=ConsolidationScope.CONSOLIDATED)
        inputs.append(resolved.fact if resolved.status == DataStatus.AVAILABLE else None)
        input_details.append({"name": requirement.name, "concept": requirement.concept.value,
                              "fiscal_year": year, "status": resolved.status.value,
                              "availability": _availability(resolved.status, resolved.issues),
                              "issues": list(resolved.issues)})
    result = _METRIC_FUNCTIONS[metric_name](*inputs)
    return {"company_id": company_id, "fiscal_year": fiscal_year,
            "origin": view.origin(company_id), "metric_name": metric_name.value,
            "status": result.status.value, "value": str(result.value) if result.value is not None else None,
            "unit": result.unit, "formula": result.formula,
            "formula_version": result.formula_version,
            "input_fact_ids": list(result.input_fact_ids),
            "inputs": input_details,
            "issues": [issue.code.value for issue in result.issues],
            "provenance": [source.model_dump(mode="json") for source in result.provenance]}


def compare_financials(request: AnalysisRequest, *,
                       snapshot: KnowledgeSnapshot | None = None) -> tuple[Any, KnowledgeSnapshot]:
    view = snapshot or load_snapshot()
    return analyze_financials(request, repository=view), view
