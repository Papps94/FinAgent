"""Conservative bridge from validated semantic mappings to ``FinancialFact``.

The bridge does not persist or overwrite production facts.
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal

from pydantic import BaseModel, ConfigDict

from app.accounting_basis_models import AccountingBasisQualification
from app.concept_models import ConceptMappingRun, SemanticDecision
from app.financial_facts import (
    AccountingBasis,
    AttributionScope,
    ConsolidationScope,
    DataStatus,
    FinancialConcept,
    FinancialFact,
    SourceProvenance,
)
from app.statement_models import (
    ReportedAccountingBasis,
    ReportedConsolidationScope,
    StatementInventory,
    UnitKind,
    ValidationStatus,
)


COMPATIBILITY_VERSION = "financial-knowledge-compatibility-v1"

_CONCEPT_COMPATIBILITY = {
    "revenue": (FinancialConcept.REVENUE, AttributionScope.NOT_APPLICABLE),
    "operating_profit": (
        FinancialConcept.OPERATING_PROFIT,
        AttributionScope.NOT_APPLICABLE,
    ),
    "net_income_attributable_owners": (
        FinancialConcept.NET_INCOME,
        AttributionScope.OWNERS_OF_PARENT,
    ),
    "net_income_total": (FinancialConcept.NET_INCOME_TOTAL, AttributionScope.TOTAL),
    "total_assets": (FinancialConcept.TOTAL_ASSETS, AttributionScope.TOTAL),
    "current_assets": (FinancialConcept.CURRENT_ASSETS, AttributionScope.TOTAL),
    "total_equity": (FinancialConcept.TOTAL_EQUITY, AttributionScope.TOTAL),
    "equity_attributable_to_owners": (
        FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS,
        AttributionScope.OWNERS_OF_PARENT,
    ),
    "total_liabilities": (FinancialConcept.TOTAL_LIABILITIES, AttributionScope.TOTAL),
    "current_liabilities": (FinancialConcept.CURRENT_LIABILITIES, AttributionScope.TOTAL),
    "total_debt": (FinancialConcept.TOTAL_DEBT, AttributionScope.TOTAL),
    "cash_and_cash_equivalents": (
        FinancialConcept.CASH_AND_CASH_EQUIVALENTS,
        AttributionScope.TOTAL,
    ),
    "operating_cash_flow": (FinancialConcept.OPERATING_CASH_FLOW, AttributionScope.TOTAL),
    "investing_cash_flow": (FinancialConcept.INVESTING_CASH_FLOW, AttributionScope.TOTAL),
    "financing_cash_flow": (FinancialConcept.FINANCING_CASH_FLOW, AttributionScope.TOTAL),
}

_ACCOUNTING_BASIS = {
    ReportedAccountingBasis.IFRS: AccountingBasis.IFRS,
    ReportedAccountingBasis.ADJUSTED: AccountingBasis.ADJUSTED,
    ReportedAccountingBasis.LOCAL_GAAP: AccountingBasis.LOCAL_GAAP,
    ReportedAccountingBasis.OTHER: AccountingBasis.OTHER,
}

_CONSOLIDATION_SCOPE = {
    ReportedConsolidationScope.CONSOLIDATED: ConsolidationScope.CONSOLIDATED,
    ReportedConsolidationScope.PARENT_COMPANY: ConsolidationScope.PARENT_COMPANY,
    ReportedConsolidationScope.SEGMENT: ConsolidationScope.SEGMENT,
    ReportedConsolidationScope.OTHER: ConsolidationScope.OTHER,
}


class CompatibilityIssue(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: str
    message: str
    reported_measure_id: str | None = None
    original_label: str | None = None
    concept_id: str | None = None
    fiscal_year: int | None = None


class CompatibilityCandidate(BaseModel):
    """Auditable value that may be compared but is never necessarily usable."""

    model_config = ConfigDict(frozen=True)

    reported_measure_id: str
    original_label: str
    concept: FinancialConcept
    fiscal_year: int
    normalized_value: Decimal | None
    eligible: bool
    exclusion_issues: tuple[str, ...] = ()


class CompatibilityResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    compatibility_version: str = COMPATIBILITY_VERSION
    company: str
    reporting_year: int
    statement_id: str
    mapping_run_id: str
    accounting_basis_qualification_id: str | None = None
    facts: tuple[FinancialFact, ...] = ()
    candidates: tuple[CompatibilityCandidate, ...] = ()
    issues: tuple[CompatibilityIssue, ...] = ()


def compatibility_issues_by_key(
    result: CompatibilityResult,
    inventory: StatementInventory,
    mapping_run: ConceptMappingRun,
) -> dict[tuple[str, int, FinancialConcept], list[str]]:
    """Identify exact fact identities whose knowledge candidates need review.

    All consumers use the same interpretation of bridge exclusions, including
    ambiguous semantic alternatives that do not produce an eligible candidate.
    """
    from app.fact_repository import company_id_for_name

    company_id = company_id_for_name(inventory.company)
    issues: dict[tuple[str, int, FinancialConcept], list[str]] = defaultdict(list)
    for candidate in getattr(result, "candidates", ()):
        if not candidate.eligible:
            issues[(company_id, candidate.fiscal_year, candidate.concept)].extend(
                candidate.exclusion_issues or ("candidate_not_verified",)
            )
    mappings = {item.reported_measure_id: item
                for item in getattr(mapping_run, "mappings", ())}
    measures = {item.reported_measure_id: item
                for item in getattr(inventory, "measures", ())}
    for issue in result.issues:
        concepts = [issue.concept_id] if issue.concept_id else []
        mapping = mappings.get(issue.reported_measure_id)
        if issue.code == "mapping_ambiguous" and mapping is not None:
            concepts.extend(mapping.alternative_concept_ids)
        measure = measures.get(issue.reported_measure_id)
        years = ([issue.fiscal_year] if issue.fiscal_year is not None else
                 [value.fiscal_year for value in measure.values] if measure else
                 [inventory.reporting_year])
        for concept_id in concepts:
            resolved = _CONCEPT_COMPATIBILITY.get(concept_id or "")
            concept = (resolved[0] if resolved else
                       FinancialConcept(concept_id)
                       if concept_id in FinancialConcept._value2member_map_ else None)
            if concept is not None:
                for year in years:
                    issues[(company_id, year, concept)].append(issue.code)
    return {key: list(dict.fromkeys(values)) for key, values in issues.items()}


def _fact_id(mapping_id: str, reported_value_id: str) -> str:
    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"finagent://shadow-financial-fact/{COMPATIBILITY_VERSION}/{mapping_id}/{reported_value_id}",
        )
    )


def _provenance(
    inventory: StatementInventory,
    evidence_span_ids: tuple[str, ...],
) -> tuple[SourceProvenance, ...] | None:
    spans = {span.evidence_span_id: span for span in inventory.evidence_spans}
    sources: list[SourceProvenance] = []
    seen: set[tuple[object, ...]] = set()
    for span_id in evidence_span_ids:
        span = spans.get(span_id)
        if span is None or not span.chunk_id:
            return None
        key = (
            span.chunk_id,
            span.page_start,
            span.page_end,
            span.exact_text,
        )
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            SourceProvenance(
                chunk_id=span.chunk_id,
                source_filename=inventory.source_filename,
                page_numbers=tuple(range(span.page_start, span.page_end + 1)),
                section_path=(inventory.statement_title,),
                evidence_text=span.exact_text,
            )
        )
    return tuple(sources) or None


def convert_mapping_run_to_financial_facts(
    inventory: StatementInventory,
    mapping_run: ConceptMappingRun,
    *,
    accounting_basis_qualification: AccountingBasisQualification | None = None,
) -> CompatibilityResult:
    """Convert only fully validated, compatible mappings and values."""

    issues: list[CompatibilityIssue] = []
    facts: list[FinancialFact] = []
    if mapping_run.statement_id != inventory.statement_id:
        return CompatibilityResult(
            company=inventory.company,
            reporting_year=inventory.reporting_year,
            statement_id=inventory.statement_id,
            mapping_run_id=mapping_run.run_id,
            issues=(
                CompatibilityIssue(
                    code="statement_id_mismatch",
                    message="The mapping run does not reference this statement inventory.",
                ),
            ),
        )
    if mapping_run.statement_source_sha256 != inventory.source_sha256:
        return CompatibilityResult(
            company=inventory.company,
            reporting_year=inventory.reporting_year,
            statement_id=inventory.statement_id,
            mapping_run_id=mapping_run.run_id,
            issues=(
                CompatibilityIssue(
                    code="statement_source_hash_mismatch",
                    message="The mapping source hash does not match the statement inventory.",
                ),
            ),
        )

    basis = _ACCOUNTING_BASIS.get(inventory.accounting_basis)
    qualification_id: str | None = None
    qualification_provenance: tuple[SourceProvenance, ...] = ()
    if basis is None and accounting_basis_qualification is not None:
        qualification = accounting_basis_qualification
        identity_matches = (
            qualification.statement_id == inventory.statement_id
            and qualification.statement_source_sha256 == inventory.source_sha256
            and qualification.company.casefold() == inventory.company.casefold()
            and qualification.reporting_year == inventory.reporting_year
        )
        if (
            identity_matches
            and qualification.validation_status == ValidationStatus.VALIDATED
        ):
            basis = _ACCOUNTING_BASIS.get(qualification.accounting_basis)
            if basis is not None:
                qualification_id = qualification.qualification_id
                qualification_provenance = tuple(
                    SourceProvenance(
                        chunk_id=chunk_id,
                        source_filename=evidence.source_filename,
                        page_numbers=(evidence.page_number,),
                        section_path=("Accounting basis qualification",),
                        evidence_text=evidence.exact_text,
                    )
                    for evidence in qualification.evidence
                    for chunk_id in evidence.chunk_ids
                )
        if basis is None:
            issues.append(
                CompatibilityIssue(
                    code="accounting_basis_qualification_incompatible",
                    message=(
                        "The accounting-basis qualification is not validated for "
                        "this exact statement version."
                    ),
                )
            )
    scope = _CONSOLIDATION_SCOPE.get(inventory.consolidation_scope)
    measures = {
        measure.reported_measure_id: measure for measure in inventory.measures
    }
    candidates: dict[tuple[FinancialConcept, int], list[FinancialFact]] = defaultdict(list)

    for mapping in mapping_run.mappings:
        if mapping.concept_id not in _CONCEPT_COMPATIBILITY:
            if (
                mapping.decision == SemanticDecision.AMBIGUOUS
                and set(mapping.alternative_concept_ids) & set(_CONCEPT_COMPATIBILITY)
            ):
                issues.append(
                    CompatibilityIssue(
                        code="mapping_ambiguous",
                        message=(
                            "The reported measure has multiple possible standardized "
                            "concepts and cannot be used in calculations."
                        ),
                        reported_measure_id=mapping.reported_measure_id,
                        original_label=mapping.original_label,
                    )
                )
            continue
        issue_context = {
            "reported_measure_id": mapping.reported_measure_id,
            "original_label": mapping.original_label,
            "concept_id": mapping.concept_id,
        }
        if (
            mapping.decision != SemanticDecision.EQUIVALENT
            or mapping.validation_status != ValidationStatus.VALIDATED
        ):
            issues.append(
                CompatibilityIssue(
                    code="mapping_not_verified",
                    message="The semantic mapping is not validated and equivalent.",
                    **issue_context,
                )
            )
            continue
        measure = measures.get(mapping.reported_measure_id)
        if measure is None:
            issues.append(
                CompatibilityIssue(
                    code="reported_measure_not_found",
                    message="The mapped reported measure is missing from the inventory.",
                    **issue_context,
                )
            )
            continue
        if measure.validation_status != ValidationStatus.VALIDATED:
            issues.append(
                CompatibilityIssue(
                    code="source_measure_not_verified",
                    message="The source reported measure is not validated.",
                    **issue_context,
                )
            )
            continue
        if measure.unit_kind != UnitKind.MONETARY:
            issues.append(
                CompatibilityIssue(
                    code="unsupported_unit_kind",
                    message="Only monetary reported measures can become financial facts.",
                    **issue_context,
                )
            )
            continue
        if basis is None:
            issues.append(
                CompatibilityIssue(
                    code="accounting_basis_unverified",
                    message="The statement accounting basis is unknown or unsupported.",
                    **issue_context,
                )
            )
            continue
        if scope is None or scope == ConsolidationScope.SEGMENT:
            issues.append(
                CompatibilityIssue(
                    code="consolidation_scope_incompatible",
                    message="The statement consolidation scope is unknown or incompatible.",
                    **issue_context,
                )
            )
            continue
        provenance = _provenance(inventory, mapping.evidence_span_ids)
        if provenance is None:
            issues.append(
                CompatibilityIssue(
                    code="provenance_incomplete",
                    message="Exact evidence with chunk and page provenance is required.",
                    **issue_context,
                )
            )
            continue

        concept, attribution = _CONCEPT_COMPATIBILITY[mapping.concept_id]
        for value in measure.values:
            if (
                value.validation_status != ValidationStatus.VALIDATED
                or value.parsed_decimal is None
                or value.currency is None
                or value.scale is None
            ):
                issues.append(
                    CompatibilityIssue(
                        code="reported_value_not_verified",
                        message="The reported value is not fully validated and normalized.",
                        fiscal_year=value.fiscal_year,
                        **issue_context,
                    )
                )
                continue
            fact = FinancialFact(
                fact_id=_fact_id(mapping.mapping_id, value.reported_value_id),
                concept=concept,
                company=inventory.company,
                fiscal_period={
                    "fiscal_year": value.fiscal_year,
                    "start_date": value.period_start,
                    "end_date": value.period_end,
                    "period_type": value.period_type,
                },
                value=value.parsed_decimal,
                currency=value.currency,
                scale=value.scale,
                accounting_basis=basis,
                consolidation_scope=scope,
                attribution_scope=attribution,
                source_document_year=inventory.reporting_year,
                status=DataStatus.AVAILABLE,
                provenance=provenance + qualification_provenance,
            )
            candidates[(concept, value.fiscal_year)].append(fact)

    for (concept, fiscal_year), matched in sorted(
        candidates.items(), key=lambda item: (item[0][0].value, item[0][1])
    ):
        if len(matched) == 1:
            facts.append(matched[0])
            continue
        issues.append(
            CompatibilityIssue(
                code="multiple_compatible_facts",
                message="Multiple verified mappings resolve to the same concept and fiscal year.",
                concept_id=concept.value,
                fiscal_year=fiscal_year,
            )
        )

    issues_by_measure: dict[str, list[CompatibilityIssue]] = defaultdict(list)
    for issue in issues:
        if issue.reported_measure_id:
            issues_by_measure[issue.reported_measure_id].append(issue)
    fact_keys = {
        (fact.concept, fact.fiscal_period.fiscal_year): fact for fact in facts
    }
    audit_candidates: list[CompatibilityCandidate] = []
    for mapping in mapping_run.mappings:
        compatible = _CONCEPT_COMPATIBILITY.get(mapping.concept_id or "")
        measure = measures.get(mapping.reported_measure_id)
        if compatible is None or measure is None:
            continue
        concept, _ = compatible
        for value in measure.values:
            normalized_value = None
            if value.parsed_decimal is not None and value.scale is not None:
                normalized_value = Decimal(value.parsed_decimal) * value.scale.multiplier
            key = (concept, value.fiscal_year)
            exclusion = tuple(
                dict.fromkeys(
                    issue.code
                    for issue in issues_by_measure[mapping.reported_measure_id]
                    if issue.fiscal_year is None or issue.fiscal_year == value.fiscal_year
                )
            )
            if key not in fact_keys and not exclusion:
                exclusion = ("candidate_not_selected",)
            audit_candidates.append(
                CompatibilityCandidate(
                    reported_measure_id=mapping.reported_measure_id,
                    original_label=mapping.original_label,
                    concept=concept,
                    fiscal_year=value.fiscal_year,
                    normalized_value=normalized_value,
                    eligible=key in fact_keys and not exclusion,
                    exclusion_issues=exclusion,
                )
            )

    return CompatibilityResult(
        company=inventory.company,
        reporting_year=inventory.reporting_year,
        statement_id=inventory.statement_id,
        mapping_run_id=mapping_run.run_id,
        accounting_basis_qualification_id=qualification_id,
        facts=tuple(sorted(facts, key=lambda fact: (fact.fiscal_period.fiscal_year, fact.concept.value))),
        candidates=tuple(
            sorted(
                audit_candidates,
                key=lambda candidate: (candidate.fiscal_year, candidate.concept.value),
            )
        ),
        issues=tuple(issues),
    )


@dataclass(frozen=True)
class ShadowFactRepository:
    facts: tuple[FinancialFact, ...]

    def resolve(
        self, company: str, fiscal_year: int, concept: FinancialConcept
    ) -> FinancialFact | None:
        matched = [
            fact
            for fact in self.facts
            if fact.company.casefold() == company.casefold()
            and fact.fiscal_period.fiscal_year == fiscal_year
            and fact.concept == concept
            and fact.status == DataStatus.AVAILABLE
        ]
        return matched[0] if len(matched) == 1 else None
