"""Read-only shadow comparison of production v4 and mapped SQLite knowledge."""

from __future__ import annotations

import argparse
import json
from decimal import Decimal
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from app.concept_models import ConceptMappingRun
from app.fact_repository import FactRepository, company_id_for_name
from app.financial_facts import (
    AccountingBasis,
    ConsolidationScope,
    DataStatus,
    FinancialConcept,
    FinancialFact,
)
from app.financial_knowledge_store import FinancialKnowledgeStore
from app.financial_metrics import (
    MetricName,
    MetricResult,
    calculate_net_margin,
    calculate_operating_margin,
    calculate_revenue_growth,
)
from app.knowledge_compatibility import (
    CompatibilityCandidate,
    CompatibilityIssue,
    ShadowFactRepository,
    convert_mapping_run_to_financial_facts,
)
from app.statement_extraction import DEFAULT_KNOWLEDGE_DATABASE
from app.statement_models import StatementType


SHADOW_REPORT_VERSION = "financial-knowledge-shadow-v1"


class ComparisonOutcome(str, Enum):
    MATCH = "match"
    VALUE_MISMATCH = "value_mismatch"
    PRODUCTION_ONLY = "production_only"
    SHADOW_ONLY = "shadow_only"
    BOTH_UNAVAILABLE = "both_unavailable"
    STATUS_MISMATCH = "status_mismatch"


class ShadowFactComparison(BaseModel):
    model_config = ConfigDict(frozen=True)

    company: str
    fiscal_year: int
    concept: FinancialConcept
    production_status: DataStatus
    shadow_status: DataStatus
    production_normalized_value: Decimal | None = None
    shadow_normalized_value: Decimal | None = None
    shadow_candidate_normalized_value: Decimal | None = None
    shadow_exclusion_issues: tuple[str, ...] = ()
    outcome: ComparisonOutcome


class ShadowMetricComparison(BaseModel):
    model_config = ConfigDict(frozen=True)

    company: str
    fiscal_year: int
    metric: MetricName
    production_status: DataStatus
    shadow_status: DataStatus
    production_value: Decimal | None = None
    shadow_value: Decimal | None = None
    outcome: ComparisonOutcome
    production_issues: tuple[str, ...] = ()
    shadow_issues: tuple[str, ...] = ()


class CompanyShadowSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    company: str
    statement_id: str | None
    mapping_run_id: str | None
    accounting_basis_qualification_id: str | None = None
    converted_fact_count: int
    compatibility_issues: tuple[CompatibilityIssue, ...] = ()


class ShadowComparisonReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    report_version: str = SHADOW_REPORT_VERSION
    companies: tuple[CompanyShadowSummary, ...]
    facts: tuple[ShadowFactComparison, ...]
    metrics: tuple[ShadowMetricComparison, ...]


def _outcome(
    production_status: DataStatus,
    shadow_status: DataStatus,
    production_value: Decimal | None,
    shadow_value: Decimal | None,
) -> ComparisonOutcome:
    if production_status == DataStatus.AVAILABLE and shadow_status == DataStatus.AVAILABLE:
        return (
            ComparisonOutcome.MATCH
            if production_value == shadow_value
            else ComparisonOutcome.VALUE_MISMATCH
        )
    if production_status == DataStatus.AVAILABLE:
        return ComparisonOutcome.PRODUCTION_ONLY
    if shadow_status == DataStatus.AVAILABLE:
        return ComparisonOutcome.SHADOW_ONLY
    if production_status == shadow_status:
        return ComparisonOutcome.BOTH_UNAVAILABLE
    return ComparisonOutcome.STATUS_MISMATCH


def _latest_mapping_runs(
    runs: list[ConceptMappingRun], companies: tuple[str, ...],
    knowledge_store: FinancialKnowledgeStore,
) -> dict[str, ConceptMappingRun]:
    selected: dict[str, ConceptMappingRun] = {}
    requested = {company.casefold() for company in companies}
    for run in runs:
        inventory = knowledge_store.inventory_by_statement_id(run.statement_id)
        if (run.company.casefold() in requested and inventory is not None
                and inventory.statement_type == StatementType.CONSOLIDATED_INCOME_STATEMENT):
            selected[run.company.casefold()] = run
    return selected


def _production_fact(
    repository: FactRepository,
    company: str,
    year: int,
    concept: FinancialConcept,
) -> tuple[DataStatus, FinancialFact | None]:
    resolution = repository.resolve(
        company_id_for_name(company),
        year,
        concept,
        accounting_basis=AccountingBasis.IFRS,
        consolidation_scope=ConsolidationScope.CONSOLIDATED,
    )
    return resolution.status, resolution.fact


def _metric_issues(result: MetricResult) -> tuple[str, ...]:
    return tuple(f"{issue.code.value}: {issue.message}" for issue in result.issues)


def run_shadow_comparison(
    knowledge_store: FinancialKnowledgeStore,
    production_repository: FactRepository,
    *,
    companies: tuple[str, ...] = ("Airbus", "Safran", "Vinci"),
    target_year: int = 2025,
) -> ShadowComparisonReport:
    """Compare the new bridge with v4 using the unchanged metric functions."""

    runs = _latest_mapping_runs(knowledge_store.list_concept_mappings(), companies, knowledge_store)
    summaries: list[CompanyShadowSummary] = []
    converted: list[FinancialFact] = []
    audit_candidates: dict[
        tuple[str, int, FinancialConcept], list[CompatibilityCandidate]
    ] = {}
    for company in companies:
        run = runs.get(company.casefold())
        if run is None:
            summaries.append(
                CompanyShadowSummary(
                    company=company,
                    statement_id=None,
                    mapping_run_id=None,
                    converted_fact_count=0,
                    compatibility_issues=(
                        CompatibilityIssue(
                            code="mapping_run_missing",
                            message="No completed semantic mapping run is available.",
                        ),
                    ),
                )
            )
            continue
        inventory = knowledge_store.inventory_by_statement_id(run.statement_id)
        if inventory is None:
            summaries.append(
                CompanyShadowSummary(
                    company=company,
                    statement_id=run.statement_id,
                    mapping_run_id=run.run_id,
                    converted_fact_count=0,
                    compatibility_issues=(
                        CompatibilityIssue(
                            code="statement_inventory_missing",
                            message="The mapping's exact statement inventory is unavailable.",
                        ),
                    ),
                )
            )
            continue
        qualification_lookup = getattr(
            knowledge_store,
            "latest_validated_accounting_basis_qualification",
            None,
        )
        qualification = (
            qualification_lookup(inventory.statement_id)
            if callable(qualification_lookup)
            else None
        )
        result = convert_mapping_run_to_financial_facts(
            inventory,
            run,
            accounting_basis_qualification=qualification,
        )
        converted.extend(result.facts)
        for candidate in result.candidates:
            audit_candidates.setdefault(
                (company.casefold(), candidate.fiscal_year, candidate.concept), []
            ).append(candidate)
        summaries.append(
            CompanyShadowSummary(
                company=company,
                statement_id=inventory.statement_id,
                mapping_run_id=run.run_id,
                accounting_basis_qualification_id=(
                    result.accounting_basis_qualification_id
                ),
                converted_fact_count=len(result.facts),
                compatibility_issues=result.issues,
            )
        )

    shadow_repository = ShadowFactRepository(tuple(converted))
    fact_rows: list[ShadowFactComparison] = []
    concepts = (
        FinancialConcept.REVENUE,
        FinancialConcept.OPERATING_PROFIT,
        FinancialConcept.NET_INCOME,
    )
    for company in companies:
        for year in (target_year - 1, target_year):
            for concept in concepts:
                production_status, production = _production_fact(
                    production_repository, company, year, concept
                )
                shadow = shadow_repository.resolve(company, year, concept)
                shadow_status = (
                    DataStatus.AVAILABLE if shadow is not None else DataStatus.MISSING
                )
                production_value = production.normalized_value() if production else None
                shadow_value = shadow.normalized_value() if shadow else None
                candidates = audit_candidates.get(
                    (company.casefold(), year, concept), []
                )
                candidate_value = (
                    candidates[0].normalized_value if len(candidates) == 1 else None
                )
                exclusion_issues = (
                    candidates[0].exclusion_issues
                    if len(candidates) == 1
                    else (("multiple_shadow_candidates",) if candidates else ())
                )
                fact_rows.append(
                    ShadowFactComparison(
                        company=company,
                        fiscal_year=year,
                        concept=concept,
                        production_status=production_status,
                        shadow_status=shadow_status,
                        production_normalized_value=production_value,
                        shadow_normalized_value=shadow_value,
                        shadow_candidate_normalized_value=candidate_value,
                        shadow_exclusion_issues=exclusion_issues,
                        outcome=_outcome(
                            production_status,
                            shadow_status,
                            production_value,
                            shadow_value,
                        ),
                    )
                )

    metric_rows: list[ShadowMetricComparison] = []
    for company in companies:
        production: dict[tuple[FinancialConcept, int], FinancialFact | None] = {}
        shadow: dict[tuple[FinancialConcept, int], FinancialFact | None] = {}
        for year in (target_year - 1, target_year):
            for concept in concepts:
                _, production[(concept, year)] = _production_fact(
                    production_repository, company, year, concept
                )
                shadow[(concept, year)] = shadow_repository.resolve(
                    company, year, concept
                )
        calculations = (
            (
                MetricName.REVENUE_GROWTH,
                calculate_revenue_growth(
                    production[(FinancialConcept.REVENUE, target_year)],
                    production[(FinancialConcept.REVENUE, target_year - 1)],
                ),
                calculate_revenue_growth(
                    shadow[(FinancialConcept.REVENUE, target_year)],
                    shadow[(FinancialConcept.REVENUE, target_year - 1)],
                ),
            ),
            (
                MetricName.OPERATING_MARGIN,
                calculate_operating_margin(
                    production[(FinancialConcept.OPERATING_PROFIT, target_year)],
                    production[(FinancialConcept.REVENUE, target_year)],
                ),
                calculate_operating_margin(
                    shadow[(FinancialConcept.OPERATING_PROFIT, target_year)],
                    shadow[(FinancialConcept.REVENUE, target_year)],
                ),
            ),
            (
                MetricName.NET_MARGIN,
                calculate_net_margin(
                    production[(FinancialConcept.NET_INCOME, target_year)],
                    production[(FinancialConcept.REVENUE, target_year)],
                ),
                calculate_net_margin(
                    shadow[(FinancialConcept.NET_INCOME, target_year)],
                    shadow[(FinancialConcept.REVENUE, target_year)],
                ),
            ),
        )
        for metric_name, production_result, shadow_result in calculations:
            metric_rows.append(
                ShadowMetricComparison(
                    company=company,
                    fiscal_year=target_year,
                    metric=metric_name,
                    production_status=production_result.status,
                    shadow_status=shadow_result.status,
                    production_value=production_result.value,
                    shadow_value=shadow_result.value,
                    outcome=_outcome(
                        production_result.status,
                        shadow_result.status,
                        production_result.value,
                        shadow_result.value,
                    ),
                    production_issues=_metric_issues(production_result),
                    shadow_issues=_metric_issues(shadow_result),
                )
            )
    return ShadowComparisonReport(
        companies=tuple(summaries),
        facts=tuple(fact_rows),
        metrics=tuple(metric_rows),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare SQLite knowledge with production v4.")
    parser.add_argument("--database", type=Path, default=DEFAULT_KNOWLEDGE_DATABASE)
    parser.add_argument("--data-root", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    store = FinancialKnowledgeStore(args.database)
    report = run_shadow_comparison(store, FactRepository(args.data_root))
    payload = report.model_dump_json(indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
