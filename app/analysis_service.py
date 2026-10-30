"""Deterministic assembly of financial facts, metrics, comparisons, and sources."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from app.analysis_models import (
    AnalysisCompanyOption,
    AnalysisComparison,
    AnalysisMeasure,
    AnalysisMetricOption,
    AnalysisOptionsResponse,
    AnalysisRequest,
    AnalysisResponse,
    AnalysisResultStatus,
    AnalysisSelection,
    AnalysisSource,
    AnalysisWarning,
    CalculatedMetric,
    ComparisonType,
    FinancialObservation,
    MetricKind,
)
from app.fact_repository import FactRepository, FactResolution
from app.financial_facts import (
    AccountingBasis,
    AttributionScope,
    ConsolidationScope,
    DataStatus,
    FinancialConcept,
    FinancialFact,
    SourceProvenance,
)
from app.financial_metrics import (
    MetricName,
    MetricResult,
    calculate_net_margin,
    calculate_operating_margin,
    calculate_revenue_growth,
    calculate_current_ratio,
    calculate_operating_cash_flow_margin,
)


SUPPORTED_MEASURES = tuple(AnalysisMeasure)
DEFAULT_MEASURES = (
    AnalysisMeasure.REVENUE,
    AnalysisMeasure.NET_INCOME,
    AnalysisMeasure.TOTAL_ASSETS,
    AnalysisMeasure.TOTAL_EQUITY,
    AnalysisMeasure.REVENUE_GROWTH,
    AnalysisMeasure.NET_MARGIN,
)

_FACT_MEASURES = {
    AnalysisMeasure.REVENUE: FinancialConcept.REVENUE,
    AnalysisMeasure.OPERATING_PROFIT: FinancialConcept.OPERATING_PROFIT,
    AnalysisMeasure.NET_INCOME: FinancialConcept.NET_INCOME,
    AnalysisMeasure.TOTAL_ASSETS: FinancialConcept.TOTAL_ASSETS,
    AnalysisMeasure.TOTAL_EQUITY: FinancialConcept.TOTAL_EQUITY,
    AnalysisMeasure.EQUITY_ATTRIBUTABLE_TO_OWNERS: (
        FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS
    ),
    AnalysisMeasure.CURRENT_ASSETS: FinancialConcept.CURRENT_ASSETS,
    AnalysisMeasure.CURRENT_LIABILITIES: FinancialConcept.CURRENT_LIABILITIES,
    AnalysisMeasure.OPERATING_CASH_FLOW: FinancialConcept.OPERATING_CASH_FLOW,
}

_METRIC_MEASURES = {
    AnalysisMeasure.REVENUE_GROWTH: MetricName.REVENUE_GROWTH,
    AnalysisMeasure.OPERATING_MARGIN: MetricName.OPERATING_MARGIN,
    AnalysisMeasure.NET_MARGIN: MetricName.NET_MARGIN,
    AnalysisMeasure.CURRENT_RATIO: MetricName.CURRENT_RATIO,
    AnalysisMeasure.OPERATING_CASH_FLOW_MARGIN: MetricName.OPERATING_CASH_FLOW_MARGIN,
}

_MEASURE_LABELS = {
    AnalysisMeasure.REVENUE: "Revenue",
    AnalysisMeasure.OPERATING_PROFIT: "Operating profit",
    AnalysisMeasure.NET_INCOME: "Net income attributable to owners",
    AnalysisMeasure.TOTAL_ASSETS: "Total assets",
    AnalysisMeasure.TOTAL_EQUITY: "Total equity",
    AnalysisMeasure.EQUITY_ATTRIBUTABLE_TO_OWNERS: "Equity attributable to owners",
    AnalysisMeasure.REVENUE_GROWTH: "Revenue growth",
    AnalysisMeasure.OPERATING_MARGIN: "Operating margin",
    AnalysisMeasure.NET_MARGIN: "Net margin",
    AnalysisMeasure.CURRENT_ASSETS: "Current assets",
    AnalysisMeasure.CURRENT_LIABILITIES: "Current liabilities",
    AnalysisMeasure.OPERATING_CASH_FLOW: "Operating cash flow",
    AnalysisMeasure.CURRENT_RATIO: "Current ratio",
    AnalysisMeasure.OPERATING_CASH_FLOW_MARGIN: "Operating cash flow margin",
}

_EXPECTED_ATTRIBUTION = {
    FinancialConcept.REVENUE: AttributionScope.NOT_APPLICABLE,
    FinancialConcept.OPERATING_PROFIT: AttributionScope.NOT_APPLICABLE,
    FinancialConcept.NET_INCOME: AttributionScope.OWNERS_OF_PARENT,
    FinancialConcept.TOTAL_ASSETS: AttributionScope.TOTAL,
    FinancialConcept.TOTAL_EQUITY: AttributionScope.TOTAL,
    FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS: AttributionScope.OWNERS_OF_PARENT,
    FinancialConcept.CURRENT_ASSETS: AttributionScope.TOTAL,
    FinancialConcept.CURRENT_LIABILITIES: AttributionScope.TOTAL,
    FinancialConcept.OPERATING_CASH_FLOW: AttributionScope.TOTAL,
}

_STATUS_PRIORITY = {
    DataStatus.INVALID: 4,
    DataStatus.AMBIGUOUS: 3,
    DataStatus.MISSING: 2,
    DataStatus.NOT_COMPARABLE: 1,
    DataStatus.AVAILABLE: 0,
}


class AnalysisSelectionError(ValueError):
    """Raised when a request selects an unknown company."""


@dataclass(frozen=True, order=True)
class AnalysisFactRequirement:
    """One persisted fact required to satisfy an analysis request."""

    company_id: str
    fiscal_year: int
    concept: FinancialConcept


def required_analysis_facts(request: AnalysisRequest) -> list[AnalysisFactRequirement]:
    """Plan the direct facts and metric inputs without performing analysis."""

    measures = request.metrics or list(DEFAULT_MEASURES)
    requirements: set[AnalysisFactRequirement] = set()
    for company_id in request.company_ids:
        for year in request.fiscal_years:
            for measure in measures:
                if measure in _FACT_MEASURES:
                    requirements.add(
                        AnalysisFactRequirement(company_id, year, _FACT_MEASURES[measure])
                    )
                elif measure == AnalysisMeasure.REVENUE_GROWTH:
                    requirements.add(
                        AnalysisFactRequirement(company_id, year, FinancialConcept.REVENUE)
                    )
                    requirements.add(
                        AnalysisFactRequirement(
                            company_id, year - 1, FinancialConcept.REVENUE
                        )
                    )
                elif measure == AnalysisMeasure.NET_MARGIN:
                    requirements.add(
                        AnalysisFactRequirement(company_id, year, FinancialConcept.REVENUE)
                    )
                    requirements.add(
                        AnalysisFactRequirement(
                            company_id, year, FinancialConcept.NET_INCOME
                        )
                    )
                elif measure == AnalysisMeasure.OPERATING_MARGIN:
                    requirements.add(
                        AnalysisFactRequirement(
                            company_id, year, FinancialConcept.OPERATING_PROFIT
                        )
                    )
                    requirements.add(
                        AnalysisFactRequirement(company_id, year, FinancialConcept.REVENUE)
                    )
                elif measure == AnalysisMeasure.CURRENT_RATIO:
                    requirements.add(AnalysisFactRequirement(company_id, year, FinancialConcept.CURRENT_ASSETS))
                    requirements.add(AnalysisFactRequirement(company_id, year, FinancialConcept.CURRENT_LIABILITIES))
                elif measure == AnalysisMeasure.OPERATING_CASH_FLOW_MARGIN:
                    requirements.add(AnalysisFactRequirement(company_id, year, FinancialConcept.OPERATING_CASH_FLOW))
                    requirements.add(AnalysisFactRequirement(company_id, year, FinancialConcept.REVENUE))
    return sorted(requirements)


class _SourceRegistry:
    def __init__(self) -> None:
        self._ids: dict[tuple[object, ...], str] = {}
        self._sources: list[AnalysisSource] = []

    @staticmethod
    def _key(source: SourceProvenance) -> tuple[object, ...]:
        return (
            source.chunk_id,
            source.source_filename,
            source.page_numbers,
            source.section_path,
            source.evidence_text,
        )

    def register(self, sources: Iterable[SourceProvenance]) -> list[str]:
        source_ids: list[str] = []
        for source in sources:
            key = self._key(source)
            source_id = self._ids.get(key)
            if source_id is None:
                source_id = f"S{len(self._sources) + 1}"
                self._ids[key] = source_id
                self._sources.append(
                    AnalysisSource(
                        source_id=source_id,
                        chunk_id=source.chunk_id,
                        source_filename=source.source_filename,
                        page_numbers=list(source.page_numbers),
                        section_path=list(source.section_path),
                        evidence_text=source.evidence_text,
                    )
                )
            source_ids.append(source_id)
        return source_ids

    @property
    def sources(self) -> list[AnalysisSource]:
        return list(self._sources)


def analysis_options(
    repository: FactRepository | None = None,
) -> AnalysisOptionsResponse:
    configured_repository = repository or FactRepository()
    companies = [
        AnalysisCompanyOption(
            company_id=company_id,
            name=name,
            fiscal_years=years,
        )
        for company_id, (name, years) in configured_repository.coverage().items()
    ]
    metrics = [
        AnalysisMetricOption(
            key=measure,
            label=_MEASURE_LABELS[measure],
            kind=MetricKind.FACT if measure in _FACT_MEASURES else MetricKind.CALCULATED,
            unit="currency" if measure in _FACT_MEASURES else ("ratio" if measure == AnalysisMeasure.CURRENT_RATIO else "percent"),
        )
        for measure in SUPPORTED_MEASURES
    ]
    return AnalysisOptionsResponse(
        companies=companies,
        metrics=metrics,
        accounting_bases=[AccountingBasis.IFRS],
        consolidation_scopes=[ConsolidationScope.CONSOLIDATED],
    )


def _observation_id(company_id: str, year: int, concept: FinancialConcept) -> str:
    return f"{company_id}-{year}-{concept.value}"


def _metric_id(company_id: str, year: int, metric: MetricName) -> str:
    return f"{company_id}-{year}-{metric.value}"


def _observation(
    company_id: str,
    company: str,
    year: int,
    concept: FinancialConcept,
    resolution: FactResolution,
    registry: _SourceRegistry,
    *,
    basis: AccountingBasis,
    scope: ConsolidationScope,
) -> FinancialObservation:
    fact = resolution.fact
    source_ids = registry.register(fact.provenance if fact else ())
    return FinancialObservation(
        observation_id=_observation_id(company_id, year, concept),
        company_id=company_id,
        company=company,
        fiscal_year=year,
        concept=concept,
        label=_MEASURE_LABELS[AnalysisMeasure(concept.value)],
        status=resolution.status,
        value=fact.value if fact and fact.status == DataStatus.AVAILABLE else None,
        normalized_value=fact.normalized_value() if fact else None,
        currency=fact.currency if fact else None,
        scale=fact.scale if fact else None,
        accounting_basis=fact.accounting_basis if fact else basis,
        consolidation_scope=fact.consolidation_scope if fact else scope,
        attribution_scope=(
            fact.attribution_scope if fact else _EXPECTED_ATTRIBUTION[concept]
        ),
        fiscal_period=fact.fiscal_period if fact else None,
        fact_id=fact.fact_id if fact else None,
        verification_status=resolution.verification_status,
        source_ids=source_ids,
        issues=list(resolution.issues),
    )


def _metric(
    company_id: str,
    company: str,
    year: int,
    result: MetricResult,
    registry: _SourceRegistry,
    *,
    basis: AccountingBasis,
    scope: ConsolidationScope,
) -> CalculatedMetric:
    return CalculatedMetric(
        metric_id=_metric_id(company_id, year, result.metric_name),
        company_id=company_id,
        company=company,
        fiscal_year=year,
        metric_name=result.metric_name,
        label=result.label,
        accounting_basis=basis,
        consolidation_scope=scope,
        status=result.status,
        value=result.value,
        unit=result.unit,
        formula=result.formula,
        formula_version=result.formula_version,
        input_fact_ids=list(result.input_fact_ids),
        source_ids=registry.register(result.provenance),
        issues=[f"{issue.code.value}: {issue.message}" for issue in result.issues],
    )


def _comparison_status(
    members: list[FinancialObservation | CalculatedMetric],
) -> tuple[DataStatus, list[str]]:
    unavailable = [member for member in members if member.status != DataStatus.AVAILABLE]
    if unavailable:
        status = max((member.status for member in unavailable), key=_STATUS_PRIORITY.__getitem__)
        return status, [
            f"{member.observation_id if isinstance(member, FinancialObservation) else member.metric_id} "
            f"has status '{member.status.value}'"
            for member in unavailable
        ]

    first = members[0]
    if isinstance(first, FinancialObservation):
        observations = [member for member in members if isinstance(member, FinancialObservation)]
        contexts = {
            (
                item.currency,
                item.accounting_basis,
                item.consolidation_scope,
                item.attribution_scope,
                item.fiscal_period if item.fiscal_period else None,
            )
            for item in observations
        }
        if len(observations) != len(members) or len(contexts) != 1:
            return DataStatus.NOT_COMPARABLE, [
                "facts do not share currency, basis, scope, attribution, and fiscal period"
            ]
    else:
        metrics = [member for member in members if isinstance(member, CalculatedMetric)]
        contexts = {
            (
                item.unit,
                item.formula_version,
                item.accounting_basis,
                item.consolidation_scope,
            )
            for item in metrics
        }
        if len(metrics) != len(members) or len(contexts) != 1:
            return DataStatus.NOT_COMPARABLE, [
                "metrics do not share unit, formula version, basis, and scope"
            ]
    return DataStatus.AVAILABLE, []


def analyze_financials(
    request: AnalysisRequest,
    repository: FactRepository | None = None,
) -> AnalysisResponse:
    configured_repository = repository or FactRepository()
    coverage = configured_repository.coverage()
    unknown = [company_id for company_id in request.company_ids if company_id not in coverage]
    if unknown:
        raise AnalysisSelectionError(f"Unknown analysis company: {unknown[0]}")

    selected_measures = request.metrics or list(DEFAULT_MEASURES)
    selection = AnalysisSelection(
        company_ids=request.company_ids,
        fiscal_years=request.fiscal_years,
        metrics=selected_measures,
        accounting_basis=request.accounting_basis,
        consolidation_scope=request.consolidation_scope,
    )
    required_concepts = {
        _FACT_MEASURES[measure]
        for measure in selected_measures
        if measure in _FACT_MEASURES
    }
    if AnalysisMeasure.REVENUE_GROWTH in selected_measures:
        required_concepts.add(FinancialConcept.REVENUE)
    if AnalysisMeasure.NET_MARGIN in selected_measures:
        required_concepts.update(
            (FinancialConcept.REVENUE, FinancialConcept.NET_INCOME)
        )
    if AnalysisMeasure.OPERATING_MARGIN in selected_measures:
        required_concepts.update(
            (FinancialConcept.OPERATING_PROFIT, FinancialConcept.REVENUE)
        )
    if AnalysisMeasure.CURRENT_RATIO in selected_measures:
        required_concepts.update((FinancialConcept.CURRENT_ASSETS, FinancialConcept.CURRENT_LIABILITIES))
    if AnalysisMeasure.OPERATING_CASH_FLOW_MARGIN in selected_measures:
        required_concepts.update((FinancialConcept.OPERATING_CASH_FLOW, FinancialConcept.REVENUE))

    registry = _SourceRegistry()
    resolutions: dict[tuple[str, int, FinancialConcept], FactResolution] = {}

    def resolve(company_id: str, year: int, concept: FinancialConcept) -> FactResolution:
        key = (company_id, year, concept)
        if key not in resolutions:
            resolutions[key] = configured_repository.resolve(
                company_id,
                year,
                concept,
                accounting_basis=request.accounting_basis,
                consolidation_scope=request.consolidation_scope,
            )
        return resolutions[key]

    observations: list[FinancialObservation] = []
    observation_by_key: dict[tuple[str, int, AnalysisMeasure], FinancialObservation] = {}
    for company_id in request.company_ids:
        company = coverage[company_id][0]
        for year in request.fiscal_years:
            for concept in FinancialConcept:
                if concept not in required_concepts:
                    continue
                item = _observation(
                    company_id,
                    company,
                    year,
                    concept,
                    resolve(company_id, year, concept),
                    registry,
                    basis=request.accounting_basis,
                    scope=request.consolidation_scope,
                )
                observations.append(item)
                observation_by_key[(company_id, year, AnalysisMeasure(concept.value))] = item

    calculated_metrics: list[CalculatedMetric] = []
    metric_by_key: dict[tuple[str, int, AnalysisMeasure], CalculatedMetric] = {}
    for company_id in request.company_ids:
        company = coverage[company_id][0]
        for year in request.fiscal_years:
            if AnalysisMeasure.REVENUE_GROWTH in selected_measures:
                current = resolve(company_id, year, FinancialConcept.REVENUE).fact
                prior = resolve(company_id, year - 1, FinancialConcept.REVENUE).fact
                result = calculate_revenue_growth(current, prior)
                item = _metric(
                    company_id,
                    company,
                    year,
                    result,
                    registry,
                    basis=request.accounting_basis,
                    scope=request.consolidation_scope,
                )
                calculated_metrics.append(item)
                metric_by_key[(company_id, year, AnalysisMeasure.REVENUE_GROWTH)] = item
            if AnalysisMeasure.NET_MARGIN in selected_measures:
                income = resolve(company_id, year, FinancialConcept.NET_INCOME).fact
                revenue = resolve(company_id, year, FinancialConcept.REVENUE).fact
                result = calculate_net_margin(income, revenue)
                item = _metric(
                    company_id,
                    company,
                    year,
                    result,
                    registry,
                    basis=request.accounting_basis,
                    scope=request.consolidation_scope,
                )
                calculated_metrics.append(item)
                metric_by_key[(company_id, year, AnalysisMeasure.NET_MARGIN)] = item
            if AnalysisMeasure.OPERATING_MARGIN in selected_measures:
                operating_profit = resolve(
                    company_id, year, FinancialConcept.OPERATING_PROFIT
                ).fact
                revenue = resolve(company_id, year, FinancialConcept.REVENUE).fact
                result = calculate_operating_margin(operating_profit, revenue)
                item = _metric(
                    company_id,
                    company,
                    year,
                    result,
                    registry,
                    basis=request.accounting_basis,
                    scope=request.consolidation_scope,
                )
                calculated_metrics.append(item)
                metric_by_key[
                    (company_id, year, AnalysisMeasure.OPERATING_MARGIN)
                ] = item
            if AnalysisMeasure.CURRENT_RATIO in selected_measures:
                result = calculate_current_ratio(
                    resolve(company_id, year, FinancialConcept.CURRENT_ASSETS).fact,
                    resolve(company_id, year, FinancialConcept.CURRENT_LIABILITIES).fact,
                )
                item = _metric(company_id, company, year, result, registry,
                               basis=request.accounting_basis, scope=request.consolidation_scope)
                calculated_metrics.append(item)
                metric_by_key[(company_id, year, AnalysisMeasure.CURRENT_RATIO)] = item
            if AnalysisMeasure.OPERATING_CASH_FLOW_MARGIN in selected_measures:
                result = calculate_operating_cash_flow_margin(
                    resolve(company_id, year, FinancialConcept.OPERATING_CASH_FLOW).fact,
                    resolve(company_id, year, FinancialConcept.REVENUE).fact,
                )
                item = _metric(company_id, company, year, result, registry,
                               basis=request.accounting_basis, scope=request.consolidation_scope)
                calculated_metrics.append(item)
                metric_by_key[(company_id, year, AnalysisMeasure.OPERATING_CASH_FLOW_MARGIN)] = item

    comparisons: list[AnalysisComparison] = []
    if len(request.company_ids) > 1:
        for year in request.fiscal_years:
            for measure in selected_measures:
                if measure in _FACT_MEASURES:
                    members = [
                        observation_by_key[(company_id, year, measure)]
                        for company_id in request.company_ids
                    ]
                    member_ids = [item.observation_id for item in members]
                else:
                    members = [
                        metric_by_key[(company_id, year, measure)]
                        for company_id in request.company_ids
                    ]
                    member_ids = [item.metric_id for item in members]
                comparison_status, comparison_issues = _comparison_status(members)
                comparisons.append(
                    AnalysisComparison(
                        comparison_id=f"cross-company-{year}-{measure.value}",
                        comparison_type=ComparisonType.CROSS_COMPANY,
                        measure=measure,
                        fiscal_year=year,
                        status=comparison_status,
                        member_ids=member_ids,
                        issues=comparison_issues,
                    )
                )

    warnings: list[AnalysisWarning] = []
    selected_statuses: list[DataStatus] = []
    for company_id in request.company_ids:
        for year in request.fiscal_years:
            for measure in selected_measures:
                item = (
                    observation_by_key[(company_id, year, measure)]
                    if measure in _FACT_MEASURES
                    else metric_by_key[(company_id, year, measure)]
                )
                selected_statuses.append(item.status)
                if item.status != DataStatus.AVAILABLE:
                    warnings.append(
                        AnalysisWarning(
                            code=f"{measure.value}_{item.status.value}",
                            message=(
                                f"{_MEASURE_LABELS[measure]} is {item.status.value} for "
                                f"{coverage[company_id][0]} {year}."
                            ),
                            company_id=company_id,
                            fiscal_year=year,
                            measure=measure,
                        )
                    )
    for comparison in comparisons:
        selected_statuses.append(comparison.status)
        if comparison.status != DataStatus.AVAILABLE:
            warnings.append(
                AnalysisWarning(
                    code=f"comparison_{comparison.status.value}",
                    message=(
                        f"{_MEASURE_LABELS[comparison.measure]} comparison is "
                        f"{comparison.status.value} for {comparison.fiscal_year}."
                    ),
                    fiscal_year=comparison.fiscal_year,
                    measure=comparison.measure,
                )
            )

    available_count = sum(status == DataStatus.AVAILABLE for status in selected_statuses)
    if available_count == len(selected_statuses):
        overall_status = AnalysisResultStatus.COMPLETE
    elif available_count == 0:
        overall_status = AnalysisResultStatus.UNAVAILABLE
    else:
        overall_status = AnalysisResultStatus.PARTIAL

    return AnalysisResponse(
        status=overall_status,
        selection=selection,
        observations=observations,
        calculated_metrics=calculated_metrics,
        comparisons=comparisons,
        sources=registry.sources,
        warnings=warnings,
    )
