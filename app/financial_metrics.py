"""Deterministic, Decimal-based financial metric calculations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from enum import Enum
from typing import Callable

from pydantic import BaseModel, ConfigDict, model_validator

from app.financial_facts import (
    AttributionScope,
    DataStatus,
    FinancialConcept,
    FinancialFact,
    PeriodType,
    SourceProvenance,
)


class MetricName(str, Enum):
    REVENUE_GROWTH = "revenue_growth"
    OPERATING_MARGIN = "operating_margin"
    NET_MARGIN = "net_margin"
    ROA = "roa"
    ROE = "roe"
    DEBT_RATIO = "debt_ratio"
    DEBT_TO_EQUITY = "debt_to_equity"
    CURRENT_RATIO = "current_ratio"
    OPERATING_CASH_FLOW_MARGIN = "operating_cash_flow_margin"


class MetricIssueCode(str, Enum):
    MISSING_INPUT = "missing_input"
    AMBIGUOUS_INPUT = "ambiguous_input"
    INVALID_INPUT = "invalid_input"
    NON_COMPARABLE_INPUT = "non_comparable_input"
    WRONG_CONCEPT = "wrong_concept"
    COMPANY_MISMATCH = "company_mismatch"
    CURRENCY_MISMATCH = "currency_mismatch"
    ACCOUNTING_BASIS_MISMATCH = "accounting_basis_mismatch"
    CONSOLIDATION_SCOPE_MISMATCH = "consolidation_scope_mismatch"
    PERIOD_MISMATCH = "period_mismatch"
    ATTRIBUTION_SCOPE_MISMATCH = "attribution_scope_mismatch"
    ZERO_DENOMINATOR = "zero_denominator"
    NON_POSITIVE_DENOMINATOR = "non_positive_denominator"
    NEGATIVE_DEBT = "negative_debt"


class MetricIssue(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: MetricIssueCode
    message: str
    fact_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class MetricInputRequirement:
    name: str
    concept: FinancialConcept
    period_type: PeriodType


@dataclass(frozen=True)
class MetricDefinition:
    metric_name: MetricName
    label: str
    formula: str
    formula_version: str
    inputs: tuple[MetricInputRequirement, ...]


METRIC_DEFINITIONS: dict[MetricName, MetricDefinition] = {
    MetricName.REVENUE_GROWTH: MetricDefinition(
        metric_name=MetricName.REVENUE_GROWTH,
        label="Revenue growth",
        formula="(current revenue - prior revenue) / abs(prior revenue) * 100",
        formula_version="1.0",
        inputs=(
            MetricInputRequirement("current_revenue", FinancialConcept.REVENUE, PeriodType.DURATION),
            MetricInputRequirement("prior_revenue", FinancialConcept.REVENUE, PeriodType.DURATION),
        ),
    ),
    MetricName.OPERATING_MARGIN: MetricDefinition(
        metric_name=MetricName.OPERATING_MARGIN,
        label="Operating margin",
        formula="operating profit / revenue * 100",
        formula_version="1.0",
        inputs=(
            MetricInputRequirement("operating_profit", FinancialConcept.OPERATING_PROFIT, PeriodType.DURATION),
            MetricInputRequirement("revenue", FinancialConcept.REVENUE, PeriodType.DURATION),
        ),
    ),
    MetricName.NET_MARGIN: MetricDefinition(
        metric_name=MetricName.NET_MARGIN,
        label="Net margin",
        formula="net income / revenue * 100",
        formula_version="1.0",
        inputs=(
            MetricInputRequirement("net_income", FinancialConcept.NET_INCOME, PeriodType.DURATION),
            MetricInputRequirement("revenue", FinancialConcept.REVENUE, PeriodType.DURATION),
        ),
    ),
    MetricName.ROA: MetricDefinition(
        metric_name=MetricName.ROA,
        label="Return on assets",
        formula="net income / ((opening assets + closing assets) / 2) * 100",
        formula_version="1.1",
        inputs=(
            MetricInputRequirement("net_income", FinancialConcept.NET_INCOME_TOTAL, PeriodType.DURATION),
            MetricInputRequirement("opening_assets", FinancialConcept.TOTAL_ASSETS, PeriodType.INSTANT),
            MetricInputRequirement("closing_assets", FinancialConcept.TOTAL_ASSETS, PeriodType.INSTANT),
        ),
    ),
    MetricName.ROE: MetricDefinition(
        metric_name=MetricName.ROE,
        label="Return on equity",
        formula="net income / ((opening equity + closing equity) / 2) * 100",
        formula_version="1.1",
        inputs=(
            MetricInputRequirement("net_income", FinancialConcept.NET_INCOME, PeriodType.DURATION),
            MetricInputRequirement("opening_equity", FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS, PeriodType.INSTANT),
            MetricInputRequirement("closing_equity", FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS, PeriodType.INSTANT),
        ),
    ),
    MetricName.DEBT_RATIO: MetricDefinition(
        metric_name=MetricName.DEBT_RATIO,
        label="Debt ratio",
        formula="total debt / total assets * 100",
        formula_version="1.0",
        inputs=(
            MetricInputRequirement("total_debt", FinancialConcept.TOTAL_DEBT, PeriodType.INSTANT),
            MetricInputRequirement("total_assets", FinancialConcept.TOTAL_ASSETS, PeriodType.INSTANT),
        ),
    ),
    MetricName.DEBT_TO_EQUITY: MetricDefinition(
        metric_name=MetricName.DEBT_TO_EQUITY,
        label="Debt-to-equity",
        formula="total debt / total equity * 100",
        formula_version="1.0",
        inputs=(
            MetricInputRequirement("total_debt", FinancialConcept.TOTAL_DEBT, PeriodType.INSTANT),
            MetricInputRequirement("total_equity", FinancialConcept.TOTAL_EQUITY, PeriodType.INSTANT),
        ),
    ),
    MetricName.CURRENT_RATIO: MetricDefinition(
        metric_name=MetricName.CURRENT_RATIO,
        label="Current ratio",
        formula="current assets / current liabilities",
        formula_version="1.0",
        inputs=(
            MetricInputRequirement("current_assets", FinancialConcept.CURRENT_ASSETS, PeriodType.INSTANT),
            MetricInputRequirement("current_liabilities", FinancialConcept.CURRENT_LIABILITIES, PeriodType.INSTANT),
        ),
    ),
    MetricName.OPERATING_CASH_FLOW_MARGIN: MetricDefinition(
        metric_name=MetricName.OPERATING_CASH_FLOW_MARGIN,
        label="Operating cash flow margin",
        formula="operating cash flow / revenue * 100",
        formula_version="1.0",
        inputs=(
            MetricInputRequirement("operating_cash_flow", FinancialConcept.OPERATING_CASH_FLOW, PeriodType.DURATION),
            MetricInputRequirement("revenue", FinancialConcept.REVENUE, PeriodType.DURATION),
        ),
    ),
}


class MetricResult(BaseModel):
    """A calculation result that remains useful even when calculation is unsafe."""

    model_config = ConfigDict(frozen=True)

    metric_name: MetricName
    label: str
    formula: str
    formula_version: str
    status: DataStatus
    value: Decimal | None
    unit: str = "percent"
    input_fact_ids: tuple[str, ...]
    provenance: tuple[SourceProvenance, ...]
    issues: tuple[MetricIssue, ...] = ()

    @model_validator(mode="after")
    def validate_result(self) -> "MetricResult":
        if self.status == DataStatus.AVAILABLE and self.value is None:
            raise ValueError("available metric results require a value")
        if self.status != DataStatus.AVAILABLE and self.value is not None:
            raise ValueError("unavailable metric results must not contain a value")
        return self


_STATUS_PRIORITY = {
    DataStatus.INVALID: 4,
    DataStatus.AMBIGUOUS: 3,
    DataStatus.MISSING: 2,
    DataStatus.NOT_COMPARABLE: 1,
    DataStatus.AVAILABLE: 0,
}

_STATUS_ISSUE_CODE = {
    DataStatus.MISSING: MetricIssueCode.MISSING_INPUT,
    DataStatus.AMBIGUOUS: MetricIssueCode.AMBIGUOUS_INPUT,
    DataStatus.INVALID: MetricIssueCode.INVALID_INPUT,
    DataStatus.NOT_COMPARABLE: MetricIssueCode.NON_COMPARABLE_INPUT,
}


def _provenance(facts: tuple[FinancialFact | None, ...]) -> tuple[SourceProvenance, ...]:
    seen: set[tuple[object, ...]] = set()
    result: list[SourceProvenance] = []
    for fact in facts:
        if fact is None:
            continue
        for source in fact.provenance:
            key = (
                source.chunk_id,
                source.source_filename,
                source.page_numbers,
                source.section_path,
                source.evidence_text,
            )
            if key not in seen:
                seen.add(key)
                result.append(source)
    return tuple(result)


def _result(
    metric_name: MetricName,
    facts: tuple[FinancialFact | None, ...],
    *,
    status: DataStatus,
    value: Decimal | None = None,
    issues: tuple[MetricIssue, ...] = (),
) -> MetricResult:
    definition = METRIC_DEFINITIONS[metric_name]
    return MetricResult(
        metric_name=metric_name,
        label=definition.label,
        formula=definition.formula,
        formula_version=definition.formula_version,
        status=status,
        value=value,
        input_fact_ids=tuple(fact.fact_id for fact in facts if fact is not None),
        provenance=_provenance(facts),
        issues=issues,
    )


def _validate_presence_and_status(
    metric_name: MetricName,
    named_facts: tuple[tuple[str, FinancialFact | None], ...],
) -> MetricResult | None:
    facts = tuple(fact for _, fact in named_facts)
    issues: list[MetricIssue] = []
    statuses: list[DataStatus] = []
    for input_name, fact in named_facts:
        if fact is None:
            statuses.append(DataStatus.MISSING)
            issues.append(MetricIssue(
                code=MetricIssueCode.MISSING_INPUT,
                message=f"required input '{input_name}' is missing",
            ))
        elif fact.status != DataStatus.AVAILABLE:
            statuses.append(fact.status)
            issues.append(MetricIssue(
                code=_STATUS_ISSUE_CODE[fact.status],
                message=f"input '{input_name}' has status '{fact.status.value}'",
                fact_ids=(fact.fact_id,),
            ))
    if not issues:
        return None
    status = max(statuses, key=_STATUS_PRIORITY.__getitem__)
    return _result(metric_name, facts, status=status, issues=tuple(issues))


def _validate_requirements(
    metric_name: MetricName,
    named_facts: tuple[tuple[str, FinancialFact], ...],
) -> tuple[MetricIssue, ...]:
    requirements = {item.name: item for item in METRIC_DEFINITIONS[metric_name].inputs}
    issues: list[MetricIssue] = []
    for name, fact in named_facts:
        requirement = requirements[name]
        if fact.concept != requirement.concept:
            issues.append(MetricIssue(
                code=MetricIssueCode.WRONG_CONCEPT,
                message=(f"input '{name}' requires concept '{requirement.concept.value}', "
                         f"not '{fact.concept.value}'"),
                fact_ids=(fact.fact_id,),
            ))
        if fact.fiscal_period.period_type != requirement.period_type:
            issues.append(MetricIssue(
                code=MetricIssueCode.PERIOD_MISMATCH,
                message=(f"input '{name}' requires a '{requirement.period_type.value}' "
                         "fiscal period"),
                fact_ids=(fact.fact_id,),
            ))
    return tuple(issues)


def _validate_common_context(facts: tuple[FinancialFact, ...]) -> tuple[MetricIssue, ...]:
    first = facts[0]
    issues: list[MetricIssue] = []
    checks: tuple[tuple[Callable[[FinancialFact], object], MetricIssueCode, str], ...] = (
        (lambda fact: fact.company.casefold(), MetricIssueCode.COMPANY_MISMATCH, "company"),
        (lambda fact: fact.currency, MetricIssueCode.CURRENCY_MISMATCH, "currency"),
        (lambda fact: fact.accounting_basis, MetricIssueCode.ACCOUNTING_BASIS_MISMATCH, "accounting basis"),
        (
            lambda fact: (fact.consolidation_scope, fact.segment_name and fact.segment_name.casefold()),
            MetricIssueCode.CONSOLIDATION_SCOPE_MISMATCH,
            "consolidation scope",
        ),
    )
    for getter, code, label in checks:
        if any(getter(fact) != getter(first) for fact in facts[1:]):
            issues.append(MetricIssue(
                code=code,
                message=f"inputs do not share the same {label}",
                fact_ids=tuple(fact.fact_id for fact in facts),
            ))
    return tuple(issues)


def _not_comparable_if_issues(
    metric_name: MetricName,
    facts: tuple[FinancialFact, ...],
    issues: tuple[MetricIssue, ...],
) -> MetricResult | None:
    if not issues:
        return None
    invalid_codes = {MetricIssueCode.WRONG_CONCEPT, MetricIssueCode.NEGATIVE_DEBT}
    status = DataStatus.INVALID if any(issue.code in invalid_codes for issue in issues) else DataStatus.NOT_COMPARABLE
    return _result(metric_name, facts, status=status, issues=issues)


def _same_duration_period(left: FinancialFact, right: FinancialFact) -> tuple[MetricIssue, ...]:
    if left.fiscal_period != right.fiscal_period:
        return (MetricIssue(
            code=MetricIssueCode.PERIOD_MISMATCH,
            message="inputs must cover the same fiscal period",
            fact_ids=(left.fact_id, right.fact_id),
        ),)
    return ()


def _positive_denominator_result(
    metric_name: MetricName,
    facts: tuple[FinancialFact, ...],
    denominator: Decimal,
) -> MetricResult | None:
    if denominator == 0:
        return _result(
            metric_name,
            facts,
            status=DataStatus.INVALID,
            issues=(MetricIssue(
                code=MetricIssueCode.ZERO_DENOMINATOR,
                message="the metric denominator is zero",
                fact_ids=tuple(fact.fact_id for fact in facts),
            ),),
        )
    if denominator < 0:
        return _result(
            metric_name,
            facts,
            status=DataStatus.INVALID,
            issues=(MetricIssue(
                code=MetricIssueCode.NON_POSITIVE_DENOMINATOR,
                message="the metric denominator must be positive",
                fact_ids=tuple(fact.fact_id for fact in facts),
            ),),
        )
    return None


def _prepare_two_fact_metric(
    metric_name: MetricName,
    named_facts: tuple[tuple[str, FinancialFact | None], ...],
    *,
    require_same_period: bool,
) -> tuple[tuple[FinancialFact, FinancialFact] | None, MetricResult | None]:
    early = _validate_presence_and_status(metric_name, named_facts)
    if early is not None:
        return None, early
    left = named_facts[0][1]
    right = named_facts[1][1]
    assert left is not None and right is not None
    facts = (left, right)
    typed_named = ((named_facts[0][0], left), (named_facts[1][0], right))
    issues = _validate_requirements(metric_name, typed_named) + _validate_common_context(facts)
    if require_same_period:
        issues += _same_duration_period(left, right)
    rejected = _not_comparable_if_issues(metric_name, facts, issues)
    return (None, rejected) if rejected is not None else (facts, None)


def calculate_revenue_growth(
    current_revenue: FinancialFact | None,
    prior_revenue: FinancialFact | None,
) -> MetricResult:
    metric = MetricName.REVENUE_GROWTH
    prepared, rejected = _prepare_two_fact_metric(
        metric,
        (("current_revenue", current_revenue), ("prior_revenue", prior_revenue)),
        require_same_period=False,
    )
    if rejected is not None:
        return rejected
    assert prepared is not None
    current, prior = prepared
    current_period = current.fiscal_period
    prior_period = prior.fiscal_period
    period_issues: list[MetricIssue] = []
    if current_period.fiscal_year != prior_period.fiscal_year + 1:
        period_issues.append(MetricIssue(
            code=MetricIssueCode.PERIOD_MISMATCH,
            message="revenue growth requires consecutive fiscal years",
            fact_ids=(current.fact_id, prior.fact_id),
        ))
    current_days = (current_period.end_date - current_period.start_date).days
    prior_days = (prior_period.end_date - prior_period.start_date).days
    if abs(current_days - prior_days) > 7:
        period_issues.append(MetricIssue(
            code=MetricIssueCode.PERIOD_MISMATCH,
            message="revenue periods have materially different lengths",
            fact_ids=(current.fact_id, prior.fact_id),
        ))
    rejected = _not_comparable_if_issues(metric, prepared, tuple(period_issues))
    if rejected is not None:
        return rejected
    current_value = current.normalized_value()
    prior_value = prior.normalized_value()
    assert current_value is not None and prior_value is not None
    bad_denominator = _positive_denominator_result(metric, prepared, prior_value)
    if bad_denominator is not None:
        return bad_denominator
    return _result(
        metric,
        prepared,
        status=DataStatus.AVAILABLE,
        value=(current_value - prior_value) / abs(prior_value) * Decimal("100"),
    )


def calculate_operating_margin(
    operating_profit: FinancialFact | None,
    revenue: FinancialFact | None,
) -> MetricResult:
    return _calculate_simple_ratio(
        MetricName.OPERATING_MARGIN,
        "operating_profit",
        operating_profit,
        "revenue",
        revenue,
    )


def calculate_net_margin(
    net_income: FinancialFact | None,
    revenue: FinancialFact | None,
) -> MetricResult:
    return _calculate_simple_ratio(
        MetricName.NET_MARGIN,
        "net_income",
        net_income,
        "revenue",
        revenue,
    )


def calculate_operating_cash_flow_margin(
    operating_cash_flow: FinancialFact | None,
    revenue: FinancialFact | None,
) -> MetricResult:
    return _calculate_simple_ratio(
        MetricName.OPERATING_CASH_FLOW_MARGIN,
        "operating_cash_flow", operating_cash_flow, "revenue", revenue,
    )


def calculate_current_ratio(
    current_assets: FinancialFact | None,
    current_liabilities: FinancialFact | None,
) -> MetricResult:
    metric = MetricName.CURRENT_RATIO
    prepared, rejected = _prepare_two_fact_metric(
        metric,
        (("current_assets", current_assets), ("current_liabilities", current_liabilities)),
        require_same_period=True,
    )
    if rejected is not None:
        return rejected.model_copy(update={"unit": "ratio"})
    assert prepared is not None
    numerator = prepared[0].normalized_value()
    denominator = prepared[1].normalized_value()
    assert numerator is not None and denominator is not None
    invalid = _positive_denominator_result(metric, prepared, denominator)
    if invalid is not None:
        return invalid.model_copy(update={"unit": "ratio"})
    return _result(metric, prepared, status=DataStatus.AVAILABLE,
                   value=numerator / denominator).model_copy(update={"unit": "ratio"})


def _calculate_simple_ratio(
    metric: MetricName,
    numerator_name: str,
    numerator: FinancialFact | None,
    denominator_name: str,
    denominator: FinancialFact | None,
) -> MetricResult:
    prepared, rejected = _prepare_two_fact_metric(
        metric,
        ((numerator_name, numerator), (denominator_name, denominator)),
        require_same_period=True,
    )
    if rejected is not None:
        return rejected
    assert prepared is not None
    numerator_value = prepared[0].normalized_value()
    denominator_value = prepared[1].normalized_value()
    assert numerator_value is not None and denominator_value is not None
    bad_denominator = _positive_denominator_result(metric, prepared, denominator_value)
    if bad_denominator is not None:
        return bad_denominator
    return _result(
        metric,
        prepared,
        status=DataStatus.AVAILABLE,
        value=numerator_value / denominator_value * Decimal("100"),
    )


def calculate_roa(
    net_income: FinancialFact | None,
    opening_assets: FinancialFact | None,
    closing_assets: FinancialFact | None,
) -> MetricResult:
    return _calculate_return_on_average_balance(
        MetricName.ROA,
        net_income,
        opening_assets,
        closing_assets,
        "opening_assets",
        "closing_assets",
        required_attribution=AttributionScope.TOTAL,
    )


def calculate_roe(
    net_income: FinancialFact | None,
    opening_equity: FinancialFact | None,
    closing_equity: FinancialFact | None,
) -> MetricResult:
    return _calculate_return_on_average_balance(
        MetricName.ROE,
        net_income,
        opening_equity,
        closing_equity,
        "opening_equity",
        "closing_equity",
        required_attribution=AttributionScope.OWNERS_OF_PARENT,
    )


def _calculate_return_on_average_balance(
    metric: MetricName,
    net_income: FinancialFact | None,
    opening_balance: FinancialFact | None,
    closing_balance: FinancialFact | None,
    opening_name: str,
    closing_name: str,
    *,
    required_attribution: AttributionScope | None,
) -> MetricResult:
    named = (
        ("net_income", net_income),
        (opening_name, opening_balance),
        (closing_name, closing_balance),
    )
    early = _validate_presence_and_status(metric, named)
    if early is not None:
        return early
    assert net_income is not None and opening_balance is not None and closing_balance is not None
    facts = (net_income, opening_balance, closing_balance)
    typed_named = (
        ("net_income", net_income),
        (opening_name, opening_balance),
        (closing_name, closing_balance),
    )
    issues = list(_validate_requirements(metric, typed_named) + _validate_common_context(facts))
    income_period = net_income.fiscal_period
    opening_date = opening_balance.fiscal_period.end_date
    closing_date = closing_balance.fiscal_period.end_date
    if (
        opening_date != income_period.start_date - timedelta(days=1)
        or closing_date != income_period.end_date
        or opening_balance.fiscal_period.fiscal_year != income_period.fiscal_year - 1
        or closing_balance.fiscal_period.fiscal_year != income_period.fiscal_year
    ):
        issues.append(MetricIssue(
            code=MetricIssueCode.PERIOD_MISMATCH,
            message="opening and closing balances must match the adjacent income-period boundaries",
            fact_ids=tuple(fact.fact_id for fact in facts),
        ))
    if required_attribution is not None:
        if any(fact.attribution_scope != required_attribution for fact in facts):
            issues.append(MetricIssue(
                code=MetricIssueCode.ATTRIBUTION_SCOPE_MISMATCH,
                message=f"all inputs require attribution scope '{required_attribution.value}'",
                fact_ids=tuple(fact.fact_id for fact in facts),
            ))
    elif len({fact.attribution_scope for fact in facts}) != 1:
        issues.append(MetricIssue(
            code=MetricIssueCode.ATTRIBUTION_SCOPE_MISMATCH,
            message="net income and equity must have the same attribution scope",
            fact_ids=tuple(fact.fact_id for fact in facts),
        ))
    rejected = _not_comparable_if_issues(metric, facts, tuple(issues))
    if rejected is not None:
        return rejected
    income_value = net_income.normalized_value()
    opening_value = opening_balance.normalized_value()
    closing_value = closing_balance.normalized_value()
    assert income_value is not None and opening_value is not None and closing_value is not None
    average_balance = (opening_value + closing_value) / Decimal("2")
    bad_denominator = _positive_denominator_result(metric, facts, average_balance)
    if bad_denominator is not None:
        return bad_denominator
    return _result(
        metric,
        facts,
        status=DataStatus.AVAILABLE,
        value=income_value / average_balance * Decimal("100"),
    )


def calculate_debt_ratio(
    total_debt: FinancialFact | None,
    total_assets: FinancialFact | None,
) -> MetricResult:
    return _calculate_balance_sheet_ratio(
        MetricName.DEBT_RATIO,
        "total_debt",
        total_debt,
        "total_assets",
        total_assets,
    )


def calculate_debt_to_equity(
    total_debt: FinancialFact | None,
    total_equity: FinancialFact | None,
) -> MetricResult:
    return _calculate_balance_sheet_ratio(
        MetricName.DEBT_TO_EQUITY,
        "total_debt",
        total_debt,
        "total_equity",
        total_equity,
    )


def _calculate_balance_sheet_ratio(
    metric: MetricName,
    numerator_name: str,
    numerator: FinancialFact | None,
    denominator_name: str,
    denominator: FinancialFact | None,
) -> MetricResult:
    prepared, rejected = _prepare_two_fact_metric(
        metric,
        ((numerator_name, numerator), (denominator_name, denominator)),
        require_same_period=False,
    )
    if rejected is not None:
        return rejected
    assert prepared is not None
    period_issues: tuple[MetricIssue, ...] = ()
    if prepared[0].fiscal_period != prepared[1].fiscal_period:
        period_issues = (MetricIssue(
            code=MetricIssueCode.PERIOD_MISMATCH,
            message="balance-sheet inputs must have the same reporting date",
            fact_ids=(prepared[0].fact_id, prepared[1].fact_id),
        ),)
    numerator_value = prepared[0].normalized_value()
    denominator_value = prepared[1].normalized_value()
    assert numerator_value is not None and denominator_value is not None
    if numerator_value < 0:
        period_issues += (MetricIssue(
            code=MetricIssueCode.NEGATIVE_DEBT,
            message="total debt must not be negative",
            fact_ids=(prepared[0].fact_id,),
        ),)
    rejected = _not_comparable_if_issues(metric, prepared, period_issues)
    if rejected is not None:
        return rejected
    bad_denominator = _positive_denominator_result(metric, prepared, denominator_value)
    if bad_denominator is not None:
        return bad_denominator
    return _result(
        metric,
        prepared,
        status=DataStatus.AVAILABLE,
        value=numerator_value / denominator_value * Decimal("100"),
    )
