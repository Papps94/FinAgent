"""Tests for deterministic financial metric calculations."""

from datetime import date
from decimal import Decimal

import pytest

from app.financial_facts import (
    AccountingBasis,
    AttributionScope,
    ConsolidationScope,
    DataStatus,
    FinancialConcept,
    FinancialFact,
    FinancialScale,
    FiscalPeriod,
    PeriodType,
    SourceProvenance,
)
from app.financial_metrics import (
    METRIC_DEFINITIONS,
    MetricIssueCode,
    MetricName,
    calculate_debt_ratio,
    calculate_debt_to_equity,
    calculate_net_margin,
    calculate_operating_margin,
    calculate_revenue_growth,
    calculate_roa,
    calculate_roe,
    calculate_current_ratio,
    calculate_operating_cash_flow_margin,
)


def period(year: int, period_type: PeriodType) -> FiscalPeriod:
    if period_type == PeriodType.INSTANT:
        reporting_date = date(year, 12, 31)
        return FiscalPeriod(
            fiscal_year=year,
            start_date=reporting_date,
            end_date=reporting_date,
            period_type=period_type,
        )
    return FiscalPeriod(
        fiscal_year=year,
        start_date=date(year, 1, 1),
        end_date=date(year, 12, 31),
        period_type=period_type,
    )


def fact(
    concept: FinancialConcept,
    amount: str,
    *,
    year: int = 2025,
    period_type: PeriodType = PeriodType.DURATION,
    scale: FinancialScale = FinancialScale.MILLION,
    attribution: AttributionScope = AttributionScope.NOT_APPLICABLE,
    fact_id: str | None = None,
    **changes: object,
) -> FinancialFact:
    identifier = fact_id or f"{concept.value}-{year}-{period_type.value}"
    values: dict[str, object] = {
        "fact_id": identifier,
        "concept": concept,
        "company": "Example SA",
        "fiscal_period": period(year, period_type),
        "value": amount,
        "currency": "EUR",
        "scale": scale,
        "accounting_basis": AccountingBasis.IFRS,
        "consolidation_scope": ConsolidationScope.CONSOLIDATED,
        "attribution_scope": attribution,
        "source_document_year": 2025,
        "provenance": [SourceProvenance(
            chunk_id=f"chunk-{identifier}",
            source_filename="synthetic-report.pdf",
            page_numbers=[10],
            section_path=["Synthetic statements"],
        )],
    }
    values.update(changes)
    return FinancialFact(**values)


def issue_codes(result: object) -> set[MetricIssueCode]:
    return {issue.code for issue in result.issues}  # type: ignore[attr-defined]


def test_metric_catalog_has_explicit_formulas_and_input_requirements() -> None:
    assert set(METRIC_DEFINITIONS) == set(MetricName)
    for definition in METRIC_DEFINITIONS.values():
        assert definition.formula
        assert definition.formula_version == ("1.1" if definition.metric_name in {MetricName.ROA, MetricName.ROE} else "1.0")
        assert definition.inputs


def test_revenue_growth_uses_consecutive_comparable_years() -> None:
    current = fact(FinancialConcept.REVENUE, "110", year=2025)
    prior = fact(FinancialConcept.REVENUE, "100", year=2024)

    result = calculate_revenue_growth(current, prior)

    assert result.status == DataStatus.AVAILABLE
    assert result.value == Decimal("10.0")


def test_margin_metrics_use_decimal_formulas() -> None:
    revenue = fact(FinancialConcept.REVENUE, "100")
    operating_profit = fact(FinancialConcept.OPERATING_PROFIT, "20")
    net_income = fact(FinancialConcept.NET_INCOME, "12.5")

    assert calculate_operating_margin(operating_profit, revenue).value == Decimal("20.0")
    assert calculate_net_margin(net_income, revenue).value == Decimal("12.500")


def test_new_statement_ratios_require_verified_comparable_inputs() -> None:
    assets = fact(FinancialConcept.CURRENT_ASSETS, "150", period_type=PeriodType.INSTANT,
                  attribution=AttributionScope.TOTAL)
    liabilities = fact(FinancialConcept.CURRENT_LIABILITIES, "100", period_type=PeriodType.INSTANT,
                       attribution=AttributionScope.TOTAL)
    ratio = calculate_current_ratio(assets, liabilities)
    assert ratio.status == DataStatus.AVAILABLE
    assert ratio.value == Decimal("1.5")
    assert ratio.unit == "ratio"
    assert len(ratio.provenance) == 2
    assert calculate_current_ratio(assets, None).status == DataStatus.MISSING
    assert calculate_current_ratio(assets, liabilities.model_copy(update={"value": Decimal("0")})).status == DataStatus.INVALID
    prior = liabilities.model_copy(update={"fiscal_period": period(2024, PeriodType.INSTANT)})
    assert calculate_current_ratio(assets, prior).status == DataStatus.NOT_COMPARABLE

    cash_flow = fact(FinancialConcept.OPERATING_CASH_FLOW, "25", attribution=AttributionScope.TOTAL)
    revenue = fact(FinancialConcept.REVENUE, "100")
    assert calculate_operating_cash_flow_margin(cash_flow, revenue).value == Decimal("25.00")
    assert calculate_operating_cash_flow_margin(None, revenue).status == DataStatus.MISSING


def test_scale_normalization_makes_compatible_values_comparable() -> None:
    operating_profit = fact(FinancialConcept.OPERATING_PROFIT, "20", scale=FinancialScale.MILLION)
    revenue = fact(FinancialConcept.REVENUE, "100000", scale=FinancialScale.THOUSAND)

    result = calculate_operating_margin(operating_profit, revenue)

    assert result.value == Decimal("20.0")


def test_roa_uses_average_opening_and_closing_assets() -> None:
    income = fact(
        FinancialConcept.NET_INCOME_TOTAL,
        "10",
        attribution=AttributionScope.TOTAL,
    )
    opening = fact(
        FinancialConcept.TOTAL_ASSETS,
        "90",
        year=2024,
        period_type=PeriodType.INSTANT,
        attribution=AttributionScope.TOTAL,
    )
    closing = fact(
        FinancialConcept.TOTAL_ASSETS,
        "110",
        period_type=PeriodType.INSTANT,
        attribution=AttributionScope.TOTAL,
    )

    result = calculate_roa(income, opening, closing)

    assert result.value == Decimal("10.0")


def test_roe_uses_average_equity_with_matching_attribution() -> None:
    income = fact(
        FinancialConcept.NET_INCOME,
        "20",
        attribution=AttributionScope.OWNERS_OF_PARENT,
    )
    opening = fact(
        FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS,
        "80",
        year=2024,
        period_type=PeriodType.INSTANT,
        attribution=AttributionScope.OWNERS_OF_PARENT,
    )
    closing = fact(
        FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS,
        "120",
        period_type=PeriodType.INSTANT,
        attribution=AttributionScope.OWNERS_OF_PARENT,
    )

    result = calculate_roe(income, opening, closing)

    assert result.value == Decimal("20.0")


def test_debt_metrics_use_reporting_date_balances() -> None:
    debt = fact(FinancialConcept.TOTAL_DEBT, "40", period_type=PeriodType.INSTANT)
    assets = fact(FinancialConcept.TOTAL_ASSETS, "200", period_type=PeriodType.INSTANT)
    equity = fact(FinancialConcept.TOTAL_EQUITY, "100", period_type=PeriodType.INSTANT)

    assert calculate_debt_ratio(debt, assets).value == Decimal("20.0")
    assert calculate_debt_to_equity(debt, equity).value == Decimal("40.0")


def test_missing_input_returns_structured_missing_result() -> None:
    revenue = fact(FinancialConcept.REVENUE, "100")

    result = calculate_operating_margin(None, revenue)

    assert result.status == DataStatus.MISSING
    assert result.value is None
    assert MetricIssueCode.MISSING_INPUT in issue_codes(result)


@pytest.mark.parametrize(
    ("input_status", "expected_status", "expected_code"),
    [
        (DataStatus.AMBIGUOUS, DataStatus.AMBIGUOUS, MetricIssueCode.AMBIGUOUS_INPUT),
        (DataStatus.INVALID, DataStatus.INVALID, MetricIssueCode.INVALID_INPUT),
        (DataStatus.NOT_COMPARABLE, DataStatus.NOT_COMPARABLE, MetricIssueCode.NON_COMPARABLE_INPUT),
    ],
)
def test_unusable_fact_status_is_propagated(
    input_status: DataStatus,
    expected_status: DataStatus,
    expected_code: MetricIssueCode,
) -> None:
    unusable = fact(
        FinancialConcept.OPERATING_PROFIT,
        "20",
        status=input_status,
        value=None,
        issues=["synthetic data problem"],
    )
    revenue = fact(FinancialConcept.REVENUE, "100")

    result = calculate_operating_margin(unusable, revenue)

    assert result.status == expected_status
    assert expected_code in issue_codes(result)


@pytest.mark.parametrize(
    ("changed_field", "changed_value", "expected_code"),
    [
        ("company", "Other SA", MetricIssueCode.COMPANY_MISMATCH),
        ("currency", "USD", MetricIssueCode.CURRENCY_MISMATCH),
        ("accounting_basis", AccountingBasis.ADJUSTED, MetricIssueCode.ACCOUNTING_BASIS_MISMATCH),
        ("consolidation_scope", ConsolidationScope.PARENT_COMPANY, MetricIssueCode.CONSOLIDATION_SCOPE_MISMATCH),
    ],
)
def test_incompatible_context_is_not_silently_combined(
    changed_field: str,
    changed_value: object,
    expected_code: MetricIssueCode,
) -> None:
    profit = fact(FinancialConcept.OPERATING_PROFIT, "20")
    revenue = fact(FinancialConcept.REVENUE, "100", **{changed_field: changed_value})

    result = calculate_operating_margin(profit, revenue)

    assert result.status == DataStatus.NOT_COMPARABLE
    assert result.value is None
    assert expected_code in issue_codes(result)


def test_wrong_concept_is_invalid() -> None:
    wrong_numerator = fact(FinancialConcept.TOTAL_DEBT, "20", period_type=PeriodType.INSTANT)
    revenue = fact(FinancialConcept.REVENUE, "100")

    result = calculate_operating_margin(wrong_numerator, revenue)

    assert result.status == DataStatus.INVALID
    assert MetricIssueCode.WRONG_CONCEPT in issue_codes(result)


@pytest.mark.parametrize("denominator", ["0", "-10"])
def test_non_positive_denominators_are_invalid(denominator: str) -> None:
    profit = fact(FinancialConcept.OPERATING_PROFIT, "20")
    revenue = fact(FinancialConcept.REVENUE, denominator)

    result = calculate_operating_margin(profit, revenue)

    assert result.status == DataStatus.INVALID
    assert result.value is None


def test_revenue_growth_rejects_non_consecutive_periods() -> None:
    current = fact(FinancialConcept.REVENUE, "110", year=2025)
    prior = fact(FinancialConcept.REVENUE, "100", year=2023)

    result = calculate_revenue_growth(current, prior)

    assert result.status == DataStatus.NOT_COMPARABLE
    assert MetricIssueCode.PERIOD_MISMATCH in issue_codes(result)


def test_roe_rejects_attribution_mismatch() -> None:
    income = fact(
        FinancialConcept.NET_INCOME,
        "20",
        attribution=AttributionScope.OWNERS_OF_PARENT,
    )
    opening = fact(
        FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS,
        "80",
        year=2024,
        period_type=PeriodType.INSTANT,
        attribution=AttributionScope.TOTAL,
    )
    closing = fact(
        FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS,
        "120",
        period_type=PeriodType.INSTANT,
        attribution=AttributionScope.TOTAL,
    )

    result = calculate_roe(income, opening, closing)

    assert result.status == DataStatus.NOT_COMPARABLE
    assert MetricIssueCode.ATTRIBUTION_SCOPE_MISMATCH in issue_codes(result)


def test_average_balance_requires_dates_that_bracket_income_period() -> None:
    income = fact(FinancialConcept.NET_INCOME_TOTAL, "20", attribution=AttributionScope.TOTAL)
    opening = fact(
        FinancialConcept.TOTAL_ASSETS,
        "80",
        period_type=PeriodType.INSTANT,
        attribution=AttributionScope.TOTAL,
    )
    closing = fact(
        FinancialConcept.TOTAL_ASSETS,
        "120",
        period_type=PeriodType.INSTANT,
        attribution=AttributionScope.TOTAL,
    )

    result = calculate_roa(income, opening, closing)

    assert result.status == DataStatus.NOT_COMPARABLE
    assert MetricIssueCode.PERIOD_MISMATCH in issue_codes(result)


def test_return_ratios_reject_attribution_or_concept_substitution() -> None:
    owners_income = fact(FinancialConcept.NET_INCOME, "20", attribution=AttributionScope.OWNERS_OF_PARENT)
    total_income = fact(FinancialConcept.NET_INCOME_TOTAL, "22", attribution=AttributionScope.TOTAL)
    opening_assets = fact(FinancialConcept.TOTAL_ASSETS, "90", year=2024,
                          period_type=PeriodType.INSTANT, attribution=AttributionScope.TOTAL)
    closing_assets = fact(FinancialConcept.TOTAL_ASSETS, "110",
                          period_type=PeriodType.INSTANT, attribution=AttributionScope.TOTAL)
    opening_equity = fact(FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS, "80", year=2024,
                          period_type=PeriodType.INSTANT, attribution=AttributionScope.OWNERS_OF_PARENT)
    closing_equity = fact(FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS, "120",
                          period_type=PeriodType.INSTANT, attribution=AttributionScope.OWNERS_OF_PARENT)
    total_equity = fact(FinancialConcept.TOTAL_EQUITY, "140",
                        period_type=PeriodType.INSTANT, attribution=AttributionScope.TOTAL)

    assert calculate_roa(total_income, opening_assets, closing_assets).status == DataStatus.AVAILABLE
    assert MetricIssueCode.WRONG_CONCEPT in issue_codes(
        calculate_roa(owners_income, opening_assets, closing_assets))
    assert calculate_roe(owners_income, opening_equity, closing_equity).status == DataStatus.AVAILABLE
    assert MetricIssueCode.WRONG_CONCEPT in issue_codes(
        calculate_roe(owners_income, opening_equity, total_equity))
    assert MetricIssueCode.WRONG_CONCEPT in issue_codes(
        calculate_roe(total_income, opening_equity, closing_equity))


@pytest.mark.parametrize("opening_year,opening_date,closing_year", [
    (2023, date(2023, 12, 31), 2025),  # Not the immediately preceding year.
    (2024, date(2024, 6, 30), 2025),  # Same fiscal year label, wrong balance date.
    (2025, date(2024, 12, 31), 2025),  # Correct date, wrong fiscal year label.
    (2024, date(2024, 12, 31), 2024),  # Closing balance mislabeled as prior year.
])
def test_return_ratios_require_adjacent_opening_and_closing_balance_periods(
    opening_year: int, opening_date: date, closing_year: int,
) -> None:
    income = fact(FinancialConcept.NET_INCOME_TOTAL, "20", attribution=AttributionScope.TOTAL)
    opening = fact(FinancialConcept.TOTAL_ASSETS, "80", year=opening_year,
                   period_type=PeriodType.INSTANT, attribution=AttributionScope.TOTAL,
                   fiscal_period=FiscalPeriod(fiscal_year=opening_year, start_date=opening_date,
                                              end_date=opening_date, period_type=PeriodType.INSTANT))
    closing = fact(FinancialConcept.TOTAL_ASSETS, "120", year=closing_year,
                   period_type=PeriodType.INSTANT, attribution=AttributionScope.TOTAL,
                   fiscal_period=period(closing_year, PeriodType.INSTANT))

    result = calculate_roa(income, opening, closing)
    assert result.status == DataStatus.NOT_COMPARABLE
    assert result.value is None
    assert MetricIssueCode.PERIOD_MISMATCH in issue_codes(result)


def test_return_ratio_accepts_non_calendar_fiscal_year_boundaries() -> None:
    income = fact(FinancialConcept.NET_INCOME_TOTAL, "12", attribution=AttributionScope.TOTAL,
                  fiscal_period=FiscalPeriod(fiscal_year=2025, start_date=date(2024, 4, 1),
                                             end_date=date(2025, 3, 31), period_type=PeriodType.DURATION))
    opening_date = date(2024, 3, 31)
    closing_date = date(2025, 3, 31)
    opening = fact(FinancialConcept.TOTAL_ASSETS, "90", year=2024,
                   period_type=PeriodType.INSTANT, attribution=AttributionScope.TOTAL,
                   fiscal_period=FiscalPeriod(fiscal_year=2024, start_date=opening_date,
                                              end_date=opening_date, period_type=PeriodType.INSTANT))
    closing = fact(FinancialConcept.TOTAL_ASSETS, "110", period_type=PeriodType.INSTANT,
                   attribution=AttributionScope.TOTAL,
                   fiscal_period=FiscalPeriod(fiscal_year=2025, start_date=closing_date,
                                              end_date=closing_date, period_type=PeriodType.INSTANT))
    assert calculate_roa(income, opening, closing).value == Decimal("12")


def test_negative_debt_is_invalid() -> None:
    debt = fact(FinancialConcept.TOTAL_DEBT, "-1", period_type=PeriodType.INSTANT)
    assets = fact(FinancialConcept.TOTAL_ASSETS, "100", period_type=PeriodType.INSTANT)

    result = calculate_debt_ratio(debt, assets)

    assert result.status == DataStatus.INVALID
    assert MetricIssueCode.NEGATIVE_DEBT in issue_codes(result)


def test_result_preserves_deduplicated_provenance_and_fact_ids() -> None:
    shared_source = SourceProvenance(
        chunk_id="shared-chunk",
        source_filename="synthetic-report.pdf",
        page_numbers=[5],
    )
    profit = fact(FinancialConcept.OPERATING_PROFIT, "20", provenance=[shared_source])
    revenue = fact(FinancialConcept.REVENUE, "100", provenance=[shared_source])

    result = calculate_operating_margin(profit, revenue)

    assert result.input_fact_ids == (profit.fact_id, revenue.fact_id)
    assert result.provenance == (shared_source,)


def test_metric_result_serializes_decimal_without_using_float_math() -> None:
    revenue = fact(FinancialConcept.REVENUE, "3")
    profit = fact(FinancialConcept.OPERATING_PROFIT, "1")

    result = calculate_operating_margin(profit, revenue)

    assert isinstance(result.value, Decimal)
    assert result.value == Decimal("33.33333333333333333333333333")
