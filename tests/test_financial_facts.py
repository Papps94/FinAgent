"""Tests for typed financial facts and normalization."""

from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.financial_facts import (
    AccountingBasis,
    ConsolidationScope,
    DataStatus,
    FinancialConcept,
    FinancialFact,
    FinancialScale,
    FiscalPeriod,
    PeriodType,
    SourceProvenance,
)


def duration_period() -> FiscalPeriod:
    return FiscalPeriod(
        fiscal_year=2025,
        start_date=date(2025, 1, 1),
        end_date=date(2025, 12, 31),
        period_type=PeriodType.DURATION,
    )


def provenance() -> SourceProvenance:
    return SourceProvenance(
        chunk_id="chunk-1",
        source_filename="report.pdf",
        page_numbers=[8, 7, 8],
        section_path=["Financial statements", "Income statement"],
    )


def valid_fact(**changes: object) -> FinancialFact:
    values: dict[str, object] = {
        "fact_id": "fact-1",
        "concept": FinancialConcept.REVENUE,
        "company": "Airbus",
        "fiscal_period": duration_period(),
        "value": "73.420",
        "currency": " eur ",
        "scale": FinancialScale.BILLION,
        "accounting_basis": AccountingBasis.IFRS,
        "consolidation_scope": ConsolidationScope.CONSOLIDATED,
        "source_document_year": 2025,
        "provenance": [provenance()],
    }
    values.update(changes)
    return FinancialFact(**values)


def test_available_fact_is_typed_and_normalized() -> None:
    fact = valid_fact()

    assert fact.value == Decimal("73.420")
    assert fact.currency == "EUR"
    assert fact.normalized_value() == Decimal("73420000000.000")
    assert fact.provenance[0].page_numbers == (7, 8)
    assert fact.provenance[0].section_path == ("Financial statements", "Income statement")


def test_float_input_is_converted_without_binary_artifacts() -> None:
    fact = valid_fact(value=0.1, scale=FinancialScale.UNIT)

    assert fact.value == Decimal("0.1")


@pytest.mark.parametrize("missing_field", ["value", "currency", "scale", "provenance"])
def test_available_fact_requires_value_units_and_provenance(missing_field: str) -> None:
    replacement: object = [] if missing_field == "provenance" else None

    with pytest.raises(ValidationError):
        valid_fact(**{missing_field: replacement})


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
def test_available_fact_rejects_non_finite_values(value: str) -> None:
    with pytest.raises(ValidationError, match="finite"):
        valid_fact(value=value)


@pytest.mark.parametrize(
    "status",
    [DataStatus.MISSING, DataStatus.AMBIGUOUS, DataStatus.INVALID, DataStatus.NOT_COMPARABLE],
)
def test_unavailable_fact_carries_status_and_issue_without_value(status: DataStatus) -> None:
    fact = valid_fact(
        status=status,
        value=None,
        issues=["source contains conflicting values"],
    )

    assert fact.status == status
    assert fact.normalized_value() is None


def test_unavailable_fact_rejects_numeric_value_and_requires_issue() -> None:
    with pytest.raises(ValidationError, match="must not contain"):
        valid_fact(status=DataStatus.MISSING, issues=["not disclosed"])

    with pytest.raises(ValidationError, match="at least one issue"):
        valid_fact(status=DataStatus.MISSING, value=None, issues=[])


def test_period_validation_distinguishes_duration_and_instant() -> None:
    with pytest.raises(ValidationError, match="start_date before end_date"):
        FiscalPeriod(
            fiscal_year=2025,
            start_date=date(2025, 12, 31),
            end_date=date(2025, 12, 31),
            period_type=PeriodType.DURATION,
        )

    with pytest.raises(ValidationError, match="identical"):
        FiscalPeriod(
            fiscal_year=2025,
            start_date=date(2025, 1, 1),
            end_date=date(2025, 12, 31),
            period_type=PeriodType.INSTANT,
        )


def test_segment_scope_requires_a_segment_name() -> None:
    with pytest.raises(ValidationError, match="requires segment_name"):
        valid_fact(consolidation_scope=ConsolidationScope.SEGMENT)

    fact = valid_fact(
        consolidation_scope=ConsolidationScope.SEGMENT,
        segment_name="Commercial Aircraft",
    )
    assert fact.segment_name == "Commercial Aircraft"


def test_non_segment_fact_rejects_segment_name() -> None:
    with pytest.raises(ValidationError, match="only valid for segment"):
        valid_fact(segment_name="Commercial Aircraft")


def test_provenance_rejects_invalid_pages() -> None:
    with pytest.raises(ValidationError, match="positive integers"):
        SourceProvenance(
            chunk_id="chunk-1",
            source_filename="report.pdf",
            page_numbers=[0],
        )


def test_currency_must_be_a_three_letter_code() -> None:
    with pytest.raises(ValidationError, match="three-letter"):
        valid_fact(currency="euros")

