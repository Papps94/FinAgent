"""Regression checks for the reviewed Phase 1 financial fact caches."""

from decimal import Decimal
from pathlib import Path

import pytest

from app.fact_extraction import EXTRACTION_RULES_VERSION
from app.fact_store import FactVerificationStatus, load_fact_records
from app.financial_facts import DataStatus, FinancialConcept
from app.financial_metrics import MetricIssueCode, calculate_revenue_growth, calculate_roa, calculate_roe


EXPECTED_FACTS = {
    ("airbus", 2024): {
        FinancialConcept.REVENUE: Decimal("69230"),
        FinancialConcept.NET_INCOME: Decimal("4232"),
        FinancialConcept.TOTAL_ASSETS: Decimal("129213"),
        FinancialConcept.TOTAL_EQUITY: Decimal("19696"),
        FinancialConcept.OPERATING_PROFIT: Decimal("5304"),
        FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS: Decimal("19606"),
    },
    ("airbus", 2025): {
        FinancialConcept.REVENUE: Decimal("73420"),
        FinancialConcept.NET_INCOME: Decimal("5221"),
        FinancialConcept.TOTAL_ASSETS: Decimal("134939"),
        FinancialConcept.TOTAL_EQUITY: Decimal("26184"),
        FinancialConcept.OPERATING_PROFIT: Decimal("6082"),
        FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS: Decimal("26104"),
    },
    ("safran", 2025): {
        FinancialConcept.REVENUE: Decimal("31189"),
        FinancialConcept.NET_INCOME: Decimal("7177"),
        FinancialConcept.TOTAL_ASSETS: Decimal("61814"),
        FinancialConcept.TOTAL_EQUITY: Decimal("15461"),
        FinancialConcept.OPERATING_PROFIT: Decimal("4308"),
        FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS: Decimal("14839"),
    },
}

NEW_CONCEPTS = {
    FinancialConcept.OPERATING_PROFIT,
    FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS,
}


def fact_path(company: str, year: int) -> Path:
    return Path("data/processed") / company / str(year) / "facts.jsonl"


@pytest.mark.parametrize(("company", "year"), EXPECTED_FACTS)
def test_reviewed_fact_cache_has_complete_verified_target_coverage(
    company: str,
    year: int,
) -> None:
    records = load_fact_records(fact_path(company, year))

    assert {record.fact.concept: record.fact.value for record in records} == EXPECTED_FACTS[
        (company, year)
    ]
    assert all(
        record.verification_status == FactVerificationStatus.VERIFIED
        and record.fact.status == DataStatus.AVAILABLE
        and record.fact.provenance
        and not record.validation_issues
        for record in records
    )
    assert all(
        record.extraction_rules_version
        in {"financial-fact-extraction-v3", EXTRACTION_RULES_VERSION}
        for record in records
        if record.fact.concept in NEW_CONCEPTS
    )


def test_vinci_new_fact_backfill_contains_verified_reviewed_result() -> None:
    records = {
        record.fact.concept: record
        for record in load_fact_records(fact_path("vinci", 2025))
    }

    owners_equity = records[FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS]
    operating_profit = records[FinancialConcept.OPERATING_PROFIT]

    assert owners_equity.fact.value == Decimal("30752")
    assert owners_equity.verification_status == FactVerificationStatus.VERIFIED
    assert owners_equity.fact.status == DataStatus.AVAILABLE
    assert operating_profit.fact.value == Decimal("9364")
    assert operating_profit.verification_status == FactVerificationStatus.VERIFIED
    assert operating_profit.fact.status == DataStatus.AVAILABLE
    assert operating_profit.validation_issues == ()
    assert operating_profit.fact.provenance[0].evidence_text == (
        "Operating income 9,364 8,783"
    )


def test_current_fact_coverage_supports_growth_and_owners_roe_but_not_roa() -> None:
    airbus_2024 = {
        record.fact.concept: record.fact
        for record in load_fact_records(fact_path("airbus", 2024))
    }
    airbus_2025 = {
        record.fact.concept: record.fact
        for record in load_fact_records(fact_path("airbus", 2025))
    }

    growth = calculate_revenue_growth(
        airbus_2025[FinancialConcept.REVENUE],
        airbus_2024[FinancialConcept.REVENUE],
    )
    roe = calculate_roe(
        airbus_2025[FinancialConcept.NET_INCOME],
        airbus_2024[FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS],
        airbus_2025[FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS],
    )
    roa = calculate_roa(
        None,  # The v4 cache has owners' income, not total net income.
        airbus_2024[FinancialConcept.TOTAL_ASSETS],
        airbus_2025[FinancialConcept.TOTAL_ASSETS],
    )
    invalid_roe = calculate_roe(
        airbus_2025[FinancialConcept.NET_INCOME],
        airbus_2024[FinancialConcept.TOTAL_EQUITY],
        airbus_2025[FinancialConcept.TOTAL_EQUITY],
    )

    assert growth.status == DataStatus.AVAILABLE
    assert roe.status == DataStatus.AVAILABLE
    assert roe.value == Decimal("5221") / ((Decimal("19606") + Decimal("26104")) / 2) * 100
    assert len(roe.provenance) >= 2
    assert roa.status == DataStatus.MISSING
    assert invalid_roe.status == DataStatus.INVALID
    assert MetricIssueCode.WRONG_CONCEPT in {issue.code for issue in invalid_roe.issues}
