"""Tests for versioned financial-fact JSONL persistence."""

from datetime import date
from decimal import Decimal

from app.fact_store import (
    FactVerificationStatus,
    PersistedFactRecord,
    cache_matches,
    fact_merge_identity,
    load_fact_records,
    merge_extracted_fact_records,
    write_fact_records,
)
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


def record(source_hash: str = "hash-1") -> PersistedFactRecord:
    return PersistedFactRecord(
        extraction_rules_version="rules-v1",
        extractor_provider="fake",
        extractor_model="fake-model",
        source_content_sha256=source_hash,
        company="Airbus",
        reporting_year=2025,
        verification_status=FactVerificationStatus.VERIFIED,
        fact=FinancialFact(
            fact_id="fact-1",
            concept=FinancialConcept.REVENUE,
            company="Airbus",
            fiscal_period=FiscalPeriod(
                fiscal_year=2025,
                start_date=date(2025, 1, 1),
                end_date=date(2025, 12, 31),
                period_type=PeriodType.DURATION,
            ),
            value=Decimal("73420"),
            currency="EUR",
            scale=FinancialScale.MILLION,
            accounting_basis=AccountingBasis.IFRS,
            consolidation_scope=ConsolidationScope.CONSOLIDATED,
            source_document_year=2025,
            status=DataStatus.AVAILABLE,
            provenance=[SourceProvenance(
                chunk_id="airbus-income",
                source_filename="airbus.pdf",
                page_numbers=[4],
                evidence_text="Revenue 73,420",
            )],
        ),
    )


def test_fact_records_round_trip_as_utf8_jsonl(tmp_path) -> None:
    path = tmp_path / "facts.jsonl"

    write_fact_records(path, [record()])
    loaded = load_fact_records(path)

    assert len(loaded) == 1
    assert loaded[0].fact.value == Decimal("73420")
    assert loaded[0].verification_status == FactVerificationStatus.VERIFIED


def test_cache_identity_includes_source_rules_and_extractor() -> None:
    records = [record()]
    expected = {
        "rules_version": "rules-v1",
        "extractor_provider": "fake",
        "extractor_model": "fake-model",
        "source_content_sha256": "hash-1",
        "company": "Airbus",
        "reporting_year": 2025,
    }

    assert cache_matches(records, **expected)
    for field, value in (
        ("rules_version", "rules-v2"),
        ("extractor_model", "other-model"),
        ("source_content_sha256", "changed-source"),
        ("company", "Safran"),
        ("reporting_year", 2024),
    ):
        changed = dict(expected)
        changed[field] = value
        assert not cache_matches(records, **changed)


def test_empty_or_invalid_fact_cache_is_not_reused(tmp_path) -> None:
    missing = tmp_path / "missing.jsonl"
    assert load_fact_records(missing) == []

    invalid = tmp_path / "invalid.jsonl"
    invalid.write_text('{"bad": true}\n', encoding="utf-8")
    try:
        load_fact_records(invalid)
    except ValueError as exc:
        assert "line 1" in str(exc)
    else:
        raise AssertionError("invalid cache should be rejected")


def test_selective_merge_adds_new_identity_without_replacing_verified_fact() -> None:
    revenue = record()
    replacement_revenue = revenue.model_copy(
        update={
            "fact": revenue.fact.model_copy(
                update={"fact_id": "replacement-revenue", "value": Decimal("99999")}
            )
        }
    )
    operating_profit = revenue.model_copy(
        update={
            "fact": revenue.fact.model_copy(
                update={
                    "fact_id": "operating-profit",
                    "concept": FinancialConcept.OPERATING_PROFIT,
                    "value": Decimal("6082"),
                }
            )
        }
    )
    identities = {
        fact_merge_identity(revenue),
        fact_merge_identity(operating_profit),
    }

    merged = merge_extracted_fact_records(
        [revenue], [replacement_revenue, operating_profit], identities
    )

    assert {item.fact.fact_id for item in merged} == {"fact-1", "operating-profit"}
    assert next(
        item for item in merged if item.fact.concept == FinancialConcept.REVENUE
    ).fact.value == Decimal("73420")
