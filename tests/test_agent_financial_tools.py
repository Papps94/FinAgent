"""Offline checks for read-only knowledge tools and guarded calculations."""

from datetime import date
from decimal import Decimal
from pathlib import Path

from app.agent_financial_tools import (KnowledgeSnapshot, calculate_financial_ratio,
                                       compare_financial_periods, get_validated_measures,
                                       load_snapshot, reconcile_statement_rows,
                                       explore_financial_statements)
from app.fact_repository import FactResolution
from app.fact_store import FactVerificationStatus
from app.financial_facts import (
    AccountingBasis, AttributionScope, ConsolidationScope, DataStatus,
    FinancialConcept, FinancialFact, FinancialScale, FiscalPeriod, PeriodType,
    SourceProvenance,
    EXPECTED_ATTRIBUTION,
)
from app.financial_knowledge_store import FinancialKnowledgeStore
from app.financial_metrics import MetricName
from app.statement_models import ValidationStatus


class EmptyProduction:
    def coverage(self):
        return {}

    def records(self):
        return []

    def resolve(self, *_args, **_kwargs):
        return FactResolution(DataStatus.MISSING, None, None, ("no v4 fact",))


def fact(concept: FinancialConcept, value: str, *, year: int = 2025,
         currency: str = "EUR", period_type: PeriodType = PeriodType.DURATION,
         attribution: AttributionScope | None = None) -> FinancialFact:
    start = date(year, 1, 1) if period_type == PeriodType.DURATION else date(year, 12, 31)
    return FinancialFact(
        fact_id=f"{concept.value}-{year}-{currency}", concept=concept,
        company="Example SA", fiscal_period=FiscalPeriod(
            fiscal_year=year, start_date=start, end_date=date(year, 12, 31),
            period_type=period_type,
        ), value=Decimal(value), currency=currency, scale=FinancialScale.MILLION,
        accounting_basis=AccountingBasis.IFRS,
        consolidation_scope=ConsolidationScope.CONSOLIDATED,
        attribution_scope=attribution or EXPECTED_ATTRIBUTION[concept],
        source_document_year=2025,
        provenance=(SourceProvenance(chunk_id=f"chunk-{concept.value}-{year}",
                                     source_filename="example.pdf", page_numbers=(3,),
                                     evidence_text=f"{concept.value} {value}"),),
    )


def knowledge(*facts: FinancialFact) -> KnowledgeSnapshot:
    view = KnowledgeSnapshot([], list(facts), {}, EmptyProduction())
    view.knowledge_companies.add("example-sa")
    return view


def test_verified_measures_are_traceable_and_missing_stays_missing() -> None:
    view = knowledge(fact(FinancialConcept.REVENUE, "100"))
    result = get_validated_measures("example-sa", [2025],
                                    [FinancialConcept.REVENUE, FinancialConcept.NET_INCOME],
                                    snapshot=view)
    assert [item["status"] for item in result["measures"]] == ["available", "missing"]
    assert result["measures"][0]["origin"] == "sqlite_knowledge"
    assert result["measures"][0]["fact"]["provenance"][0]["chunk_id"] == "chunk-revenue-2025"
    assert result["measures"][1]["fact"] is None


def test_conflicting_verified_knowledge_values_are_ambiguous() -> None:
    view = knowledge(fact(FinancialConcept.REVENUE, "100"),
                     fact(FinancialConcept.REVENUE, "101"))
    resolution = view.resolve("example-sa", 2025, FinancialConcept.REVENUE,
                              accounting_basis=AccountingBasis.IFRS,
                              consolidation_scope=ConsolidationScope.CONSOLIDATED)
    assert resolution.status == DataStatus.AMBIGUOUS
    assert resolution.fact is None


def test_unverified_mapping_is_distinct_from_genuine_missing_data() -> None:
    view = knowledge()
    view.issues[("example-sa", 2025, FinancialConcept.REVENUE)] = ["mapping_not_verified"]
    result = get_validated_measures("example-sa", [2025],
                                    [FinancialConcept.REVENUE, FinancialConcept.NET_INCOME],
                                    snapshot=view)["measures"]
    assert result[0]["availability"] == "unverified"
    assert result[0]["fact"] is None
    assert result[1]["availability"] == "missing"


def test_ratio_uses_existing_decimal_formula_and_rejects_incompatible_units() -> None:
    view = knowledge(fact(FinancialConcept.REVENUE, "100"),
                     fact(FinancialConcept.OPERATING_PROFIT, "20"))
    result = calculate_financial_ratio("example-sa", 2025, MetricName.OPERATING_MARGIN,
                                       snapshot=view)
    assert result["status"] == "available"
    assert Decimal(result["value"]) == Decimal("20")
    assert len(result["provenance"]) == 2
    incompatible = knowledge(fact(FinancialConcept.REVENUE, "100"),
                             fact(FinancialConcept.OPERATING_PROFIT, "20", currency="USD"))
    result = calculate_financial_ratio("example-sa", 2025, MetricName.OPERATING_MARGIN,
                                       snapshot=incompatible)
    assert result["status"] == "not_comparable"
    assert result["value"] is None


def test_prior_year_is_required_and_never_invented() -> None:
    view = knowledge(fact(FinancialConcept.REVENUE, "120"))
    result = calculate_financial_ratio("example-sa", 2025, MetricName.REVENUE_GROWTH,
                                       snapshot=view)
    assert result["status"] == "missing"
    assert result["value"] is None
    assert result["inputs"][1]["fiscal_year"] == 2024


def test_period_changes_are_decimal_source_backed_and_reversal_has_no_growth_rate() -> None:
    view = knowledge(fact(FinancialConcept.REVENUE, "100", year=2024),
                     fact(FinancialConcept.REVENUE, "125", year=2025),
                     fact(FinancialConcept.NET_INCOME, "-20", year=2024),
                     fact(FinancialConcept.NET_INCOME, "30", year=2025))
    result = compare_financial_periods(
        "example-sa", 2024, 2025,
        [FinancialConcept.REVENUE, FinancialConcept.NET_INCOME], snapshot=view)
    revenue, income = result["changes"]
    assert revenue["absolute_change_normalized"] == "25000000"
    assert revenue["percentage_change"] == "25.00"
    assert income["absolute_change_normalized"] == "50000000"
    assert income["percentage_change"] is None
    assert income["change_kind"] == "reversal"
    assert income["prior"]["provenance"][0]["page_numbers"] == [3]
    assert "not a causal bridge" in result["interpretation_limit"]


def test_period_comparison_never_computes_from_missing_or_incompatible_values() -> None:
    missing = knowledge(fact(FinancialConcept.REVENUE, "125", year=2025))
    result = compare_financial_periods("example-sa", 2024, 2025,
                                       [FinancialConcept.REVENUE], snapshot=missing)["changes"][0]
    assert result["status"] == "missing" and result["absolute_change_normalized"] is None
    incompatible = knowledge(fact(FinancialConcept.REVENUE, "100", year=2024),
                             fact(FinancialConcept.REVENUE, "125", year=2025, currency="USD"))
    result = compare_financial_periods("example-sa", 2024, 2025,
                                       [FinancialConcept.REVENUE], snapshot=incompatible)["changes"][0]
    assert result["status"] == "not_comparable"
    assert result["percentage_change"] is None


def test_safran_statement_bridge_uses_only_validated_comparative_rows() -> None:
    view = load_snapshot()
    statement = next(item for item in view.inventories
                     if item.company.casefold() == "safran" and item.reporting_year == 2025
                     and item.statement_type.value == "consolidated_income_statement")
    ids = {row.original_label: row.reported_measure_id for row in statement.measures}
    explored = explore_financial_statements("safran", 2025,
                                            "consolidated_income_statement", snapshot=view)
    assert any(row["reported_measure_id"] == ids["Financial income (loss)"]
               for row in explored["statements"][0]["rows"])
    result = reconcile_statement_rows(
        "safran", 2025, ids["Profit (loss) before tax"],
        [ids["Profit from operations"], ids["Financial income (loss)"]],
        snapshot=view)
    assert result["status"] == "reconciled"
    assert result["residuals"] == {2024: "0", 2025: "0"}
    assert result["target"]["change"] == "11128"
    assert [row["change"] for row in result["components"]] == ["116", "11012"]
    assert all(value["evidence"]["chunk_id"] for row in [result["target"], *result["components"]]
               for value in row["values"])
    assert "not proof" in result["interpretation_limit"]
    by_label = reconcile_statement_rows(
        "safran", 2025, "Profit (loss) before tax",
        ["Profit from operations", "Financial income (loss)"], snapshot=view)
    assert by_label["status"] == "reconciled"
    assert reconcile_statement_rows(
        "safran", 2025, "Unknown subtotal",
        ["Profit from operations", "Financial income (loss)"],
        snapshot=view)["issues"] == ["row_identity_invalid"]

    invalid_row = next(row for row in statement.measures
                       if row.reported_measure_id == ids["Financial income (loss)"])
    invalid_statement = statement.model_copy(update={"measures": tuple(
        row.model_copy(update={"validation_status": ValidationStatus.REVIEW_REQUIRED})
        if row.reported_measure_id == invalid_row.reported_measure_id else row
        for row in statement.measures)})
    guarded = KnowledgeSnapshot([invalid_statement], view.facts, view.issues,
                                view.production, view.qualifications)
    rejected = reconcile_statement_rows(
        "safran", 2025, ids["Profit (loss) before tax"],
        [ids["Profit from operations"], ids["Financial income (loss)"]],
        snapshot=guarded)
    assert rejected["status"] == "unavailable"
    assert rejected["issues"] == ["row_unverified_or_nonmonetary"]


def test_v4_fallback_is_exact_concept_scoped_and_explicit() -> None:
    class Production(EmptyProduction):
        def resolve(self, _company_id, _year, concept, **_kwargs):
            stored = fact(concept, "100")
            return FactResolution(DataStatus.AVAILABLE, stored, FactVerificationStatus.VERIFIED)

    fallback = KnowledgeSnapshot([], [], {}, Production())
    result = get_validated_measures("example-sa", [2025], [FinancialConcept.REVENUE],
                                    snapshot=fallback)["measures"][0]
    assert result["origin"] == "v4_fallback"
    assert result["status"] == "available"
    partial = KnowledgeSnapshot([], [fact(FinancialConcept.REVENUE, "100")], {}, Production())
    partial.knowledge_companies.add("example-sa")
    result = get_validated_measures("example-sa", [2025], [FinancialConcept.NET_INCOME],
                                    snapshot=partial)["measures"][0]
    assert result["origin"] == "v4_fallback"
    assert result["status"] == "available"
    assert result["fact"]["provenance"][0]["chunk_id"] == "chunk-net_income-2025"


def test_sqlite_snapshot_is_read_only(tmp_path: Path) -> None:
    database = tmp_path / "knowledge.sqlite3"
    FinancialKnowledgeStore(database).initialize()
    before = database.read_bytes()
    wal = tmp_path / "knowledge.sqlite3-wal"
    wal_before = wal.read_bytes() if wal.exists() else None
    view = load_snapshot(database, EmptyProduction())
    assert view.facts == []
    assert database.read_bytes() == before
    assert (wal.read_bytes() if wal.exists() else None) == wal_before
