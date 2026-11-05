"""Offline cross-workflow checks for exact-key financial data availability."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import financial_report_data, knowledge_analysis
from app.agent_financial_tools import KnowledgeSnapshot, get_validated_measures
from app.analysis_models import AnalysisMeasure, AnalysisRequest
from app.analysis_tools import run_financial_analysis
from app.fact_repository import FactResolution
from app.fact_store import FactVerificationStatus
from app.financial_facts import (
    AccountingBasis, AttributionScope, ConsolidationScope, DataStatus,
    FinancialConcept, FinancialFact, FinancialScale, FiscalPeriod,
    PeriodType, SourceProvenance,
)
from app.knowledge_analysis import KnowledgeAnalysisService
from app.knowledge_compatibility import compatibility_issues_by_key
from app.knowledge_fallback import CompatibleFinancialRepository
from app.statement_models import StatementType


def fact(concept: FinancialConcept, value: str, source: str) -> FinancialFact:
    return FinancialFact(
        fact_id=f"{source}-{concept.value}", concept=concept, company="Example SA",
        fiscal_period=FiscalPeriod(
            fiscal_year=2025, start_date=date(2025, 1, 1),
            end_date=date(2025, 12, 31), period_type=PeriodType.DURATION,
        ),
        value=Decimal(value), currency="EUR", scale=FinancialScale.MILLION,
        accounting_basis=AccountingBasis.IFRS,
        consolidation_scope=ConsolidationScope.CONSOLIDATED,
        attribution_scope=(AttributionScope.OWNERS_OF_PARENT
                           if concept == FinancialConcept.NET_INCOME
                           else AttributionScope.NOT_APPLICABLE),
        source_document_year=2025,
        provenance=(SourceProvenance(
            chunk_id=f"{source}-{concept.value}-chunk",
            source_filename=f"{source}.pdf", page_numbers=(42,),
            evidence_text=f"{concept.value} {value}",
        ),),
    )


class Production:
    def __init__(self, values: dict[FinancialConcept, FinancialFact]):
        self.values = values

    def coverage(self):
        return {"example-sa": ("Example SA", [2025])}

    def records(self):
        return [SimpleNamespace(company="Example SA", fact=item)
                for item in self.values.values()]

    def resolve(self, company_id, year, concept, **_kwargs):
        selected = self.values.get(concept) if (company_id, year) == ("example-sa", 2025) else None
        return (FactResolution(DataStatus.AVAILABLE, selected,
                               FactVerificationStatus.VERIFIED)
                if selected else FactResolution(DataStatus.MISSING, None, None,
                                                ("no matching persisted fact",)))


def _selection() -> AnalysisRequest:
    return AnalysisRequest(
        company_ids=["example-sa"], fiscal_years=[2025],
        metrics=[AnalysisMeasure.REVENUE, AnalysisMeasure.NET_INCOME,
                 AnalysisMeasure.NET_MARGIN],
    )


def _observation(response, concept: FinancialConcept):
    return next(item for item in response.observations if item.concept == concept)


@pytest.mark.parametrize("scenario", ["missing_sqlite", "missing_everywhere",
                                       "unverified_sqlite", "conflicting_verified"])
def test_chat_analysis_and_report_share_fact_availability_and_provenance(
    scenario: str, tmp_path: Path, monkeypatch,
) -> None:
    revenue = fact(FinancialConcept.REVENUE, "100", "knowledge")
    v4_income = fact(FinancialConcept.NET_INCOME, "20", "v4")
    v4_values = ({} if scenario == "missing_everywhere" else
                 {FinancialConcept.NET_INCOME: v4_income})
    if scenario == "conflicting_verified":
        v4_values[FinancialConcept.REVENUE] = fact(FinancialConcept.REVENUE, "110", "v4")
    production = Production(v4_values)
    issues = ({("example-sa", 2025, FinancialConcept.NET_INCOME):
               ["mapping_not_verified"]} if scenario == "unverified_sqlite" else {})
    candidates = ([SimpleNamespace(eligible=False, fiscal_year=2025,
                                   concept=FinancialConcept.NET_INCOME,
                                   exclusion_issues=("mapping_not_verified",))]
                  if scenario == "unverified_sqlite" else [])

    def inventory(statement_type=StatementType.CONSOLIDATED_INCOME_STATEMENT):
        return SimpleNamespace(
            company="Example SA", reporting_year=2025,
            statement_id=f"statement-{statement_type.value}",
            statement_type=statement_type,
        )

    class Documents:
        def __init__(self):
            self.job = SimpleNamespace(
                document=SimpleNamespace(
                    document_id="doc-1", company="Example SA", reporting_year=2025,
                    document_type="FY financial report",
                    status=SimpleNamespace(value="completed"),
                ),
                stored_filename="report.pdf", content_sha256="a" * 64,
                pages_path=tmp_path / "pages.jsonl", chunks_path=tmp_path / "chunks.jsonl",
            )

        def list(self):
            return [self.job]

        def find_completed(self, company_id, year):
            return self.job if (company_id, year) == ("example-sa", 2025) else None

    def converted(statement, *_args, **_kwargs):
        is_income = statement.statement_type == StatementType.CONSOLIDATED_INCOME_STATEMENT
        return SimpleNamespace(
            facts=(revenue,) if is_income else (),
            candidates=tuple(candidates) if is_income else (), issues=(),
        )

    monkeypatch.setattr(knowledge_analysis, "extract_statement_knowledge",
                        lambda _document, _embedding, _store, _extractor, _knowledge,
                        *, statement_type: SimpleNamespace(inventory=inventory(statement_type)))
    monkeypatch.setattr(knowledge_analysis, "map_statement_concepts",
                        lambda *_args: SimpleNamespace(result=object()))
    monkeypatch.setattr(knowledge_analysis, "qualify_statement_accounting_basis",
                        lambda *_args: SimpleNamespace(qualification=None))
    monkeypatch.setattr(knowledge_analysis, "convert_mapping_run_to_financial_facts", converted)
    analysis = KnowledgeAnalysisService(
        Documents(), knowledge_store=object(),
        production_repository_factory=lambda: production,
        embedding_factory=lambda: object(), vector_store_factory=lambda: object(),
        extractor_factory=lambda: object(), mapper_factory=lambda: object(),
    ).run(_selection())

    statement = inventory()
    run = SimpleNamespace(company="Example SA", statement_id=statement.statement_id)

    class CachedKnowledge:
        def list_concept_mappings(self):
            return [run]

        def inventory_by_statement_id(self, _statement_id):
            return statement

        def latest_inventory(self, **_kwargs):
            return statement

        def latest_validated_accounting_basis_qualification(self, _statement_id):
            return None

    monkeypatch.setenv("FINAGENT_JOB_DB", str(tmp_path / "absent-jobs.sqlite3"))
    monkeypatch.setattr(financial_report_data,
                        "convert_mapping_run_to_financial_facts", converted)
    report = financial_report_data.prepare_report_analysis(
        _selection(), knowledge_store=CachedKnowledge(),
        production_repository=production,
    )

    chat_snapshot = KnowledgeSnapshot([statement], [revenue], issues, production)
    chat = run_financial_analysis(_selection(), repository=chat_snapshot)
    measures = get_validated_measures(
        "example-sa", [2025], [FinancialConcept.REVENUE, FinancialConcept.NET_INCOME],
        snapshot=chat_snapshot,
    )["measures"]

    for response in (analysis, report):
        assert _observation(response, FinancialConcept.REVENUE).value == (
            None if scenario == "conflicting_verified" else Decimal("100")
        )
        income = _observation(response, FinancialConcept.NET_INCOME)
        assert income.value == (None if scenario in {"unverified_sqlite", "missing_everywhere"}
                                else Decimal("20"))
        assert ("v4.pdf" in {item.source_filename for item in response.sources}) == (
            scenario not in {"unverified_sqlite", "missing_everywhere"}
        )
    chat_items = {item["concept"]: item for item in chat.payload["financial_facts"]}
    for concept in (FinancialConcept.REVENUE, FinancialConcept.NET_INCOME):
        observed = _observation(analysis, concept)
        assert chat_items[concept.value]["status"] == observed.status.value
        assert chat_items[concept.value]["value"] == (
            str(observed.value) if observed.value is not None else None
        )
    assert measures[0]["origin"] == ("unavailable" if scenario == "conflicting_verified"
                                    else "sqlite_knowledge")
    assert measures[1]["origin"] == ("unavailable" if scenario in
                                    {"unverified_sqlite", "missing_everywhere"}
                                    else "v4_fallback")
    margin = next(item for item in analysis.calculated_metrics
                  if item.metric_name.value == "net_margin")
    assert (margin.value is not None) == (scenario == "missing_sqlite")
    if scenario == "missing_sqlite":
        assert margin.value == Decimal("20")
        assert any(item.code == "v4_fallback" for item in report.warnings)
        assert any(item["code"] == "v4_fallback" for item in chat.payload["warnings"])
        assert chat.payload["data_origins"]["example-sa"] == "mixed"
    else:
        assert margin.status != DataStatus.AVAILABLE
    if scenario == "unverified_sqlite":
        assert any(item.code == "knowledge_fallback_blocked" for item in report.warnings)
        assert any(item["code"] == "knowledge_fallback_blocked"
                   for item in chat.payload["warnings"])


def test_fallback_never_substitutes_wrong_attribution_for_owners_income() -> None:
    total_income = fact(FinancialConcept.NET_INCOME, "20", "v4").model_copy(
        update={"attribution_scope": AttributionScope.TOTAL}
    )
    repository = CompatibleFinancialRepository(
        Production({FinancialConcept.NET_INCOME: total_income}), [],
        {"example-sa": ("Example SA", [2025])},
    )
    result = repository.resolve(
        "example-sa", 2025, FinancialConcept.NET_INCOME,
        accounting_basis=AccountingBasis.IFRS,
        consolidation_scope=ConsolidationScope.CONSOLIDATED,
    )
    assert result.status == DataStatus.NOT_COMPARABLE
    assert result.fact is None
    assert repository.used_fallbacks == set()


def test_ambiguous_semantic_alternative_blocks_exact_concept_fallback() -> None:
    inventory = SimpleNamespace(
        company="Example SA", reporting_year=2025,
        measures=[SimpleNamespace(reported_measure_id="row-1",
                                  values=[SimpleNamespace(fiscal_year=2025)])],
    )
    mapping = SimpleNamespace(mappings=[SimpleNamespace(
        reported_measure_id="row-1",
        alternative_concept_ids=["net_income_attributable_owners"],
    )])
    result = SimpleNamespace(candidates=(), issues=[SimpleNamespace(
        code="mapping_ambiguous", concept_id=None, reported_measure_id="row-1",
        fiscal_year=None,
    )])
    issues = compatibility_issues_by_key(result, inventory, mapping)
    key = ("example-sa", 2025, FinancialConcept.NET_INCOME)
    assert issues[key] == ["mapping_ambiguous"]
    repository = CompatibleFinancialRepository(
        Production({FinancialConcept.NET_INCOME:
                    fact(FinancialConcept.NET_INCOME, "20", "v4")}),
        [], {"example-sa": ("Example SA", [2025])}, issues,
    )
    resolution = repository.resolve(
        "example-sa", 2025, FinancialConcept.NET_INCOME,
        accounting_basis=AccountingBasis.IFRS,
        consolidation_scope=ConsolidationScope.CONSOLIDATED,
    )
    assert resolution.status == DataStatus.AMBIGUOUS
    assert resolution.fact is None
    assert key in repository.blocked_fallbacks
