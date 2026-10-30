"""Offline report generation, validation, jobs, and download contracts."""

from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

from app.analysis_models import (
    AnalysisComparison, AnalysisRequest, AnalysisResponse, AnalysisResultStatus,
    AnalysisSelection, AnalysisSource, CalculatedMetric, ComparisonType,
    FinancialObservation,
)
from app.financial_facts import (
    AccountingBasis, AttributionScope, ConsolidationScope, DataStatus,
    FinancialConcept, FinancialScale, FiscalPeriod,
)
from app.financial_metrics import MetricName
from app.financial_report_commentary import CommentaryOutcome, deterministic_commentary, generate_commentary
from app.financial_report_director import DirectedOutcome, generate_directed_report
from app.financial_report_dynamic import render_directed_report
from app.llm import GeneratedAnswer
from app.models import AnswerSource
from app.financial_report_jobs import ReportJobStore, ReportManager, ReportNotFoundError
from app.financial_report_models import ReportRequest, ReportStatus
from app.financial_report_pdf import render_financial_report
from app.financial_report_pdf import _financial_chart
from app.financial_report_editorial import _observation_chart, _paired_chart, _cash_chart
from app.financial_report_presentation import (
    build_research_insights, earnings_divergences, percentage_point_change,
)
from app.financial_report_charts import (
    liquidity_benchmark, paired_metric_trends, paired_margin_slope,
    reconciled_waterfall,
)
from app.financial_report_data import prepare_report_analysis
from app.main import app, get_report_manager


def request(companies: list[str] | None = None, years: list[int] | None = None) -> ReportRequest:
    selected = companies or ["airbus"]
    return ReportRequest(report_type="single_company" if len(selected) == 1 else "company_comparison",
                         company_ids=selected, fiscal_years=years or [2025])


def test_editorial_cover_displays_optional_chat_focus(tmp_path):
    focused = ReportRequest(report_type="single_company", company_ids=["airbus"],
                            fiscal_years=[2025], focus_areas=["profitability", "cash_flow"])
    path = tmp_path / "focused.pdf"
    render_financial_report(path, focused, analysis(), "", "deterministic")
    cover = PdfReader(path).pages[0].extract_text()
    assert "RESEARCH FOCUS" in cover
    assert "PROFITABILITY, CASH FLOW" in cover


def analysis(companies: list[str] | None = None, years: list[int] | None = None,
             *, unavailable: bool = False) -> AnalysisResponse:
    selected = companies or ["airbus"]
    periods = years or [2025]
    observations = []
    sources = []
    metrics = []
    for index, company in enumerate(selected, start=1):
        for year in periods:
            source_id = f"S{index}-{year}"
            sources.append(AnalysisSource(source_id=source_id, chunk_id=f"chunk-{company}-{year}",
                                          source_filename=f"{company}-{year}.pdf", page_numbers=[3],
                                          section_path=["Income statement"],
                                          evidence_text="Revenue 73,420 69,230"))
            observations.append(FinancialObservation(
                observation_id=f"{company}-{year}-revenue", company_id=company,
                company=company.title(), fiscal_year=year, concept=FinancialConcept.REVENUE,
                label="Revenue", status=DataStatus.AVAILABLE,
                value=Decimal("69230" if year == 2024 else "73420"),
                normalized_value=Decimal("69230000000" if year == 2024 else "73420000000"),
                currency="EUR", scale=FinancialScale.MILLION,
                accounting_basis=AccountingBasis.IFRS,
                consolidation_scope=ConsolidationScope.CONSOLIDATED,
                attribution_scope=AttributionScope.NOT_APPLICABLE,
                fiscal_period=FiscalPeriod(fiscal_year=year, start_date=f"{year}-01-01",
                                           end_date=f"{year}-12-31", period_type="duration"),
                fact_id=f"fact-{company}-{year}", verification_status="verified",
                source_ids=[source_id], issues=[],
            ))
            if unavailable:
                observations.append(observations[-1].model_copy(update={
                    "observation_id": f"{company}-{year}-assets",
                    "concept": FinancialConcept.TOTAL_ASSETS, "label": "Total assets",
                    "status": DataStatus.AMBIGUOUS, "value": None, "normalized_value": None,
                    "source_ids": [], "issues": ["conflicting evidence"],
                }))
            metrics.append(CalculatedMetric(
                metric_id=f"{company}-{year}-growth", company_id=company,
                company=company.title(), fiscal_year=year,
                metric_name=MetricName.REVENUE_GROWTH, label="Revenue growth",
                accounting_basis=AccountingBasis.IFRS,
                consolidation_scope=ConsolidationScope.CONSOLIDATED,
                status=DataStatus.AVAILABLE, value=Decimal("6.05"), unit="percent",
                formula="(revenue-current / revenue-prior - 1) * 100",
                formula_version="test", input_fact_ids=[f"fact-{company}-{year}"],
                source_ids=[source_id], issues=[],
            ))
    comparisons = [AnalysisComparison(
        comparison_id=f"compare-{year}", comparison_type=ComparisonType.CROSS_COMPANY,
        measure="revenue", fiscal_year=year, status=DataStatus.NOT_COMPARABLE,
        member_ids=[f"{company}-{year}-revenue" for company in selected],
        issues=["Accounting periods differ"],
    ) for year in periods] if len(selected) > 1 else []
    selected_request = AnalysisRequest(company_ids=selected, fiscal_years=periods,
                                       metrics=["revenue", "revenue_growth"])
    return AnalysisResponse(
        status=AnalysisResultStatus.PARTIAL if unavailable else AnalysisResultStatus.COMPLETE,
        selection=AnalysisSelection(**selected_request.model_dump(exclude_none=True)),
        observations=observations, calculated_metrics=metrics,
        comparisons=comparisons, sources=sources, warnings=[],
    )


def test_report_selection_is_bounded_and_type_consistent() -> None:
    assert request(years=[2025, 2024, 2025]).fiscal_years == [2024, 2025]
    with pytest.raises(ValueError):
        ReportRequest(report_type="single_company", company_ids=["airbus", "safran"], fiscal_years=[2025])
    with pytest.raises(ValueError):
        ReportRequest(report_type="company_comparison", company_ids=["airbus"], fiscal_years=[2025])


def test_directed_report_consumes_shared_research_and_renders_validated_blocks(tmp_path: Path) -> None:
    selected = request()
    validated = analysis()
    quote = "As a result, the reported movement was recognized in financial income."
    research_source = AnswerSource(
        source_id="S9", chunk_id="airbus-note", company="Airbus",
        reporting_year=2025, document_type="Financial report",
        source_filename="airbus-2025.pdf", page_numbers=[251],
        section_path=["Financial notes"], content_type="narrative",
        similarity_score=0.9,
    )
    used = {}

    def research(question, **kwargs):
        if not used:
            used.update(kwargs)
        return GeneratedAnswer(
            answer="The note describes an accounting mechanism [S9].",
            sources=[research_source],
            tool_results=[{"tool_name": "search_reports", "payload": {"sources": [{
                "source_id": "S9", "chunk_id": "airbus-note", "company": "Airbus",
                "reporting_year": 2025, "source_filename": "airbus-2025.pdf",
                "page_numbers": [251], "text": quote,
            }]}}],
        )

    def compose(**kwargs):
        assert "research_memo" in kwargs["input_text"]
        return __import__("json").dumps({
            "version": "1", "headline": "Airbus reported validated revenue for the selected year.",
            "headline_source_ids": ["S1-2025"],
            "sections": [
                {"title": "Financial performance", "deck": "A validated view",
                 "blocks": [
                     {"kind": "data_grid", "item_ids": ["airbus-2025-revenue"]},
                     {"kind": "narrative", "text": "Airbus revenue is available in the validated statement.",
                      "source_ids": ["S1-2025"]},
                 ]},
                {"title": "Research context", "deck": "Document evidence",
                 "blocks": [
                     {"kind": "quote", "text": quote, "evidence_quote": quote,
                      "source_ids": ["S9"]},
                     {"kind": "narrative", "text": "The accounting note provides context for the reported figures.",
                      "source_ids": ["S9"]},
                 ]},
            ],
        })

    outcome = generate_directed_report(selected, validated, research_engine=research,
                                       generate=compose)
    assert outcome.plan is not None
    assert used["purpose"] == "report_research"
    assert used["source_id_start"] == 1  # Synthetic S1-2025 is not a numeric source label.
    assert outcome.research_sources[0]["pages"] == [251]
    pdf = tmp_path / "directed.pdf"
    render_directed_report(pdf, selected, validated, outcome.plan,
                           outcome.research_sources)
    text = "\n".join(page.extract_text() for page in PdfReader(pdf).pages)
    assert "Financial performance" in text
    assert "EUR 73.42bn" in text
    assert "airbus-2025.pdf" in text


def _comparison_plan(*, deck: str = "Validated comparative performance") -> dict:
    return {
        "version": "1",
        "headline": "Airbus and Safran have validated reported revenue in FY2025.",
        "headline_source_ids": ["S1-2025", "S2-2025"],
        "sections": [
            {"title": "Performance across companies", "deck": deck,
             "blocks": [{"kind": "narrative",
                         "text": "Both companies have validated revenue observations.",
                         "source_ids": ["S1-2025", "S2-2025"]}]},
            {"title": "Limits of comparison", "deck": "Source-aware conclusion",
             "blocks": [{"kind": "narrative",
                         "text": "The validated observations support a limited comparison.",
                         "source_ids": ["S1-2025", "S2-2025"]}]},
        ],
    }


def test_multi_company_plan_accepts_substantive_editorial_deck_without_repair() -> None:
    import json

    calls = []

    def compose(**kwargs):
        calls.append(kwargs)
        return json.dumps(_comparison_plan(deck="Comparing validated financial performance " * 7))

    outcome = generate_directed_report(
        request(["airbus", "safran"], [2024, 2025]),
        analysis(["airbus", "safran"], [2024, 2025]),
        research_engine=lambda *_args, **_kwargs: GeneratedAnswer("No additional passage.", []),
        generate=compose,
    )
    assert outcome.plan is not None
    assert outcome.plan_repaired is False
    assert len(calls) == 2  # Draft and editorial review.
    assert all(call["verbosity"] == "high" for call in calls)


def test_editor_receives_actual_analytical_brief_not_just_research_memo() -> None:
    import json
    brief = "Focus on cash conversion and liquidity; do not center net income."
    chosen = ReportRequest(report_type="company_comparison",
                           company_ids=["airbus", "safran"], fiscal_years=[2024, 2025],
                           analytical_brief=brief)
    payloads = []
    def compose(**kwargs):
        payloads.append(json.loads(kwargs["input_text"]))
        return json.dumps(_comparison_plan())
    outcome = generate_directed_report(
        chosen, analysis(["airbus", "safran"], [2024, 2025]),
        research_engine=lambda *_args, **_kwargs: GeneratedAnswer("No passage.", []),
        generate=compose,
    )
    assert outcome.plan is not None
    assert len(payloads) == 2
    assert all(payload["reader_brief"] == brief for payload in payloads)


def test_editorial_review_expands_only_with_validated_sources() -> None:
    import json
    chosen = request(["airbus", "safran"], [2024, 2025])
    initial = _comparison_plan()
    expanded = _comparison_plan()
    expanded["sections"][0]["blocks"][0]["text"] = (
        "Airbus and Safran both have validated revenue observations. "
        "The evidence supports describing each issuer, but a financial cause "
        "cannot be inferred from these observations alone."
    )
    responses = [initial, expanded]
    payloads = []
    def compose(**kwargs):
        payloads.append(json.loads(kwargs["input_text"]))
        return json.dumps(responses.pop(0))
    outcome = generate_directed_report(
        chosen, analysis(["airbus", "safran"], [2024, 2025]),
        research_engine=lambda *_args, **_kwargs: GeneratedAnswer("No passage.", []),
        generate=compose,
    )
    assert outcome.plan_expanded is True
    assert outcome.plan.sections[0].blocks[0].text == expanded["sections"][0]["blocks"][0]["text"]
    assert "draft_plan" in payloads[1]


def test_rejected_financial_claim_gets_targeted_repair_without_weakening_validation() -> None:
    import json
    draft = _comparison_plan()
    draft["sections"][0]["blocks"].append({
        "kind": "narrative", "text": "Airbus had invented revenue of 123456.",
        "source_ids": ["S1-2025"],
    })
    repaired = _comparison_plan()
    repaired["sections"][0]["blocks"].append({
        "kind": "narrative", "text": "Airbus has validated revenue evidence.",
        "source_ids": ["S1-2025"],
    })
    responses = [draft, repaired, repaired]
    payloads = []
    def compose(**kwargs):
        payloads.append(json.loads(kwargs["input_text"]))
        return json.dumps(responses.pop(0))
    outcome = generate_directed_report(
        request(["airbus", "safran"], [2024, 2025]),
        analysis(["airbus", "safran"], [2024, 2025]),
        research_engine=lambda *_args, **_kwargs: GeneratedAnswer("No passage.", []),
        generate=compose,
    )
    assert outcome.plan is not None and outcome.rejected_blocks == 0
    assert outcome.plan_repaired is True
    assert "accepted_plan" in payloads[1]
    assert "123456" not in str(outcome.plan.model_dump())


def test_research_passages_reserve_space_for_each_company() -> None:
    from app.financial_report_director import _research_passages
    def result(company, index):
        return {"source_id": f"S{index}", "chunk_id": f"c{index}",
                "company": company, "text": "evidence " * 80,
                "similarity_score": 0.99 if company == "Safran" else 0.1}
    research = GeneratedAnswer("", [], tool_results=[
        {"tool_name": "search_reports", "payload": {"sources": [
            *[result("Safran", index) for index in range(1, 60)],
            result("Airbus", 60),
        ]}},
    ])
    selected = _research_passages([research], set(), ["airbus", "safran"])
    assert any(item["company"] == "Airbus" for item in selected)
    assert selected[0]["company"] == "Airbus"


def test_report_research_repairs_only_missing_document_coverage() -> None:
    import json
    calls = []
    planner_payloads = []

    def research(_question, **kwargs):
        calls.append(kwargs)
        company = "Airbus" if len(calls) == 1 else "Safran"
        source_id = f"S{kwargs['source_id_start']}"
        return GeneratedAnswer("Source-backed observation.", [], tool_results=[{
            "tool_name": "search_reports", "payload": {"sources": [{
                "source_id": source_id, "chunk_id": f"{company}-note",
                "company": company, "reporting_year": 2025,
                "source_filename": f"{company}.pdf", "page_numbers": [12],
                "text": "The change reflects documented financial-statement movements.",
            }]},
        }])

    def compose(**kwargs):
        planner_payloads.append(json.loads(kwargs["input_text"]))
        return json.dumps(_comparison_plan())

    outcome = generate_directed_report(
        request(["airbus", "safran"], [2024, 2025]),
        analysis(["airbus", "safran"], [2024, 2025]),
        research_engine=research,
        generate=compose,
    )
    assert outcome.plan is not None
    assert len(calls) == 2
    assert all(call["research_depth"] == "deep" for call in calls)
    assert {item["company"] for item in planner_payloads[0]["research_passages"]} == {
        "Airbus", "Safran"}


def test_period_movement_prose_needs_exact_derived_number_and_both_sources() -> None:
    from app.financial_report_director import (DirectedPlan, _validate_plan,
                                               _validated_period_movements,
                                               _numeric_aliases)
    from app.financial_report_dynamic import build_data_catalog, build_visual_catalog
    selected = request()
    validated = analysis()
    comparison = GeneratedAnswer("Observed period movement.", [], tool_results=[{
        "tool_name": "compare_financial_periods", "payload": {
            "company_id": "airbus", "prior_year": 2024, "current_year": 2025,
            "changes": [{"concept": "revenue", "status": "available",
                         "prior": {"value": "100"}, "current": {"value": "125",
                                                                "currency": "EUR", "scale": "million"},
                         "absolute_change": "25", "display_percentage_change": "25.00",
                         "change_kind": "ordinary", "source_ids": ["S91", "S92"]}]},
    }])
    assert _validated_period_movements([comparison])[0]["absolute_change"] == "25"
    assert "+11,012" in _numeric_aliases("11012")
    assert "-5,180" in _numeric_aliases("-5180")
    base = _comparison_plan()
    base["sections"][0]["blocks"][0]["text"] = "Airbus revenue changed by +25 EUR million."
    base["sections"][0]["blocks"][0]["source_ids"] = ["S91", "S92"]
    base["sections"][1]["blocks"][0]["source_ids"] = ["S1-2025"]
    base["headline"] = "Airbus reported validated revenue for FY2025."
    base["headline_source_ids"] = ["S1-2025"]
    plan = DirectedPlan.model_validate(base)
    accepted, rejected = _validate_plan(
        plan, selected, validated, [], build_data_catalog(selected, validated),
        build_visual_catalog(selected, validated), {"S91", "S92"},
        {"+25": [["S91", "S92"]]},
    )
    assert rejected == 0
    missing_citation = plan.model_copy(deep=True)
    missing_citation.sections[0].blocks[0].source_ids.pop()
    with pytest.raises(ValueError, match="Insufficient validated report content"):
        _validate_plan(
            missing_citation, selected, validated, [],
            build_data_catalog(selected, validated), build_visual_catalog(selected, validated),
            {"S91", "S92"}, {"+25": [["S91", "S92"]]},
        )


def test_editorial_review_keeps_sound_draft_when_expansion_is_heavily_pruned() -> None:
    import json
    base = _comparison_plan()
    candidate = _comparison_plan()
    candidate["sections"][0]["blocks"][0]["text"] *= 4
    candidate["sections"][0]["blocks"].extend({
        "kind": "narrative", "text": f"Unsupported figure {999000 + i}.",
        "source_ids": ["S1-2025"], "evidence_quote": "", "item_ids": [],
        "visual_id": "", "label": "",
    } for i in range(12))
    calls = []
    def compose(**kwargs):
        calls.append(kwargs)
        return json.dumps(base if len(calls) == 1 else candidate)
    outcome = generate_directed_report(
        request(["airbus", "safran"], [2024, 2025]),
        analysis(["airbus", "safran"], [2024, 2025]),
        research_engine=lambda *_args, **_kwargs: GeneratedAnswer("No passage.", []),
        generate=compose,
    )
    assert outcome.plan is not None
    assert outcome.plan_expanded is False
    assert outcome.plan.sections[0].blocks[0].text == base["sections"][0]["blocks"][0]["text"]
    assert len(calls) == 3  # draft, review, bounded repair


def test_report_request_persists_brief_and_verified_model_selection(tmp_path: Path,
                                                                   monkeypatch) -> None:
    from app.model_catalog import _account_models
    monkeypatch.delenv("OPENAI_REPORT_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_REPORT_REASONING_EFFORT", raising=False)
    monkeypatch.setattr("app.model_catalog._account_models",
                        lambda _window: frozenset({"gpt-6-sol"}))
    store = ReportJobStore(tmp_path / "jobs.sqlite3", tmp_path / "artifacts")
    chosen = ReportRequest(report_type="single_company", company_ids=["airbus"],
                           fiscal_years=[2025], analytical_brief="  Explain cash conversion.  ",
                           model="gpt-6-sol", reasoning_effort="high")
    job = store.create(chosen)
    assert job.request.analytical_brief == "Explain cash conversion."
    assert job.model_requested == "gpt-6-sol"
    assert job.reasoning_effort_requested == "high"


def test_comparison_visual_catalog_offers_only_validated_rich_charts() -> None:
    from app.financial_report_dynamic import _available_items, _draw_visual, build_visual_catalog
    chosen = request(["airbus", "safran"], [2024, 2025])
    result = prepare_report_analysis(chosen.analysis_request())
    catalog = build_visual_catalog(chosen, result)
    assert "margin_trends:operating_margin" in catalog
    assert "paired_metrics:airbus" in catalog
    assert "paired_metrics:safran" in catalog
    assert "liquidity:2025" in catalog
    assert "cashflow:multi_year" in catalog
    items = _available_items(chosen, result)
    for key in ("margin_trends:operating_margin", "liquidity:2025",
                "cashflow:multi_year", "paired_metrics:airbus"):
        drawing = _draw_visual(catalog[key], items)
        assert drawing is not None and drawing.height > 100


def test_reconciled_waterfall_rejects_unbalanced_or_sparse_bridges() -> None:
    balanced = reconciled_waterfall(
        Decimal("-859"), [("Operating profit", Decimal("116")),
                          ("FX hedging", Decimal("11012"))], Decimal("10269"),
        prior_year=2024, current_year=2025, title="Pre-tax result", unit="EUR million")
    assert balanced is not None and balanced.height > 200
    assert reconciled_waterfall(
        Decimal("-859"), [("Operating profit", Decimal("116")),
                          ("FX hedging", Decimal("11012"))], Decimal("10268"),
        prior_year=2024, current_year=2025, title="Pre-tax result", unit="EUR million") is None
    assert reconciled_waterfall(Decimal("1"), [("Only", Decimal("1"))], Decimal("2"),
                                prior_year=2024, current_year=2025,
                                title="Incomplete", unit="EUR million") is None


def test_paired_margin_slope_requires_nonnegative_validated_series() -> None:
    rows = [("Operating margin", 2024, 2025, Decimal("14.3"), Decimal("13.2")),
            ("Cash-flow margin", 2024, 2025, Decimal("17.1"), Decimal("18.3"))]
    assert paired_margin_slope(rows, title="Margins") is not None
    assert paired_margin_slope(rows[:1], title="Too little") is None
    assert paired_margin_slope(rows[:-1] + [
        ("Cash-flow margin", 2024, 2025, Decimal("-1"), Decimal("18.3"))],
        title="Invalid") is None


def test_unreconciled_research_bridge_is_not_offered_to_editor() -> None:
    from app.financial_report_dynamic import _available_items, _draw_visual, build_visual_catalog
    selected = request(["airbus", "safran"], [2024, 2025])
    result = prepare_report_analysis(selected.analysis_request())
    bridge = {
        "company": "safran", "status": "reconciled", "reporting_year": 2025,
        "target": {"label": "Profit before tax", "source_ids": ["S1"],
                   "values": [{"fiscal_year": 2024, "value": "-859", "currency": "EUR", "scale": "million"},
                              {"fiscal_year": 2025, "value": "10269", "currency": "EUR", "scale": "million"}]},
        "components": [
            {"label": "Operating profit", "change": "116", "source_ids": ["S2"]},
            {"label": "Financial income", "change": "11012", "source_ids": ["S3"]},
        ], "residuals": {2024: "0", 2025: "0"},
    }
    catalog = build_visual_catalog(selected, result, [bridge])
    assert "waterfall:safran:2025:0" in catalog
    assert catalog["waterfall:safran:2025:0"]["source_ids"] == ["S1", "S2", "S3"]
    drawing = _draw_visual(catalog["waterfall:safran:2025:0"], _available_items(selected, result))
    assert drawing is not None and drawing.height > 200
    assert not any(key.startswith("waterfall:") for key in
                   build_visual_catalog(selected, result, [{**bridge, "status": "partial"}]))
    bad = {**bridge, "components": [*bridge["components"][:-1],
                                     {**bridge["components"][-1], "change": "11011"}]}
    assert not any(key.startswith("waterfall:") for key in
                   build_visual_catalog(selected, result, [bad]))
    nonzero = {**bridge, "residuals": {2024: "0", 2025: "1"}}
    assert not any(key.startswith("waterfall:") for key in
                   build_visual_catalog(selected, result, [nonzero]))


def test_directed_source_appendix_includes_only_cited_references() -> None:
    from app.financial_report_editorial import _source_map, _styles
    selected = request(["airbus", "safran"], [2024, 2025])
    result = analysis(["airbus", "safran"], [2024, 2025])
    cited = result.sources[0]
    table = _source_map(selected, result, {}, _styles(),
                        used_override={cited.source_id}, detailed=True)[0]
    assert len(table._cellvalues) == 2  # Header and one cited document only.
    assert len(table._cellvalues[0]) == 3  # Document, page and source IDs stay inspectable.


def test_multi_company_plan_repairs_only_schema_error_then_revalidates(caplog) -> None:
    import json

    responses = [_comparison_plan(deck="DO_NOT_LOG_THIS_SENTINEL" + "X" * 700),
                 _comparison_plan()]
    payloads = []

    def compose(**kwargs):
        payloads.append(json.loads(kwargs["input_text"]))
        return json.dumps(responses[len(payloads) - 1])

    outcome = generate_directed_report(
        request(["airbus", "safran"], [2024, 2025]),
        analysis(["airbus", "safran"], [2024, 2025]),
        research_engine=lambda *_args, **_kwargs: GeneratedAnswer("No additional passage.", []),
        generate=compose,
    )
    assert outcome.plan is not None
    assert outcome.plan_repaired is True
    assert len(payloads) == 2
    assert payloads[1]["validation_errors"] == [
        {"path": "sections.0.deck", "type": "string_too_long", "max_length": 600}]
    assert "DO_NOT_LOG_THIS_SENTINEL" not in caplog.text


def test_multi_company_plan_repair_failure_is_safe_and_bounded(caplog) -> None:
    import json

    calls = []
    invalid = _comparison_plan(deck="DO_NOT_LOG_THIS_SENTINEL" + "X" * 700)

    def compose(**kwargs):
        calls.append(kwargs)
        return json.dumps(invalid)

    outcome = generate_directed_report(
        request(["airbus", "safran"], [2024, 2025]),
        analysis(["airbus", "safran"], [2024, 2025]),
        research_engine=lambda *_args, **_kwargs: GeneratedAnswer("No additional passage.", []),
        generate=compose,
    )
    assert outcome.plan is None
    assert outcome.reason == "plan_repair_failed"
    assert len(calls) == 2
    assert "DO_NOT_LOG_THIS_SENTINEL" not in caplog.text


def test_repaired_plan_still_rejects_unsupported_causal_claim() -> None:
    import json

    invalid = _comparison_plan(deck="X" * 701)
    repaired = _comparison_plan()
    repaired["sections"][0]["blocks"].append({
        "kind": "callout", "text": "The earnings reversal occurred because of hedging.",
        "source_ids": ["S1-2025"], "evidence_quote": "A fabricated cause.",
    })
    drafts = [invalid, repaired, repaired]

    def compose(**_kwargs):
        return json.dumps(drafts.pop(0))

    outcome = generate_directed_report(
        request(["airbus", "safran"], [2024, 2025]),
        analysis(["airbus", "safran"], [2024, 2025]),
        research_engine=lambda *_args, **_kwargs: GeneratedAnswer("No additional passage.", []),
        generate=compose,
    )
    assert outcome.plan is not None
    assert outcome.plan_repaired is True
    assert outcome.rejected_blocks == 1
    assert all("because of hedging" not in block.text
               for section in outcome.plan.sections for block in section.blocks)


def test_directed_report_rejects_fabricated_causal_quote() -> None:
    from app.financial_report_director import DirectedBlock, DirectedPlan, DirectedSection, _validate_plan
    selected, validated = request(), analysis()
    plan = DirectedPlan(version="1", headline="Airbus reported validated revenue for the selected year.",
                        headline_source_ids=["S1-2025"], sections=[
        DirectedSection(title="Performance", blocks=[
            DirectedBlock(kind="narrative", text="Airbus revenue is available.",
                          source_ids=["S1-2025"]),
            DirectedBlock(kind="callout", text="Airbus earnings rose because of hedging.",
                          source_ids=["S9"], evidence_quote="Fabricated passage."),
        ]),
        DirectedSection(title="Conclusion", blocks=[
            DirectedBlock(kind="narrative", text="The validated record supports a limited assessment.",
                          source_ids=["S1-2025"]),
        ]),
    ])
    accepted, rejected = _validate_plan(plan, selected, validated,
                                        [{"source_id": "S9", "text": "As a result, the outcome changed."}],
                                        {}, {}, {"S9"})
    assert rejected == 1
    assert all(block.evidence_quote != "Fabricated passage."
               for section in accepted.sections for block in section.blocks)


def test_directed_verbatim_note_may_contain_nonfinancial_note_number() -> None:
    from app.financial_report_director import DirectedBlock, DirectedPlan, DirectedSection, _validate_plan
    quote = "The Group applies the accounting policy described in IFRS 9."
    plan = DirectedPlan(version="1", headline="Airbus reported validated revenue for the selected year.",
                        headline_source_ids=["S1-2025"], sections=[
        DirectedSection(title="Validated performance", blocks=[
            DirectedBlock(kind="narrative", text="Airbus revenue is available.",
                          source_ids=["S1-2025"]),
        ]),
        DirectedSection(title="Accounting note", blocks=[
            DirectedBlock(kind="quote", text=quote, evidence_quote=quote,
                          source_ids=["S9"]),
        ]),
    ])
    accepted, rejected = _validate_plan(plan, request(), analysis(),
                                        [{"source_id": "S9", "text": quote}], {}, {}, {"S9"})
    assert rejected == 0
    assert accepted.sections[1].blocks[0].text == quote


def test_report_job_uses_validated_directed_plan_and_saves_safe_audit(tmp_path: Path,
                                                                     monkeypatch) -> None:
    import json
    from app.financial_report_director import DirectedBlock, DirectedPlan, DirectedSection
    store = ReportJobStore(tmp_path / "jobs.sqlite3", tmp_path / "artifacts")
    manager = ReportManager(store)
    store.initialize()
    chosen = request()
    plan = DirectedPlan(version="1", headline="Airbus reported validated revenue for the selected year.",
                        headline_source_ids=["S1-2025"], sections=[
        DirectedSection(title="Financial performance", blocks=[
            DirectedBlock(kind="data_grid", item_ids=["airbus-2025-revenue"]),
            DirectedBlock(kind="narrative", text="Airbus revenue is available.",
                          source_ids=["S1-2025"]),
        ]),
        DirectedSection(title="Evidence limits", blocks=[
            DirectedBlock(kind="narrative", text="The available result does not establish a cause.",
                          source_ids=["S1-2025"]),
        ]),
    ])
    monkeypatch.setattr("app.financial_report_jobs.prepare_report_analysis", lambda _request: analysis())
    monkeypatch.setattr("app.financial_report_jobs.generate_directed_report",
                        lambda *_args, **_kwargs: DirectedOutcome(plan, [], True,
                                                                   model_used="mock-model"))
    monkeypatch.setattr("app.financial_report_jobs.generate_commentary",
                        lambda *_args, **_kwargs: pytest.fail("Editorial fallback must not run"))
    manager.submit(chosen)
    completed = manager.process_one(store.claim_next())
    assert completed.status == ReportStatus.COMPLETED
    assert completed.report_mode == "gpt_directed"
    assert completed.commentary_accepted is True
    assert "Financial performance" in " ".join(
        page.extract_text() for page in PdfReader(manager.download_path(completed.report_id)).pages)
    audit = json.loads(store.artifact_path(completed.report_id).with_suffix(
        ".research.json").read_text(encoding="utf-8"))
    assert audit["plan"]["version"] == "1"
    assert audit["plan_repaired"] is False
    assert audit["validated_data"]["airbus-2025-revenue"]["display"] == "EUR 73.42bn"
    assert audit["validated_reconciliations"] == []
    assert audit["tool_trace"] == []


@pytest.mark.parametrize("companies,years", [
    (["airbus"], [2025]), (["airbus"], [2024, 2025]),
    (["airbus", "safran"], [2025]),
])
def test_pdf_uses_exact_validated_values_and_sources(tmp_path: Path, companies, years) -> None:
    chosen = request(companies, years)
    result = analysis(companies, years, unavailable=True)
    path = tmp_path / "report.pdf"
    render_financial_report(path, chosen, result, deterministic_commentary(result),
                            "deterministic_fallback", generated_at=datetime(2025, 12, 31, tzinfo=UTC))
    reader = PdfReader(path)
    text = "\n".join(page.extract_text() for page in reader.pages)
    assert len(reader.pages) >= 2
    assert "EUR 73.42bn" in text
    assert "Total assets" not in text  # unavailable figures are not printed as data
    assert "require review" in text
    assert "revenue" in text.lower()
    if len(years) > 1:
        assert "6.05%" in text
    else:
        assert "6.05%" not in text
    assert "/ p. 3" in text and "chunk" not in text.lower()
    assert "2025-12-31" in text
    if len(companies) > 1:
        assert "cross-company comparisons did not pass" in text
        assert "Revenue - normalized" not in text
    if len(years) > 1:
        assert "2024" in text and "2025" in text


def test_editorial_insights_require_compatible_periods_and_source_ids() -> None:
    chosen = request(years=[2024, 2025])
    result = analysis(years=[2024, 2025])
    insights = build_research_insights(chosen, result)
    momentum = next(item for item in insights if item.title == "Revenue momentum")
    assert "increased" in momentum.text and "6.05%" in momentum.text
    assert set(momentum.source_ids) == {"S1-2024", "S1-2025"}
    changed = result.model_copy(update={"observations": [
        item.model_copy(update={"accounting_basis": AccountingBasis.ADJUSTED})
        if item.fiscal_year == 2024 else item for item in result.observations
    ]})
    assert not any(item.title == "Revenue momentum"
                   for item in build_research_insights(chosen, changed))


def test_editorial_anomaly_is_observation_not_causal_explanation() -> None:
    chosen = request(years=[2024, 2025])
    result = analysis(years=[2024, 2025])
    income = [item.model_copy(update={
        "concept": FinancialConcept.NET_INCOME, "label": "Net income attributable to owners",
        "observation_id": f"income-{item.fiscal_year}",
        "value": Decimal("-200" if item.fiscal_year == 2024 else "300"),
    }) for item in result.observations]
    result = result.model_copy(update={"observations": [*result.observations, *income]})
    anomaly = next(item for item in build_research_insights(chosen, result)
                   if item.title == "Earnings swing requires explanation")
    assert "net income attributable to owners moved from -200" in anomaly.text
    assert "not its cause" in anomaly.text
    assert set(anomaly.source_ids) == {"S1-2024", "S1-2025"}


def test_real_report_prioritizes_safran_reversal_and_declining_margin() -> None:
    chosen = request(["airbus", "safran"], [2024, 2025])
    result = prepare_report_analysis(chosen.analysis_request())
    reversal = next(item for item in earnings_divergences(chosen, result)
                    if item.company == "Safran")
    assert reversal.prior_income.value == Decimal("-667")
    assert reversal.current_income.value == Decimal("7177")
    assert percentage_point_change(reversal.current_margin, reversal.prior_margin) == Decimal("-1.31")
    insight = next(item for item in build_research_insights(chosen, result)
                   if item.title == "Earnings swing requires explanation")
    assert "not its cause" in insight.text
    assert set(reversal.source_ids).issubset(set(insight.source_ids))
    assert _paired_chart(result, chosen, "operating_margin", "Margins") is not None
    assert _cash_chart(result, chosen) is not None


def test_real_comparison_pdf_has_complementary_amounts_and_liquidity(tmp_path: Path) -> None:
    chosen = request(["airbus", "safran"], [2024, 2025])
    result = prepare_report_analysis(chosen.analysis_request())
    path = tmp_path / "comparative.pdf"
    render_financial_report(path, chosen, result, deterministic_commentary(result),
                            "deterministic_fallback")
    text = "\n".join(page.extract_text() for page in PdfReader(path).pages)
    assert "REPORTED REVENUE / SUPPORTING AMOUNTS" in text
    assert "EUR 69.23bn" in text and "EUR 31.19bn" in text
    assert "TOTAL EQUITY" in text and "CURRENT RATIO" in text
    assert "-1.31 pp" in text and "+0.62 pp" in text
    assert "Safran net income attributable to owners moved from -667" in text


def test_sparse_single_company_report_omits_unsupported_cash_section(tmp_path: Path) -> None:
    chosen = request(["vinci"], [2025])
    result = prepare_report_analysis(chosen.analysis_request())
    path = tmp_path / "sparse.pdf"
    render_financial_report(path, chosen, result, deterministic_commentary(result),
                            "deterministic_fallback")
    pages = PdfReader(path).pages
    text = "\n".join(page.extract_text() for page in pages)
    assert len(pages) <= 4
    assert "05 / CASH GENERATION" not in text
    assert "No verified operating cash-flow measure" in text
    assert "FINANCIAL POSITION" in text and "SOURCE MAP" in text


def test_reusable_charts_reject_missing_or_negative_incompatible_data() -> None:
    assert paired_metric_trends([], title="Absent") is None
    assert paired_metric_trends([("Issuer", 2024, 2025,
                                  Decimal("-2"), Decimal("1"))], title="Invalid") is None
    assert liquidity_benchmark([("Issuer", Decimal("0.92"))], year=2025) is not None
    assert liquidity_benchmark([("Issuer", Decimal("-1"))], year=2025) is None


def test_editorial_chart_respects_cross_company_comparability() -> None:
    chosen = request(["airbus", "safran"], [2025])
    result = analysis(["airbus", "safran"], [2025])
    assert _observation_chart(result, chosen, "revenue", "Revenue") is None
    comparable_result = result.model_copy(update={"comparisons": [
        item.model_copy(update={"status": DataStatus.AVAILABLE, "issues": []})
        for item in result.comparisons
    ]})
    assert _observation_chart(comparable_result, chosen, "revenue", "Revenue") is not None


def test_report_model_override_does_not_change_chat_default(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-placeholder")
    monkeypatch.setenv("OPENAI_MODEL", "chat-model")
    monkeypatch.setenv("OPENAI_REPORT_MODEL", "report-model")
    seen: list[str | None] = []

    def offline_generate(**kwargs):
        seen.append(kwargs.get("model"))
        return "{}"

    monkeypatch.setattr("app.financial_report_commentary._generate_text", offline_generate)
    monkeypatch.setattr("app.financial_report_commentary._retrieve_qualitative_evidence",
                        lambda _result: [])
    generate_commentary(analysis())
    assert seen == ["report-model"]
    monkeypatch.delenv("OPENAI_REPORT_MODEL")
    generate_commentary(analysis())
    assert seen == ["report-model", None]
    from app.llm import _generate_text
    from types import SimpleNamespace
    calls = []
    client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: (
        calls.append(kwargs) or SimpleNamespace(output_text="offline"))))
    assert _generate_text(instructions="test", input_text="test", client=client) == "offline"
    assert calls[0]["model"] == "chat-model"


def test_commentary_falls_back_without_openai(monkeypatch) -> None:
    from app.llm import LLMServiceError
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-placeholder")
    monkeypatch.setattr("app.financial_report_commentary._generate_text",
                        lambda **_kwargs: (_ for _ in ()).throw(LLMServiceError("unavailable")))
    outcome = generate_commentary(analysis())
    assert outcome.source == "deterministic_fallback"
    assert outcome.fallback_reason == "provider_error"
    assert outcome.attempted and not outcome.accepted
    assert "validated financial observations" in outcome.text


def test_ai_commentary_rejects_new_numeric_claims(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-placeholder")
    monkeypatch.setattr("app.financial_report_commentary._generate_text",
                        lambda **_kwargs: "Revenue rose by 99% due to a merger.")
    assert generate_commentary(analysis()).source == "deterministic_fallback"


def test_ai_commentary_accepts_only_cited_structured_sections(monkeypatch) -> None:
    import json
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-placeholder")
    sections = {key: {"text": "The reported measure supports a limited assessment.",
                      "source_ids": ["S1-2025"], "evidence_quote": ""}
                for key in ("performance", "profitability", "balance_sheet",
                            "cash_flow", "ratios", "conclusion")}
    monkeypatch.setattr("app.financial_report_commentary._generate_text",
                        lambda **_kwargs: json.dumps(sections))
    outcome = generate_commentary(analysis())
    assert outcome.source == "ai_interpretation"
    assert json.loads(outcome.text)["performance"]["source_ids"] == ["S1-2025"]
    sections["performance"]["source_ids"] = ["S999"]
    partial = generate_commentary(analysis())
    assert partial.source == "ai_interpretation"
    assert json.loads(partial.text)["performance"]["text"] == ""
    sections = {key: {"text": "", "source_ids": [], "evidence_quote": ""}
                for key in sections}
    sections["performance"] = {"text": "Growth was driven by aircraft deliveries.",
                               "source_ids": ["S1-2025"], "evidence_quote": ""}
    assert generate_commentary(analysis()).source == "deterministic_fallback"


def test_commentary_scopes_supporting_year_and_42_comparison_regression(monkeypatch) -> None:
    """The 2023 growth support must not count as a selected report comparison."""
    import json
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-placeholder")
    result = analysis(["airbus", "safran"], [2023, 2024, 2025])
    comparisons = [result.comparisons[index % len(result.comparisons)].model_copy(update={
        "comparison_id": f"comparison-{index}",
        "fiscal_year": 2023 if index < 14 else (2024 if index < 28 else 2025),
    }) for index in range(42)]
    result = result.model_copy(update={"comparisons": comparisons})
    captured = {}
    sections = {key: {"text": "", "source_ids": [], "evidence_quote": ""}
                for key in ("performance", "profitability", "balance_sheet",
                            "cash_flow", "ratios", "conclusion")}
    sections["performance"] = {
        "text": "Airbus FY2025 revenue was 73,420; its validated revenue growth was 6.05%.",
        "source_ids": ["S1-2025"], "evidence_quote": "",
    }

    def fake_generate(**kwargs):
        captured.update(json.loads(kwargs["input_text"]))
        captured["instructions"] = kwargs["instructions"]
        return json.dumps(sections)

    monkeypatch.setattr("app.financial_report_commentary._generate_text", fake_generate)
    monkeypatch.setattr("app.financial_report_commentary._retrieve_qualitative_evidence",
                        lambda _result: [])
    outcome = generate_commentary(result, selected_years=[2024, 2025])
    assert outcome.source == "ai_interpretation"
    assert outcome.attempted and outcome.accepted
    assert len(captured["comparisons"]) == 28
    assert {item["year"] for item in captured["comparisons"]} == {2024, 2025}
    assert captured["selected_years"] == [2024, 2025]
    assert "without restating numeric figures" in captured["instructions"]
    assert any(item["year"] == 2023 and item["measure"] == "revenue"
               for item in captured["verified_facts"])
    assert not any(item["year"] == 2023 for item in captured["validated_metrics"])


def test_commentary_numeric_claims_require_exact_validated_value_and_source(monkeypatch) -> None:
    import json
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-placeholder")
    monkeypatch.setattr("app.financial_report_commentary._retrieve_qualitative_evidence",
                        lambda _result: [])
    sections = {key: {"text": "", "source_ids": [], "evidence_quote": ""}
                for key in ("performance", "profitability", "balance_sheet",
                            "cash_flow", "ratios", "conclusion")}
    sections["performance"] = {"text": "FY2025 revenue was 73,420 EUR million.",
                               "source_ids": ["S1-2025"], "evidence_quote": ""}
    monkeypatch.setattr("app.financial_report_commentary._generate_text",
                        lambda **_kwargs: json.dumps(sections))
    assert generate_commentary(analysis()).accepted
    sections["performance"]["text"] = "FY2025 revenue was 73,421 EUR million."
    rejected = generate_commentary(analysis())
    assert rejected.fallback_reason == "unsupported_numeric_claim"
    assert rejected.attempted and not rejected.accepted
    sections["performance"]["text"] = "FY2025 revenue was 73,420 EUR million."
    sections["performance"]["source_ids"] = ["S1-2024"]
    result = analysis(years=[2024, 2025])
    prior = result.observations[0].model_copy(update={"value": Decimal("69230")})
    result = result.model_copy(update={"observations": [prior, result.observations[1]]})
    rejected = generate_commentary(result)
    assert rejected.fallback_reason == "unsupported_numeric_claim"


def test_missing_credentials_skips_openai(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("app.financial_report_commentary._generate_text",
                        lambda **_kwargs: pytest.fail("OpenAI must not be called"))
    outcome = generate_commentary(analysis())
    assert outcome.fallback_reason == "missing_credentials"
    assert not outcome.attempted and not outcome.accepted


def test_unsupported_section_is_omitted_without_losing_supported_analysis(monkeypatch) -> None:
    import json
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-placeholder")
    monkeypatch.setattr("app.financial_report_commentary._retrieve_qualitative_evidence",
                        lambda _result: [])
    sections = {key: {"text": "", "source_ids": [], "evidence_quote": ""}
                for key in ("performance", "profitability", "balance_sheet",
                            "cash_flow", "ratios", "conclusion")}
    sections["performance"] = {"text": "FY2025 revenue was 73,420 EUR million.",
                               "source_ids": ["S1-2025"], "evidence_quote": ""}
    sections["profitability"] = {"text": "A fabricated 99% margin was reported.",
                                 "source_ids": ["S1-2025"], "evidence_quote": ""}
    monkeypatch.setattr("app.financial_report_commentary._generate_text",
                        lambda **_kwargs: json.dumps(sections))
    outcome = generate_commentary(analysis())
    assert outcome.accepted and outcome.source == "ai_interpretation"
    accepted = json.loads(outcome.text)
    assert "73,420" in accepted["performance"]["text"]
    assert accepted["profitability"]["text"] == ""
    assert "1 unsupported commentary section" in accepted["_validation_notice"]


def test_unsafe_numeric_sentence_is_removed_while_valid_sentence_remains(monkeypatch) -> None:
    import json
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-placeholder")
    monkeypatch.setattr("app.financial_report_commentary._retrieve_qualitative_evidence",
                        lambda _result: [])
    sections = {key: {"text": "", "source_ids": [], "evidence_quote": ""}
                for key in ("performance", "profitability", "balance_sheet",
                            "cash_flow", "ratios", "conclusion")}
    sections["performance"] = {
        "text": "FY2025 revenue was 73,420 EUR million. A 99% margin was also reported.",
        "source_ids": ["S1-2025"], "evidence_quote": "",
    }
    monkeypatch.setattr("app.financial_report_commentary._generate_text",
                        lambda **_kwargs: json.dumps(sections))
    outcome = generate_commentary(analysis())
    assert outcome.accepted
    accepted = json.loads(outcome.text)
    assert accepted["performance"]["text"] == "FY2025 revenue was 73,420 EUR million."
    assert "1 unsupported sentence" in accepted["_validation_notice"]


def test_qualitative_explanation_requires_exact_retrieved_quote(monkeypatch, tmp_path: Path) -> None:
    import json
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-placeholder")
    monkeypatch.setattr("app.financial_report_commentary._retrieve_qualitative_evidence",
                        lambda _result: [{"source_id": "Q1", "document": "airbus-report.pdf",
                                          "pages": [7], "text": "Higher deliveries supported revenue."}])
    sections = {key: {"text": "", "source_ids": [], "evidence_quote": ""}
                for key in ("performance", "profitability", "balance_sheet",
                            "cash_flow", "ratios", "conclusion")}
    sections["performance"] = {"text": "Revenue was driven by deliveries.",
                               "source_ids": ["Q1"],
                               "evidence_quote": "Higher deliveries supported revenue."}
    monkeypatch.setattr("app.financial_report_commentary._generate_text",
                        lambda **_kwargs: json.dumps(sections))
    result = analysis()
    outcome = generate_commentary(result)
    assert outcome.source == "ai_interpretation"
    assert json.loads(outcome.text)["_retrieved_sources"][0]["pages"] == [7]
    path = tmp_path / "cited.pdf"
    render_financial_report(path, request(), result, outcome.text, outcome.source)
    pdf_text = "\n".join(page.extract_text() for page in PdfReader(path).pages)
    assert "Q1" in pdf_text and "airbus-report.pdf" in pdf_text
    sections["performance"]["evidence_quote"] = "Unsupported fabricated sentence."
    assert generate_commentary(result).source == "deterministic_fallback"


def test_table_values_do_not_validate_causal_bridge_claim(monkeypatch) -> None:
    import json
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-placeholder")
    monkeypatch.setattr("app.financial_report_commentary._retrieve_qualitative_evidence",
                        lambda _result: [{"source_id": "Q1", "document": "report.pdf",
                                          "pages": [7],
                                          "text": "Foreign exchange gain (loss) (5,180) 5,832"}])
    sections = {key: {"text": "", "source_ids": [], "evidence_quote": ""}
                for key in ("performance", "profitability", "balance_sheet",
                            "cash_flow", "ratios", "conclusion")}
    sections["profitability"] = {
        "text": "The owners-attributable result changed direction. The foreign-exchange row "
                "is the directly evidenced bridge to that divergence.",
        "source_ids": ["S1-2025", "Q1"],
        "evidence_quote": "Foreign exchange gain (loss) (5,180) 5,832",
    }
    monkeypatch.setattr("app.financial_report_commentary._generate_text",
                        lambda **_kwargs: json.dumps(sections))
    result = generate_commentary(analysis())
    assert result.accepted
    accepted = json.loads(result.text)
    assert accepted["profitability"]["text"] == "The owners-attributable result changed direction."
    assert accepted["profitability"]["source_ids"] == ["S1-2025"]
    assert accepted["profitability"]["evidence_quote"] == ""


def test_qualitative_retrieval_reuses_filtered_existing_retriever(monkeypatch) -> None:
    from types import SimpleNamespace
    from app.financial_report_commentary import _retrieve_qualitative_evidence
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-placeholder")
    provider, store = object(), object()
    monkeypatch.setattr("app.embeddings.OpenAIEmbeddingProvider", lambda: provider)
    monkeypatch.setattr("app.vector_store.QdrantVectorStore.from_environment", lambda: store)
    calls = []

    def fake_retrieve(query, actual_provider, actual_store, **kwargs):
        calls.append((query, actual_provider, actual_store, kwargs))
        return [SimpleNamespace(chunk_id=f"{kwargs['company']}-chunk",
                                company=kwargs["company"],
                                reporting_year=kwargs["reporting_year"],
                                source_filename="indexed-report.pdf", page_numbers=[4],
                                text="Report explanation line.")]

    monkeypatch.setattr("app.retrieval.retrieve_chunks", fake_retrieve)
    result = analysis(["airbus", "safran"], [2024, 2025])
    passages = _retrieve_qualitative_evidence(result)
    assert [item["source_id"] for item in passages] == ["Q1", "Q2"]
    assert all(item["pages"] == [4] for item in passages)
    assert [(call[3]["company"], call[3]["reporting_year"], call[3]["top_k"])
            for call in calls] == [("airbus", 2025, 2), ("safran", 2025, 2)]
    assert all(call[1] is provider and call[2] is store for call in calls)


def test_safran_reversal_uses_complete_note_and_reconciles_pdf(monkeypatch, tmp_path: Path) -> None:
    """Real canonical source text may support a contributing FX explanation."""
    import json
    from app.financial_report_commentary import _retrieve_qualitative_evidence

    chosen = request(["airbus", "safran"], [2024, 2025])
    result = prepare_report_analysis(chosen.analysis_request())
    note = next(json.loads(line) for line in
                Path("data/processed/safran/2025/chunks.jsonl").open(encoding="utf-8")
                if json.loads(line)["chunk_id"].endswith("-0412"))
    quote = ("The Group does not apply hedge accounting to these derivatives (IFRS 9). "
             "As a result, any changes in the fair value of these instruments are recognized "
             "in full in “Financial income (loss)”.")
    assert quote in note["text"] and note["text"].find(quote) > 1200
    income = next(item for item in result.observations if item.company_id == "safran"
                  and item.fiscal_year == 2025 and item.concept == FinancialConcept.NET_INCOME)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-placeholder")
    monkeypatch.setattr("app.financial_report_commentary._retrieve_qualitative_evidence",
                        lambda _analysis: [{"source_id": "Q1", "company": "Safran",
                                            "chunk_id": note["chunk_id"],
                                            "reporting_year": 2025,
                                            "document": note["source_filename"],
                                            "pages": note["page_numbers"],
                                            "text": note["text"]}])
    sections = {key: {"text": "", "source_ids": [], "evidence_quote": ""}
                for key in ("performance", "profitability", "balance_sheet",
                            "cash_flow", "ratios", "conclusion")}
    sections["profitability"] = {
        "text": ("Safran's net income reversal was due in part to currency-hedging "
                 "fair-value changes recognized in financial income."),
        "source_ids": [*income.source_ids, "Q1"], "evidence_quote": quote,
    }
    sections["conclusion"] = {
        "text": "Safran's earnings drivers remain unresolved.",
        "source_ids": income.source_ids, "evidence_quote": "",
    }
    monkeypatch.setattr("app.financial_report_commentary._generate_text",
                        lambda **_kwargs: json.dumps(sections))
    outcome = generate_commentary(result, selected_years=[2024, 2025])
    assert outcome.accepted
    accepted = json.loads(outcome.text)
    assert accepted["_supported_anomalies"][0]["company"] == "Safran"
    pdf = tmp_path / "safran-reversal.pdf"
    render_financial_report(pdf, chosen, result, outcome.text, outcome.source)
    pages = [page.extract_text() for page in PdfReader(pdf).pages]
    assert "a source-backed contributing factor" in pages[0]
    assert "cause remains unverified" not in "\n".join(pages)
    assert "currency-hedging fair-value changes" in "\n".join(pages)
    assert "Q1" in "\n".join(pages)
    sections["profitability"]["evidence_quote"] = "A fabricated explanation absent from the note."
    rejected = generate_commentary(result, selected_years=[2024, 2025])
    assert json.loads(rejected.text)["_supported_anomalies"] == []
    unsafe_pdf = tmp_path / "unsupported-cause.pdf"
    render_financial_report(unsafe_pdf, chosen, result, rejected.text, rejected.source)
    assert "cause remains unverified" in PdfReader(unsafe_pdf).pages[0].extract_text()


def test_qualitative_retrieval_keeps_full_chunks_and_searches_reversal(monkeypatch) -> None:
    from types import SimpleNamespace
    from app.financial_report_commentary import _retrieve_qualitative_evidence

    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-placeholder")
    monkeypatch.setattr("app.embeddings.OpenAIEmbeddingProvider", lambda: object())
    monkeypatch.setattr("app.vector_store.QdrantVectorStore.from_environment", lambda: object())
    calls = []
    long_note = "Financial statement. " + "context " * 180 + "As a result, hedges affect financial income."

    def fake_retrieve(query, _provider, _store, **kwargs):
        calls.append((query, kwargs))
        return [SimpleNamespace(chunk_id=f"{kwargs['company']}-{len(calls)}",
                                company=kwargs["company"], reporting_year=kwargs["reporting_year"],
                                source_filename="report.pdf", page_numbers=[75],
                                text=("Foreign exchange loss. " if kwargs["company"] == "safran"
                                      and "income statement" in query else long_note))]

    monkeypatch.setattr("app.retrieval.retrieve_chunks", fake_retrieve)
    real = prepare_report_analysis(request(["airbus", "safran"], [2024, 2025]).analysis_request())
    # The real Safran reversal triggers the second, evidence-driven query.
    passages = _retrieve_qualitative_evidence(real)
    safran_calls = [(query, options) for query, options in calls
                    if options["company"] == "safran"]
    assert len(safran_calls) == 3
    assert "foreign exchange" in safran_calls[1][0]
    assert "hedge accounting" in safran_calls[2][0]
    assert any(item["text"] == long_note for item in passages)
    assert all(len(item["text"]) != 1200 for item in passages)


@pytest.mark.parametrize("fabricated_quote", [False, True])
def test_bounded_anomaly_follow_up_keeps_exact_source_rule(monkeypatch, fabricated_quote) -> None:
    import json
    chosen = request(["airbus", "safran"], [2024, 2025])
    result = prepare_report_analysis(chosen.analysis_request())
    note = next(json.loads(line) for line in
                Path("data/processed/safran/2025/chunks.jsonl").open(encoding="utf-8")
                if json.loads(line)["chunk_id"].endswith("-0412"))
    quote = ("The Group does not apply hedge accounting to these derivatives (IFRS 9). "
             "As a result, any changes in the fair value of these instruments are recognized "
             "in full in “Financial income (loss)”.")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-placeholder")
    monkeypatch.setattr("app.financial_report_commentary._retrieve_qualitative_evidence",
                        lambda _analysis: [{"source_id": "Q1", "company": "Safran",
                                            "chunk_id": note["chunk_id"],
                                            "reporting_year": 2025,
                                            "document": note["source_filename"],
                                            "pages": note["page_numbers"],
                                            "text": note["text"]}])
    sections = {key: {"text": "", "source_ids": [], "evidence_quote": ""}
                for key in ("performance", "profitability", "balance_sheet",
                            "cash_flow", "ratios", "conclusion")}
    sections["performance"] = {"text": "Both companies reported revenue.",
                               "source_ids": [result.sources[0].source_id],
                               "evidence_quote": ""}
    follow_up = {
        "text": ("Safran's net income reversal was due in part to currency-hedging "
                 "fair-value changes recognized in financial income."),
        "source_ids": ["Q1"],
        "evidence_quote": "Fabricated quote." if fabricated_quote else quote,
    }
    calls = []

    def fake_generate(**_kwargs):
        calls.append(1)
        return json.dumps(sections if len(calls) == 1 else follow_up)

    monkeypatch.setattr("app.financial_report_commentary._generate_text", fake_generate)
    outcome = generate_commentary(result, selected_years=[2024, 2025])
    assert len(calls) == (3 if fabricated_quote else 2)
    assert outcome.accepted
    accepted = json.loads(outcome.text)
    if fabricated_quote:
        assert accepted["_supported_anomalies"] == []
    else:
        assert accepted["_supported_anomalies"][0]["evidence_quote"] == quote
        assert any(source["source_id"] == "Q1" for source in accepted["_retrieved_sources"])


def test_report_requests_prior_year_for_explicit_growth_evidence() -> None:
    selected = request(years=[2025])
    assert selected.fiscal_years == [2025]
    assert selected.analysis_request().fiscal_years == [2024, 2025]
    assert request(years=[1900]).analysis_request().fiscal_years == [1900]


def test_single_point_chart_is_omitted_and_incompatible_comparison_is_not_charted() -> None:
    assert _financial_chart(analysis(), request(), "operating_cash_flow", "Cash flow") is None
    assert _financial_chart(analysis(["airbus", "safran"]),
                            request(["airbus", "safran"]), "revenue", "Revenue") is None


def test_multi_year_chart_uses_only_reported_values_and_matching_accounting_basis() -> None:
    result = analysis(years=[2024, 2025])
    prior = result.observations[0].model_copy(update={
        "value": Decimal("69230"), "normalized_value": Decimal("69230000000")})
    result = result.model_copy(update={"observations": [prior, result.observations[1]]})
    chart = _financial_chart(result, request(years=[2024, 2025]), "revenue", "Revenue")
    assert chart is not None
    labels = [getattr(item, "text", "") for item in chart.contents]
    assert "69,230" in labels and "73,420" in labels
    incompatible = result.observations[1].model_copy(update={"accounting_basis": AccountingBasis.ADJUSTED})
    changed = result.model_copy(update={"observations": [prior, incompatible]})
    assert _financial_chart(changed, request(years=[2024, 2025]), "revenue", "Revenue") is None


def test_real_cached_growth_displays_underlying_year_and_source(tmp_path: Path) -> None:
    selected = request()
    result = prepare_report_analysis(selected.analysis_request())
    prior = next(item for item in result.observations
                 if item.concept == FinancialConcept.REVENUE and item.fiscal_year == 2024)
    current = next(item for item in result.observations
                   if item.concept == FinancialConcept.REVENUE and item.fiscal_year == 2025)
    if prior.status != DataStatus.AVAILABLE or current.status != DataStatus.AVAILABLE:
        pytest.skip("Reviewed cached comparative revenue not available")
    path = tmp_path / "growth.pdf"
    render_financial_report(path, selected, result, deterministic_commentary(result),
                            "deterministic_fallback")
    text = "\n".join(page.extract_text() for page in PdfReader(path).pages)
    assert f"{prior.value:,.2f}" in text
    assert f"{current.value:,.2f}" in text
    assert "2024" in text and "2025" in text
    assert any(source.source_filename in text for source in result.sources
               if source.source_id in prior.source_ids)


def test_real_airbus_safran_context_reaches_openai_preflight(monkeypatch) -> None:
    import json
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-placeholder")
    monkeypatch.setattr("app.financial_report_commentary._retrieve_qualitative_evidence",
                        lambda _result: [])
    seen = []

    def offline_generate(**kwargs):
        seen.append(json.loads(kwargs["input_text"]))
        return "{}"

    monkeypatch.setattr("app.financial_report_commentary._generate_text", offline_generate)
    chosen = request(["airbus", "safran"], [2024, 2025])
    result = prepare_report_analysis(chosen.analysis_request())
    if not result.comparisons:
        pytest.skip("Cached comparison dataset unavailable")
    outcome = generate_commentary(result, selected_years=chosen.fiscal_years)
    assert outcome.attempted
    assert seen
    assert all(item["year"] in {2024, 2025} for item in seen[0]["comparisons"])
    assert len(seen[0]["comparisons"]) <= 40
    assert all(set(item) == {"title", "observation", "source_ids"}
               for item in seen[0]["research_signals"])
    assert any(item["title"] == "Earnings swing requires explanation"
               for item in seen[0]["research_signals"])


def test_pdf_omits_supporting_year_comparisons_and_repeated_row_prose(tmp_path: Path) -> None:
    chosen = request(["airbus", "safran"], [2024, 2025])
    result = analysis(["airbus", "safran"], [2023, 2024, 2025])
    path = tmp_path / "selected-years.pdf"
    render_financial_report(path, chosen, result, deterministic_commentary(result),
                            "deterministic_fallback")
    pdf_text = "\n".join(page.extract_text() for page in PdfReader(path).pages)
    assert "FY 2024 - FY 2025" in pdf_text
    assert "2023" not in pdf_text
    assert "2024" in pdf_text and "2025" in pdf_text
    assert "Total assets" not in pdf_text  # no technical inventory table


def test_ai_conclusion_replaces_repetitive_deterministic_conclusion(tmp_path: Path) -> None:
    import json
    chosen = request(["airbus", "safran"], [2024, 2025])
    result = prepare_report_analysis(chosen.analysis_request())
    if not any(item.status == DataStatus.AVAILABLE for item in result.calculated_metrics):
        pytest.skip("Cached metric data unavailable")
    note = {"conclusion": {"text": "Validated results show different profitability and liquidity profiles.",
                           "source_ids": [], "evidence_quote": ""}}
    path = tmp_path / "ai-conclusion.pdf"
    render_financial_report(path, chosen, result, json.dumps(note), "ai_interpretation")
    pdf_text = "\n".join(page.extract_text() for page in PdfReader(path).pages)
    conclusion = pdf_text.split("A defensible assessment", 1)[1].split("Source map", 1)[0]
    assert "Validated results show different profitability and liquidity profiles" in conclusion
    assert "RESEARCH CONCLUSION" not in conclusion


def test_report_job_is_restart_safe_and_downloadable(tmp_path: Path, monkeypatch) -> None:
    store = ReportJobStore(tmp_path / "jobs.sqlite3", tmp_path / "artifacts")
    manager = ReportManager(store)
    manager.store.initialize()
    job = manager.submit(request())
    claimed = store.claim_next()
    assert claimed and claimed.report_id == job.report_id
    store.recover_interrupted()
    recovered = store.claim_next()
    assert recovered and recovered.attempt_count == 2
    monkeypatch.setattr("app.financial_report_jobs.prepare_report_analysis", lambda _request: analysis())
    monkeypatch.setattr("app.financial_report_jobs.generate_directed_report",
                        lambda *_args, **_kwargs: DirectedOutcome(None, [], False, "missing_credentials"))
    monkeypatch.setattr("app.financial_report_jobs.generate_commentary",
                        lambda result, **_kwargs: CommentaryOutcome(
                            deterministic_commentary(result), "deterministic_fallback", False, False,
                            "missing_credentials"))
    completed = manager.process_one(recovered)
    assert completed.status == ReportStatus.COMPLETED
    assert completed.commentary_attempted is False
    assert completed.commentary_accepted is False
    assert completed.commentary_fallback_reason == "missing_credentials"
    assert completed.download_url == f"/reports/{job.report_id}/download"
    assert PdfReader(manager.download_path(job.report_id)).pages
    with pytest.raises(ReportNotFoundError):
        manager.download_path(str(__import__("uuid").uuid4()))


def test_report_api_create_status_download_and_retry(tmp_path: Path, monkeypatch) -> None:
    manager = ReportManager(ReportJobStore(tmp_path / "jobs.sqlite3", tmp_path / "artifacts"))
    manager.store.initialize()
    app.dependency_overrides[get_report_manager] = lambda: manager
    try:
        client = TestClient(app)
        created = client.post("/reports", json=request().model_dump(mode="json"))
        assert created.status_code == 202
        report_id = created.json()["report_id"]
        assert client.get(f"/reports/{report_id}").json()["status"] == "queued"
        assert client.get(f"/reports/{report_id}/download").status_code == 404
        assert client.get("/reports/not-a-uuid").status_code == 404
        assert client.post("/reports", json={"report_type": "company_comparison",
                                                    "company_ids": ["airbus"], "fiscal_years": [2025]}).status_code == 422
        manager.store.fail(report_id)
        assert client.post(f"/reports/{report_id}/retry").status_code == 202
        monkeypatch.setattr("app.financial_report_jobs.prepare_report_analysis", lambda _request: analysis())
        monkeypatch.setattr("app.financial_report_jobs.generate_directed_report",
                            lambda *_args, **_kwargs: DirectedOutcome(None, [], False, "missing_credentials"))
        monkeypatch.setattr("app.financial_report_jobs.generate_commentary",
                            lambda result, **_kwargs: CommentaryOutcome(
                                deterministic_commentary(result), "deterministic_fallback", False, False,
                                "missing_credentials"))
        claimed = manager.store.claim_next()
        assert claimed is not None
        manager.process_one(claimed)
        status = client.get(f"/reports/{report_id}").json()
        assert status["commentary_source"] == "deterministic_fallback"
        assert status["commentary_attempted"] is False
        assert status["commentary_fallback_reason"] == "missing_credentials"
        downloaded = client.get(f"/reports/{report_id}/download")
        assert downloaded.status_code == 200
        assert downloaded.headers["content-type"].startswith("application/pdf")
        assert downloaded.content.startswith(b"%PDF")
    finally:
        app.dependency_overrides.clear()


def test_existing_report_job_database_is_migrated_without_losing_rows(tmp_path: Path) -> None:
    import sqlite3
    path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE report_jobs (report_id TEXT PRIMARY KEY, request_json TEXT, "
                           "status TEXT, attempt_count INTEGER, max_attempts INTEGER, "
                           "commentary_source TEXT, error_code TEXT, error_message TEXT, "
                           "created_at TEXT, updated_at TEXT)")
        connection.execute("INSERT INTO report_jobs VALUES (?,?,?,?,?,?,?,?,?,?)", (
            "11111111-1111-4111-8111-111111111111", request().model_dump_json(),
            "completed", 1, 3, "deterministic_fallback", None, None,
            "2025-01-01T00:00:00+00:00", "2025-01-01T00:00:00+00:00"))
    store = ReportJobStore(path, tmp_path / "artifacts")
    store.initialize()
    old = store.get("11111111-1111-4111-8111-111111111111")
    assert old.commentary_source == "deterministic_fallback"
    assert old.commentary_attempted is None
    assert old.commentary_accepted is None
    assert old.commentary_fallback_reason is None


def test_cached_analysis_reads_real_knowledge_without_extracting(monkeypatch) -> None:
    """Corpus-backed check: generation never enters retrieval, mapping or OpenAI."""
    def forbidden(*_args, **_kwargs):
        raise AssertionError("Report generation attempted paid extraction")

    monkeypatch.setattr("app.embeddings.OpenAIEmbeddingProvider", forbidden)
    monkeypatch.setattr("app.vector_store.QdrantVectorStore.from_environment", forbidden)
    monkeypatch.setattr("app.statement_extraction.extract_statement_knowledge", forbidden)
    result = prepare_report_analysis(request().analysis_request())
    assert any(item.status == DataStatus.AVAILABLE for item in result.observations)
    assert any(source.page_numbers for source in result.sources)


def test_real_cached_data_through_http_to_pdf_without_openai(tmp_path: Path, monkeypatch) -> None:
    """End-to-end HTTP/job/PDF smoke using indexed Airbus knowledge, no paid calls."""
    manager = ReportManager(ReportJobStore(tmp_path / "jobs.sqlite3", tmp_path / "artifacts"))
    manager.store.initialize()
    monkeypatch.setattr("app.financial_report_jobs.generate_commentary",
                        lambda result, **_kwargs: CommentaryOutcome(
                            deterministic_commentary(result), "deterministic_fallback", False, False,
                            "missing_credentials"))
    monkeypatch.setattr("app.financial_report_jobs.generate_directed_report",
                        lambda *_args, **_kwargs: DirectedOutcome(None, [], False, "missing_credentials"))
    app.dependency_overrides[get_report_manager] = lambda: manager
    try:
        client = TestClient(app)
        payload = request().model_dump(mode="json")
        created = client.post("/reports", json=payload)
        assert created.status_code == 202
        report_id = created.json()["report_id"]
        claimed = manager.store.claim_next()
        assert claimed and claimed.report_id == report_id
        completed = manager.process_one(claimed)
        assert completed.status == ReportStatus.COMPLETED
        downloaded = client.get(f"/reports/{report_id}/download")
        assert downloaded.status_code == 200
        path = tmp_path / "download.pdf"
        path.write_bytes(downloaded.content)
        text = "\n".join(page.extract_text() for page in PdfReader(path).pages)
        source = prepare_report_analysis(request().analysis_request())
        revenue = next(item for item in source.observations if item.concept == FinancialConcept.REVENUE
                       and item.fiscal_year == 2025)
        assert f"EUR {revenue.value / Decimal(1000):,.2f}bn" in text
        assert any(item.source_filename in text for item in source.sources)
    finally:
        app.dependency_overrides.clear()
