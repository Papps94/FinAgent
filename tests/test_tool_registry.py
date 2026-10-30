"""Tests for explicit, validated tool dispatch."""

import json

import pytest

from app.analysis_tools import run_financial_analysis
from app.retrieval import RetrievalResult
from app.tool_registry import (
    ANALYZE_FINANCIALS_TOOL,
    SEARCH_REPORTS_TOOL,
    GET_VALIDATED_MEASURES_TOOL,
    EXPLORE_FINANCIAL_STATEMENTS_TOOL,
    CALCULATE_FINANCIAL_RATIO_TOOL,
    COMPARE_FINANCIAL_PERIODS_TOOL,
    RECONCILE_STATEMENT_ROWS_TOOL,
    GENERATE_FINANCIAL_REPORT_TOOL,
    TOOL_DEFINITIONS,
    SPECIALIZED_TOOL_DEFINITIONS,
    TOOL_HANDLERS,
    tool_definitions_for_mode,
    ToolArgumentsError,
    UnknownToolError,
    execute_tool_call,
)


def retrieval_result() -> RetrievalResult:
    return RetrievalResult(
        score=0.93,
        chunk_id="airbus-revenue",
        company="Airbus",
        reporting_year=2025,
        document_type="FY financial report",
        page_start=24,
        page_end=25,
        page_numbers=[24, 25],
        section_path=["Financial statements", "Revenue"],
        content_type="mixed",
        source_filename="airbus-report.pdf",
        source_spans=[{"page_number": 24, "line_start": 1, "line_end": 3}],
        text="Revenue increased.",
    )


def test_registry_exposes_only_explicit_tools() -> None:
    assert TOOL_DEFINITIONS == [
        SEARCH_REPORTS_TOOL,
        ANALYZE_FINANCIALS_TOOL,
        GET_VALIDATED_MEASURES_TOOL,
        EXPLORE_FINANCIAL_STATEMENTS_TOOL,
        CALCULATE_FINANCIAL_RATIO_TOOL,
        COMPARE_FINANCIAL_PERIODS_TOOL,
        RECONCILE_STATEMENT_ROWS_TOOL,
        GENERATE_FINANCIAL_REPORT_TOOL,
    ]
    assert TOOL_HANDLERS["analyze_financials"] is run_financial_analysis
    assert set(TOOL_HANDLERS) == {
        "search_reports",
        "analyze_financials",
        "get_validated_measures",
        "explore_financial_statements",
        "calculate_financial_ratio",
        "compare_financial_periods",
        "reconcile_statement_rows",
        "compare_financials",
        "generate_financial_report",
    }
    assert [item["name"] for item in SPECIALIZED_TOOL_DEFINITIONS] == [
        item["name"] for item in TOOL_DEFINITIONS if item["name"] != "analyze_financials"
    ]
    assert tool_definitions_for_mode("baseline") == TOOL_DEFINITIONS
    assert tool_definitions_for_mode("specialized") == SPECIALIZED_TOOL_DEFINITIONS
    assert "calculate_roe" not in TOOL_HANDLERS
    assert all(item["name"] != "calculate_roe" for item in TOOL_DEFINITIONS)
    assert all(item["name"] != "calculate_roe" for item in SPECIALIZED_TOOL_DEFINITIONS)
    with pytest.raises(ValueError):
        tool_definitions_for_mode("unknown")
    for definition in TOOL_DEFINITIONS:
        assert definition["strict"] is True
        assert definition["parameters"]["additionalProperties"] is False
    analysis_metrics = ANALYZE_FINANCIALS_TOOL["parameters"]["properties"][
        "metrics"
    ]["items"]["enum"]
    assert "operating_profit" in analysis_metrics
    assert "equity_attributable_to_owners" in analysis_metrics
    assert "operating_margin" in analysis_metrics
    assert "roe" not in analysis_metrics


@pytest.mark.parametrize("arguments", [
    '{"net_income":20,"equity":100}',
    '{"net_income":20,"equity":0}',
    "not-json",
])
def test_calculate_roe_is_not_dispatchable(arguments: str) -> None:
    with pytest.raises(UnknownToolError):
        execute_tool_call("calculate_roe", arguments)


def test_period_tool_validates_years_and_labels_exact_provenance(monkeypatch) -> None:
    from tests.test_agent_financial_tools import fact, knowledge
    from app.financial_facts import FinancialConcept
    from app.agent_financial_tools import compare_financial_periods

    view = knowledge(fact(FinancialConcept.REVENUE, "100", year=2024),
                     fact(FinancialConcept.REVENUE, "125", year=2025))
    monkeypatch.setitem(TOOL_HANDLERS, "compare_financial_periods",
                        lambda **kwargs: compare_financial_periods(**kwargs, snapshot=view))
    arguments = {"company_id": "example-sa", "prior_year": 2024,
                 "current_year": 2025, "concepts": ["revenue"]}
    result = execute_tool_call("compare_financial_periods", json.dumps(arguments),
                               source_id_start=7)
    payload = json.loads(result.output)
    change = payload["changes"][0]
    assert change["absolute_change_normalized"] == "25000000"
    assert change["source_ids"] == ["S7", "S8"]
    assert [source.source_id for source in result.sources] == ["S7", "S8"]
    assert payload["sources"][0]["evidence_text"] == "revenue 100"
    arguments["prior_year"] = 2025
    with pytest.raises(ToolArgumentsError):
        execute_tool_call("compare_financial_periods", json.dumps(arguments))


def test_search_reports_returns_labeled_tool_output_and_api_sources(monkeypatch) -> None:
    calls = []

    def fake_search(**kwargs):
        calls.append(kwargs)
        return [retrieval_result()]

    monkeypatch.setitem(TOOL_HANDLERS, "search_reports", fake_search)
    provider = object()
    store = object()
    result = execute_tool_call(
        "search_reports",
        json.dumps(
            {
                "query": "Airbus revenue",
                "company": "Airbus",
                "reporting_year": 2025,
                "top_k": 5,
            }
        ),
        provider=provider,
        store=store,
        source_id_start=6,
    )

    assert calls == [
        {
            "query": "Airbus revenue",
            "company": "Airbus",
            "reporting_year": 2025,
            "top_k": 5,
            "provider": provider,
            "store": store,
        }
    ]
    output = json.loads(result.output)
    assert output["sources"][0] == {
        "source_id": "S6",
        "chunk_id": "airbus-revenue",
        "text": "Revenue increased.",
        "company": "Airbus",
        "reporting_year": 2025,
        "source_filename": "airbus-report.pdf",
        "page_numbers": [24, 25],
        "section_path": ["Financial statements", "Revenue"],
        "content_type": "mixed",
        "similarity_score": 0.93,
    }
    assert result.sources[0].source_id == "S6"
    assert result.sources[0].chunk_id == "airbus-revenue"
    assert result.sources[0].document_type == "FY financial report"


def test_analyze_financials_reuses_analysis_service_and_returns_sources() -> None:
    result = execute_tool_call(
        "analyze_financials",
        json.dumps(
            {
                "company_ids": ["airbus"],
                "fiscal_years": [2025],
                "metrics": ["revenue", "net_margin"],
                "accounting_basis": "ifrs",
                "consolidation_scope": "consolidated",
            }
        ),
        source_id_start=4,
    )

    output = json.loads(result.output)
    assert output["ok"] is True
    assert output["selection"]["company_ids"] == ["airbus"]
    assert {item["concept"] for item in output["financial_facts"]} == {
        "revenue",
        "net_income",
    }
    assert output["calculated_metrics"][0]["metric_name"] == "net_margin"
    assert output["calculated_metrics"][0]["formula"]
    assert output["fact_resolution"] == {
        "extraction_triggered": False,
        "attempts": [],
    }
    assert output["sources"][0]["source_id"] == "S4"
    assert result.sources[0].source_id == "S4"
    assert result.sources[0].content_type == "verified_financial_fact"
    assert result.sources[0].page_numbers


def test_analyze_financials_reports_missing_metrics_without_inventing_values() -> None:
    result = execute_tool_call(
        "analyze_financials",
        json.dumps(
            {
                "company_ids": ["safran"],
                "fiscal_years": [2024],
                "metrics": ["revenue_growth"],
                "accounting_basis": "ifrs",
                "consolidation_scope": "consolidated",
            }
        ),
    )

    output = json.loads(result.output)
    metric = output["calculated_metrics"][0]
    assert metric["status"] == "missing"
    assert metric["value"] is None
    assert output["fact_resolution"]["extraction_triggered"] is False
    assert output["fact_resolution"]["attempts"] == []
    assert output["unavailable_or_non_comparable"]
    assert output["warnings"]


@pytest.mark.parametrize(
    "arguments",
    [
        '{}',
        '{"query":"","company":null,"reporting_year":null,"top_k":5}',
        '{"query":"revenue","company":7,"reporting_year":null,"top_k":5}',
        '{"query":"revenue","company":null,"reporting_year":"2025","top_k":5}',
        '{"query":"revenue","company":null,"reporting_year":null,"top_k":0}',
        '{"query":"revenue","company":null,"reporting_year":null,"top_k":11}',
    ],
)
def test_invalid_search_arguments_are_rejected(arguments: str) -> None:
    with pytest.raises(ToolArgumentsError):
        execute_tool_call("search_reports", arguments)


@pytest.mark.parametrize(
    "arguments",
    [
        "{}",
        '{"company_ids":[],"fiscal_years":[2025],"metrics":["revenue"],"accounting_basis":"ifrs","consolidation_scope":"consolidated"}',
        '{"company_ids":["airbus"],"fiscal_years":[2025],"metrics":["made_up"],"accounting_basis":"ifrs","consolidation_scope":"consolidated"}',
        '{"company_ids":["airbus"],"fiscal_years":[true],"metrics":["revenue"],"accounting_basis":"ifrs","consolidation_scope":"consolidated"}',
        '{"company_ids":["airbus"],"fiscal_years":[2025],"metrics":["revenue"],"accounting_basis":"adjusted","consolidation_scope":"consolidated"}',
        '{"company_ids":["airbus"],"fiscal_years":[2025],"metrics":["revenue"],"accounting_basis":"ifrs","consolidation_scope":"parent_company"}',
        '{"company_ids":["airbus"],"fiscal_years":[2025],"metrics":["revenue"],"accounting_basis":"ifrs","consolidation_scope":"consolidated","extra":1}',
        "[]",
        "not-json",
    ],
)
def test_invalid_analysis_arguments_are_rejected(arguments: str) -> None:
    with pytest.raises(ToolArgumentsError):
        execute_tool_call("analyze_financials", arguments)


def test_unknown_analysis_company_is_rejected_safely() -> None:
    with pytest.raises(ToolArgumentsError, match="selection is invalid"):
        execute_tool_call(
            "analyze_financials",
            json.dumps(
                {
                    "company_ids": ["unknown"],
                    "fiscal_years": [2025],
                    "metrics": ["revenue"],
                    "accounting_basis": "ifrs",
                    "consolidation_scope": "consolidated",
                }
            ),
        )


def test_unknown_tool_is_never_executed() -> None:
    with pytest.raises(UnknownToolError):
        execute_tool_call("arbitrary_function", "{}")


@pytest.mark.parametrize("name,arguments", [
    ("get_validated_measures", {"company_id": "airbus", "fiscal_years": [True], "concepts": ["revenue"]}),
    ("get_validated_measures", {"company_id": "airbus", "fiscal_years": [2025], "concepts": ["invented"]}),
    ("calculate_financial_ratio", {"company_id": "airbus", "fiscal_year": 2025, "metric_name": "invented"}),
    ("explore_financial_statements", {"company_id": "airbus", "reporting_year": 2025, "statement_type": "invented"}),
    ("calculate_financial_ratio", {"company_id": "airbus", "fiscal_year": 2025,
                                    "metric_name": "net_margin", "extra": True}),
])
def test_new_financial_tools_reject_invalid_arguments(name, arguments) -> None:
    with pytest.raises(ToolArgumentsError):
        execute_tool_call(name, json.dumps(arguments))


def test_read_only_measure_tool_labels_exact_evidence(monkeypatch) -> None:
    def fake_measures(**kwargs):
        assert kwargs["company_id"] == "airbus"
        return {"measures": [{"fiscal_year": 2025, "status": "available", "fact": {
            "company": "Airbus", "fiscal_year": 2025,
            "provenance": [{"chunk_id": "chunk-1", "source_filename": "airbus.pdf",
                            "page_numbers": [4], "section_path": ["Income statement"],
                            "evidence_text": "Revenue 100"}],
        }}]}

    monkeypatch.setitem(TOOL_HANDLERS, "get_validated_measures", fake_measures)
    result = execute_tool_call("get_validated_measures", json.dumps({
        "company_id": "airbus", "fiscal_years": [2025], "concepts": ["revenue"],
    }), source_id_start=7)
    output = json.loads(result.output)
    assert output["measures"][0]["fact"]["source_ids"] == ["S7"]
    assert output["sources"][0]["evidence_text"] == "Revenue 100"
    assert result.sources[0].chunk_id == "chunk-1"
