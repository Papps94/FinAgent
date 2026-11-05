"""Tests for the bounded multi-tool loop without real API calls."""

import json
import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from openai import OpenAIError

from app.analysis_tools import FinancialAnalysisToolResult
from app.llm import (
    MAX_TOOL_EXECUTIONS,
    LLMConfigurationError,
    LLMServiceError,
    TOOL_INSTRUCTIONS,
    TOOL_LIMIT_INSTRUCTIONS,
    answer_with_tools,
    _generate_text,
)
from app.retrieval import RetrievalResult
from app.models import AnswerSource
from app.tool_registry import TOOL_DEFINITIONS, TOOL_HANDLERS


def test_tool_instructions_preserve_accounting_comparability() -> None:
    lowered = TOOL_INSTRUCTIONS.lower()

    assert "separate" in lowered and "company" in lowered
    assert "ifrs consolidated" in lowered
    assert "adjusted" in lowered
    assert "recurring operating income" in lowered
    assert "non-comparable" in lowered
    assert "markdown" in lowered
    assert "analyze_financials" in lowered
    assert "structured financial analysis" in lowered
    assert "targeted lookup" in lowered
    assert "general finance" in lowered


def result(
    chunk_id: str = "airbus-revenue",
    text: str = "Airbus revenue was EUR 73,420 million.",
) -> RetrievalResult:
    return RetrievalResult(
        score=0.91,
        chunk_id=chunk_id,
        company="Airbus",
        reporting_year=2025,
        document_type="FY financial report",
        page_start=24,
        page_end=24,
        page_numbers=[24],
        section_path=["Financial statements"],
        content_type="narrative",
        source_filename="airbus-report.pdf",
        source_spans=[{"page_number": 24, "line_start": 1, "line_end": 2}],
        text=text,
    )


def tool_call(name: str, arguments: dict, call_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        type="function_call",
        name=name,
        arguments=json.dumps(arguments),
        call_id=call_id,
    )


def response_with_call(call: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(output_text="", output=[call])


def final_response(text: str) -> SimpleNamespace:
    return SimpleNamespace(output_text=text, output=[])


def function_outputs(input_items: list) -> list[dict]:
    return [
        item
        for item in input_items
        if isinstance(item, dict) and item.get("type") == "function_call_output"
    ]


def test_no_tool_returns_direct_answer_without_retrieval(monkeypatch, caplog) -> None:
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    client = Mock()
    client.responses.create.return_value = final_response(
        "ROE measures profitability relative to equity."
    )
    provider = Mock()
    store = Mock()

    with caplog.at_level(logging.INFO):
        generated = answer_with_tools(
            "Explain what ROE means.", client=client, provider=provider, store=store
        )

    assert generated.answer.startswith("ROE measures")
    assert generated.sources == []
    provider.embed_texts.assert_not_called()
    store.search.assert_not_called()
    call = client.responses.create.call_args.kwargs
    assert call["instructions"] == TOOL_INSTRUCTIONS
    assert call["input"] == [{"role": "user", "content": "Explain what ROE means."}]
    assert call["tools"] == TOOL_DEFINITIONS
    assert call["tool_choice"] == "auto"
    assert call["parallel_tool_calls"] is False
    assert "Tool executed:" not in caplog.text


def test_report_research_uses_the_same_tool_loop_without_recursive_report_tool(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    client = Mock()
    client.responses.create.side_effect = [
        response_with_call(tool_call("search_reports", {
            "query": "Airbus consolidated revenue", "company": "airbus",
            "reporting_year": 2025, "top_k": 5,
        }, "research-1")),
        final_response("The retrieved statement provides revenue evidence [S9]."),
    ]
    monkeypatch.setitem(TOOL_HANDLERS, "search_reports", lambda **_kwargs: [result()])
    researched = answer_with_tools(
        "Research Airbus FY2025", client=client, provider=Mock(), store=Mock(),
        purpose="report_research", source_id_start=9,
    )
    assert researched.sources[0].source_id == "S9"
    assert researched.tool_results[0]["tool_name"] == "search_reports"
    assert researched.tool_results[0]["payload"]["sources"][0]["text"] == result().text
    assert researched.answer.endswith("[S9].")
    assert len(researched.tool_trace) == 1
    assert all(tool["name"] != "generate_financial_report"
               for call in client.responses.create.call_args_list
               for tool in call.kwargs["tools"])


def test_report_research_rejects_out_of_scope_tool_arguments(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    client = Mock()
    client.responses.create.side_effect = [
        response_with_call(tool_call("search_reports", {
            "query": "Safran FY2025 earnings", "company": "safran",
            "reporting_year": 2025, "top_k": 5,
        }, "out-of-scope")),
        final_response("The selected issuer's evidence was not searched."),
    ]
    provider, store = Mock(), Mock()
    researched = answer_with_tools(
        "Research Airbus", client=client, provider=provider, store=store,
        purpose="report_research", allowed_company_ids={"airbus"},
        allowed_fiscal_years={2025},
    )
    assert researched.sources == []
    assert researched.tool_results == []
    assert researched.tool_trace[0].status == "rejected"
    provider.embed_texts.assert_not_called()
    store.search.assert_not_called()


def test_deep_research_can_investigate_after_initial_memo_without_second_agent(monkeypatch) -> None:
    client = Mock()
    client.responses.create.side_effect = [
        final_response("The movement's cause is not yet established."),
        response_with_call(tool_call("search_reports", {
            "query": "Airbus FY2025 cash flow note", "company": "airbus",
            "reporting_year": 2025, "top_k": 2,
        }, "follow-up")),
        final_response("The note gives a documented explanation [S1]."),
    ]
    monkeypatch.setitem(TOOL_HANDLERS, "search_reports", lambda **_kwargs: [result()])
    researched = answer_with_tools(
        "Investigate the movement", client=client, provider=Mock(), store=Mock(),
        research_depth="deep", purpose="report_research",
        allowed_company_ids={"airbus"}, allowed_fiscal_years={2025},
    )
    assert researched.answer.endswith("[S1].")
    assert [step.tool_name for step in researched.tool_trace] == ["search_reports"]
    assert len(client.responses.create.call_args_list) == 3
    assert any("Research check" in item.get("content", "")
               for item in client.responses.create.call_args_list[1].kwargs["input"]
               if isinstance(item, dict))
    assert researched.tool_results[0]["payload"]["sources"][0]["chunk_id"] == "airbus-revenue"


def test_specialized_mode_exposes_period_tool_and_no_analysis_prompt(monkeypatch) -> None:
    monkeypatch.setenv("FINAGENT_AGENT_TOOL_MODE", "specialized")
    client = Mock()
    client.responses.create.return_value = final_response("A general finance answer.")
    answer_with_tools("What is a margin?", client=client)
    request = client.responses.create.call_args.kwargs
    assert len(request["tools"]) == 7
    assert {item["name"] for item in request["tools"]} == {
        "search_reports", "get_validated_measures",
        "explore_financial_statements", "calculate_financial_ratio",
        "compare_financial_periods",
        "reconcile_statement_rows",
        "generate_financial_report",
    }
    assert "analyze_financials" not in request["instructions"]
    assert "compare_financials" not in request["instructions"]


def test_disabled_analysis_tool_cannot_execute_in_specialized_mode(monkeypatch) -> None:
    monkeypatch.setenv("FINAGENT_AGENT_TOOL_MODE", "specialized")
    client = Mock()
    client.responses.create.return_value = response_with_call(tool_call(
        "analyze_financials", {"company_ids": ["airbus"]}, "disabled"
    ))
    with pytest.raises(LLMServiceError):
        answer_with_tools("Analyze Airbus.", client=client)
    assert client.responses.create.call_count == 1


def test_invalid_mode_fails_closed_before_model_request(monkeypatch) -> None:
    monkeypatch.setenv("FINAGENT_AGENT_TOOL_MODE", "typo")
    client = Mock()
    with pytest.raises(LLMConfigurationError):
        answer_with_tools("Question", client=client)
    client.responses.create.assert_not_called()


def test_structured_report_format_is_forwarded_only_when_requested() -> None:
    client = Mock()
    client.responses.create.return_value = final_response('{"ok":true}')
    format_schema = {"type": "json_schema", "name": "test", "strict": True,
                     "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}},
                                "required": ["ok"], "additionalProperties": False}}
    assert _generate_text(instructions="JSON", input_text="test", client=client,
                          model="test-model", text_format=format_schema) == '{"ok":true}'
    assert client.responses.create.call_args.kwargs["text"] == {"format": format_schema}


def test_prior_turns_are_context_only_and_current_question_still_controls_tools(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    client = Mock()
    client.responses.create.return_value = final_response("I need current report evidence.")
    history = [{"role": "user", "content": "Airbus revenue in 2025?"},
               {"role": "assistant", "content": "Prior answer [S1]."}]
    answer_with_tools("What about 2024?", history=history, client=client)
    request = client.responses.create.call_args.kwargs
    assert request["input"] == [*history, {"role": "user", "content": "What about 2024?"}]
    assert "Prior answers" in request["instructions"]


def test_previous_turn_citation_cannot_be_reused_as_current_evidence(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    client = Mock()
    client.responses.create.return_value = final_response(
        "The previous figure still applies [S1]."
    )
    generated = answer_with_tools(
        "What about 2024?",
        history=[{"role": "user", "content": "Airbus 2025 revenue?"},
                 {"role": "assistant", "content": "Revenue [S1]."}],
        client=client,
    )
    assert generated.sources == []
    assert "cannot provide a source-verified answer" in generated.answer
    assert client.responses.create.call_count == 1


def test_validated_ratio_executes_without_retrieval(monkeypatch, caplog) -> None:
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    client = Mock()
    ratio_call = tool_call(
        "calculate_financial_ratio",
        {"company_id": "airbus", "fiscal_year": 2025, "metric_name": "roe"},
        "call_ratio",
    )
    client.responses.create.side_effect = [
        response_with_call(ratio_call),
        final_response("The validated ROE is 20.0% [S1]."),
    ]
    monkeypatch.setitem(TOOL_HANDLERS, "calculate_financial_ratio", lambda **_kwargs: {
        "company_id": "airbus", "fiscal_year": 2025, "status": "available",
        "metric_name": "roe", "value": "20.0", "unit": "%",
        "provenance": [{"chunk_id": "roe-inputs", "source_filename": "airbus-report.pdf",
                        "page_numbers": [24], "section_path": ["Financial statements"],
                        "evidence_text": "Net income 20; equity 100"}],
    })
    provider = Mock()
    store = Mock()

    with caplog.at_level(logging.INFO):
        generated = answer_with_tools(
            "Calculate Airbus's validated ROE for 2025.",
            client=client,
            provider=provider,
            store=store,
        )

    assert generated.answer == "The validated ROE is 20.0% [S1]."
    assert [source.source_id for source in generated.sources] == ["S1"]
    provider.embed_texts.assert_not_called()
    store.search.assert_not_called()
    calls = client.responses.create.call_args_list
    assert [call.kwargs["tool_choice"] for call in calls] == ["auto", "auto"]
    output = function_outputs(calls[-1].kwargs["input"])[-1]
    assert output["type"] == "function_call_output"
    assert output["call_id"] == "call_ratio"
    ratio_output = json.loads(output["output"])
    assert ratio_output["value"] == "20.0"
    assert ratio_output["metric_name"] == "roe"
    assert ratio_output["source_ids"] == ["S1"]
    assert "Tool executed: calculate_financial_ratio" in caplog.text
    assert len(generated.tool_trace) == 1
    trace = generated.tool_trace[0]
    assert trace.tool_name == "calculate_financial_ratio"
    assert trace.status == "success" and trace.executed is True
    assert trace.duration_ms >= 0
    assert trace.argument_summary == {"metric_name": "roe"}
    assert trace.result_metadata == {"source_count": 1, "result_status": "available"}


def test_search_then_validated_ratio_preserves_sources(monkeypatch, caplog) -> None:
    client = Mock()
    search_call = tool_call(
        "search_reports",
        {
            "query": "Airbus 2025 net income and equity",
            "company": "Airbus",
            "reporting_year": 2025,
            "top_k": 5,
        },
        "call_search",
    )
    ratio_call = tool_call(
        "calculate_financial_ratio",
        {"company_id": "airbus", "fiscal_year": 2025, "metric_name": "roe"},
        "call_ratio",
    )
    client.responses.create.side_effect = [
        response_with_call(search_call),
        response_with_call(ratio_call),
        final_response("Airbus's validated ROE was 20.0% [S2]."),
    ]
    search_calls = []

    def fake_search(**kwargs):
        search_calls.append(kwargs)
        return [result("airbus-roe-inputs", "Net income was 20; equity was 100.")]

    monkeypatch.setitem(TOOL_HANDLERS, "search_reports", fake_search)
    monkeypatch.setitem(TOOL_HANDLERS, "calculate_financial_ratio", lambda **_kwargs: {
        "company_id": "airbus", "fiscal_year": 2025, "status": "available",
        "metric_name": "roe", "value": "20.0", "unit": "%",
        "provenance": [{"chunk_id": "airbus-roe-inputs", "source_filename": "airbus-report.pdf",
                        "page_numbers": [24], "section_path": ["Financial statements"],
                        "evidence_text": "Net income was 20; equity was 100."}],
    })
    with caplog.at_level(logging.INFO):
        generated = answer_with_tools(
            "Calculate Airbus ROE for 2025 using validated report data.",
            client=client,
            provider=object(),
            store=object(),
        )

    assert generated.answer.endswith("[S2].")
    assert [source.source_id for source in generated.sources] == ["S1", "S2"]
    assert generated.sources[0].chunk_id == "airbus-roe-inputs"
    assert len(search_calls) == 1
    calls = client.responses.create.call_args_list
    assert [call.kwargs["tool_choice"] for call in calls] == ["auto", "auto", "auto"]
    outputs = function_outputs(calls[-1].kwargs["input"])
    assert [output["call_id"] for output in outputs] == ["call_search", "call_ratio"]
    assert json.loads(outputs[0]["output"])["sources"][0]["source_id"] == "S1"
    assert json.loads(outputs[1]["output"])["status"] == "available"
    info = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert info == [
        "Tool executed: search_reports",
        "Tool executed: calculate_financial_ratio",
    ]
    logged = " ".join(info)
    assert "Airbus" not in logged
    assert "20.0" not in logged


def test_multiple_searches_use_unique_sequential_source_ids(monkeypatch) -> None:
    client = Mock()
    first_search = tool_call(
        "search_reports",
        {
            "query": "Airbus net income",
            "company": "Airbus",
            "reporting_year": 2025,
            "top_k": 1,
        },
        "search_1",
    )
    second_search = tool_call(
        "search_reports",
        {
            "query": "Airbus equity",
            "company": "Airbus",
            "reporting_year": 2025,
            "top_k": 1,
        },
        "search_2",
    )
    client.responses.create.side_effect = [
        response_with_call(first_search),
        response_with_call(second_search),
        final_response("The evidence is in [S1] and [S2]."),
    ]
    results = iter(
        [
            [result("net-income", "Net income evidence.")],
            [result("equity", "Equity evidence.")],
        ]
    )

    def fake_search(**kwargs):
        return next(results)

    monkeypatch.setitem(TOOL_HANDLERS, "search_reports", fake_search)
    generated = answer_with_tools("Find both values.", client=client)

    assert [source.source_id for source in generated.sources] == ["S1", "S2"]
    assert [source.chunk_id for source in generated.sources] == ["net-income", "equity"]
    outputs = function_outputs(client.responses.create.call_args.kwargs["input"])
    assert json.loads(outputs[0]["output"])["sources"][0]["source_id"] == "S1"
    assert json.loads(outputs[1]["output"])["sources"][0]["source_id"] == "S2"


def test_analyze_financials_tool_flows_to_final_answer_with_sources(
    monkeypatch, caplog
) -> None:
    client = Mock()
    analysis_call = tool_call(
        "analyze_financials",
        {
            "company_ids": ["airbus", "safran"],
            "fiscal_years": [2025],
            "metrics": ["revenue", "net_margin"],
            "accounting_basis": "ifrs",
            "consolidation_scope": "consolidated",
        },
        "call_analysis",
    )
    client.responses.create.side_effect = [
        response_with_call(analysis_call),
        final_response("Airbus and Safran can be compared using [S1] and [S2]."),
    ]
    sources = [
        AnswerSource(
            source_id=f"S{index}",
            chunk_id=f"chunk-{index}",
            company=company,
            reporting_year=2025,
            document_type="Financial report",
            source_filename=f"{company.lower()}.pdf",
            page_numbers=[1],
            section_path=["Financial statements"],
            content_type="verified_financial_fact",
            similarity_score=1.0,
        )
        for index, company in enumerate(("Airbus", "Safran"), 1)
    ]
    calls = []

    def fake_analysis(request, *, source_id_start, provider, store):
        calls.append((request, source_id_start, provider, store))
        return FinancialAnalysisToolResult(
            payload={
                "ok": True,
                "status": "complete",
                "financial_facts": [],
                "calculated_metrics": [],
                "comparisons": [],
                "unavailable_or_non_comparable": [],
                "warnings": [],
                "sources": [source.model_dump() for source in sources],
            },
            sources=sources,
        )

    monkeypatch.setitem(TOOL_HANDLERS, "analyze_financials", fake_analysis)
    with caplog.at_level(logging.INFO):
        generated = answer_with_tools(
            "Compare Airbus and Safran revenue and net margin in 2025.",
            client=client,
        )

    assert generated.answer.endswith("[S1] and [S2].")
    assert [source.source_id for source in generated.sources] == ["S1", "S2"]
    assert calls[0][0].company_ids == ["airbus", "safran"]
    assert calls[0][1] == 1
    assert calls[0][2] is None
    assert calls[0][3] is None
    output = json.loads(function_outputs(client.responses.create.call_args.kwargs["input"])[0]["output"])
    assert output["status"] == "complete"
    info = [record.getMessage() for record in caplog.records if record.levelno == logging.INFO]
    assert info == ["Tool executed: analyze_financials"]
    assert "Airbus" not in " ".join(info)


def test_tool_limit_forces_one_final_response_with_tools_disabled(caplog) -> None:
    client = Mock()
    calls = [
        tool_call(
            "get_validated_measures",
            {"company_id": "airbus", "fiscal_years": [2020 + index],
             "concepts": ["revenue"]},
            f"call_{index}",
        )
        for index in range(MAX_TOOL_EXECUTIONS)
    ]
    client.responses.create.side_effect = [
        *(response_with_call(call) for call in calls),
        final_response("The tool limit was reached; here is the supported result."),
    ]

    from app.tool_registry import ToolExecutionResult
    from unittest.mock import patch
    with patch("app.llm.execute_tool_call", return_value=ToolExecutionResult(
        output='{"ok":true,"measures":[]}', sources=[]
    )), caplog.at_level(logging.INFO):
        generated = answer_with_tools("Check Airbus revenue across several years.", client=client)

    assert generated.answer.startswith("The tool limit")
    assert generated.sources == []
    requests = client.responses.create.call_args_list
    assert len(requests) == MAX_TOOL_EXECUTIONS + 1
    assert [request.kwargs["tool_choice"] for request in requests[:-1]] == [
        "auto"
    ] * MAX_TOOL_EXECUTIONS
    assert requests[-1].kwargs["tool_choice"] == "none"
    assert requests[-1].kwargs["instructions"] == TOOL_LIMIT_INSTRUCTIONS
    info = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert info == ["Tool executed: get_validated_measures"] * MAX_TOOL_EXECUTIONS


def test_multiple_tool_calls_in_one_response_are_rejected() -> None:
    client = Mock()
    call = SimpleNamespace(type="function_call")
    client.responses.create.return_value = SimpleNamespace(
        output_text="", output=[call, call]
    )
    with pytest.raises(LLMServiceError):
        answer_with_tools("Question", client=client)
    assert client.responses.create.call_count == 1


def test_unknown_tool_is_rejected_without_another_request(caplog) -> None:
    client = Mock()
    client.responses.create.return_value = response_with_call(
        tool_call("bad", {}, "unknown")
    )
    with caplog.at_level(logging.ERROR), pytest.raises(LLMServiceError):
        answer_with_tools("Question", client=client)
    assert client.responses.create.call_count == 1
    assert "bad" not in caplog.text


def test_provider_error_logs_only_exception_type(caplog) -> None:
    client = Mock()
    client.responses.create.side_effect = OpenAIError("secret question context")
    with caplog.at_level(logging.ERROR), pytest.raises(LLMServiceError):
        answer_with_tools("question", client=client)
    assert "OpenAIError" in caplog.text
    assert "secret" not in caplog.text
    assert "question" not in caplog.text


@pytest.mark.parametrize("mode", ["baseline", "specialized"])
def test_removed_roe_tool_cannot_execute_in_either_mode(mode, caplog) -> None:
    client = Mock()
    client.responses.create.return_value = response_with_call(tool_call(
        "calculate_roe", {"net_income": 20, "equity": 100}, "removed"
    ))
    with caplog.at_level(logging.ERROR), pytest.raises(LLMServiceError):
        answer_with_tools("Calculate ROE.", tool_mode=mode, client=client)
    assert client.responses.create.call_count == 1
    assert "calculate_roe" not in caplog.text
    assert "Tool executed:" not in caplog.text


def test_multi_step_financial_tools_preserve_sources_and_no_provider_calls(monkeypatch) -> None:
    client = Mock()
    calls = [
        tool_call("get_validated_measures", {
            "company_id": "airbus", "fiscal_years": [2025], "concepts": ["revenue"]
        }, "measure"),
        tool_call("calculate_financial_ratio", {
            "company_id": "airbus", "fiscal_year": 2025, "metric_name": "net_margin"
        }, "ratio"),
        tool_call("analyze_financials", {
            "company_ids": ["airbus", "safran"], "fiscal_years": [2025],
            "metrics": ["revenue", "net_margin"], "accounting_basis": "ifrs",
            "consolidation_scope": "consolidated",
        }, "comparison"),
    ]
    client.responses.create.side_effect = [
        *(response_with_call(call) for call in calls),
        final_response("Verified comparison [S1] [S2] [S3]."),
    ]
    sources = [
        AnswerSource(source_id=f"S{i}", chunk_id=f"chunk-{i}", company="Airbus",
                     reporting_year=2025, document_type="Financial report",
                     source_filename="airbus.pdf", page_numbers=[i], section_path=[],
                     content_type="verified_financial_fact", similarity_score=1.0)
        for i in range(1, 4)
    ]
    from app.tool_registry import ToolExecutionResult
    used = []

    def fake_tool(name, _arguments, *, source_id_start, **_kwargs):
        used.append((name, source_id_start))
        source = sources[len(used) - 1]
        return ToolExecutionResult(output=json.dumps({"ok": True, "source_id": source.source_id}),
                                   sources=[source])

    monkeypatch.setattr("app.llm.execute_tool_call", fake_tool)
    provider, store = Mock(), Mock()
    result = answer_with_tools("Compare Airbus and Safran 2025 margins.", client=client,
                               provider=provider, store=store)
    assert [source.source_id for source in result.sources] == ["S1", "S2", "S3"]
    assert [step.tool_name for step in result.tool_trace] == [
        "get_validated_measures", "calculate_financial_ratio", "analyze_financials"
    ]
    assert used == [("get_validated_measures", 1), ("calculate_financial_ratio", 2),
                    ("analyze_financials", 3)]
    provider.embed_texts.assert_not_called()
    store.search.assert_not_called()


def test_invalid_arguments_recover_without_executing_tool() -> None:
    client = Mock()
    client.responses.create.side_effect = [
        response_with_call(tool_call("calculate_financial_ratio", {"company_id": "airbus"}, "bad")),
        final_response("I cannot calculate without a valid metric request."),
    ]
    result = answer_with_tools("Calculate an invalid ratio.", client=client)
    assert result.sources == []
    output = function_outputs(client.responses.create.call_args.kwargs["input"])[0]
    assert json.loads(output["output"]) == {"ok": False, "error": "invalid_tool_arguments"}
    assert result.tool_trace[0].status == "rejected"
    assert result.tool_trace[0].executed is False
    assert result.tool_trace[0].error_code == "invalid_tool_arguments"


def test_repeated_call_is_not_executed_twice(monkeypatch) -> None:
    client = Mock()
    call = tool_call("calculate_financial_ratio", {
        "company_id": "airbus", "fiscal_year": 2025, "metric_name": "roe",
    }, "first")
    repeated = tool_call("calculate_financial_ratio", {
        "metric_name": "roe", "fiscal_year": 2025, "company_id": "airbus",
    }, "second")
    client.responses.create.side_effect = [response_with_call(call),
                                          response_with_call(repeated),
                                          final_response("ROE is 20%. ")]
    executed = Mock(return_value=__import__("app.tool_registry", fromlist=["ToolExecutionResult"]).ToolExecutionResult(
        output='{"ok":true,"status":"available","value":"20.0"}', sources=[]))
    monkeypatch.setattr("app.llm.execute_tool_call", executed)
    generated = answer_with_tools("ROE for 20 and 100?", client=client)
    assert executed.call_count == 1
    outputs = function_outputs(client.responses.create.call_args.kwargs["input"])
    assert json.loads(outputs[-1]["output"])["error"] == "repeated_tool_call"
    assert [step.status for step in generated.tool_trace] == ["success", "rejected"]
    assert generated.tool_trace[1].executed is False


def test_unverified_citation_is_repaired_once(monkeypatch) -> None:
    client = Mock()
    search = tool_call("search_reports", {
        "query": "Airbus revenue", "company": "Airbus", "reporting_year": 2025,
        "top_k": 1,
    }, "search")
    client.responses.create.side_effect = [
        response_with_call(search), final_response("Revenue is 73,420 [S99]."),
        final_response("Revenue is 73,420 [S1]."),
    ]
    monkeypatch.setitem(TOOL_HANDLERS, "search_reports", lambda **_kwargs: [result()])
    generated = answer_with_tools("Airbus revenue?", client=client)
    assert generated.answer == "Revenue is 73,420 [S1]."
    assert len(generated.sources) == 1
    assert client.responses.create.call_args.kwargs["tool_choice"] == "none"


def test_unrepairable_citation_returns_safe_unavailable(monkeypatch) -> None:
    client = Mock()
    search = tool_call("search_reports", {
        "query": "Airbus revenue", "company": "Airbus", "reporting_year": 2025,
        "top_k": 1,
    }, "search")
    client.responses.create.side_effect = [response_with_call(search),
                                          final_response("Made up [S99]."),
                                          final_response("Still made up [S99].")]
    monkeypatch.setitem(TOOL_HANDLERS, "search_reports", lambda **_kwargs: [result()])
    generated = answer_with_tools("Airbus revenue?", client=client)
    assert "cannot provide a source-verified answer" in generated.answer


def test_unsupported_financial_number_is_repaired_or_withheld(monkeypatch) -> None:
    client = Mock()
    search = tool_call("search_reports", {
        "query": "Airbus revenue", "company": "Airbus", "reporting_year": 2025,
        "top_k": 1,
    }, "search")
    client.responses.create.side_effect = [
        response_with_call(search),
        final_response("Airbus revenue was 74,420 million [S1]."),
        final_response("Airbus revenue was 73,420 million [S1]."),
    ]
    monkeypatch.setitem(TOOL_HANDLERS, "search_reports", lambda **_kwargs: [result()])
    generated = answer_with_tools("Airbus FY2025 revenue?", client=client)
    assert generated.answer == "Airbus revenue was 73,420 million [S1]."
    assert client.responses.create.call_count == 3
    assert client.responses.create.call_args.kwargs["tool_choice"] == "none"

    client = Mock()
    client.responses.create.side_effect = [
        response_with_call(search),
        final_response("Airbus revenue was 74,420 million [S1]."),
        final_response("Airbus revenue was 74,420 million [S1]."),
    ]
    generated = answer_with_tools("Airbus FY2025 revenue?", client=client)
    assert generated.answer == "I cannot provide a source-verified answer from the available evidence."


def test_report_number_without_any_current_tool_evidence_fails_closed() -> None:
    client = Mock()
    client.responses.create.return_value = final_response(
        "The reported ROE was 20% in 2025."
    )
    generated = answer_with_tools("What was Airbus ROE in 2025?", client=client)
    assert "cannot provide a source-verified answer" in generated.answer
    assert generated.sources == []
    assert client.responses.create.call_count == 1


def test_tool_backend_failure_is_recoverable_without_leaking_details(monkeypatch, caplog) -> None:
    client = Mock()
    client.responses.create.side_effect = [
        response_with_call(tool_call("get_validated_measures", {
            "company_id": "airbus", "fiscal_years": [2025], "concepts": ["revenue"],
        }, "failed")),
        final_response("The cached measure is temporarily unavailable."),
    ]

    def broken_tool(*_args, **_kwargs):
        raise RuntimeError("secret source details")

    monkeypatch.setattr("app.llm.execute_tool_call", broken_tool)
    with caplog.at_level(logging.ERROR):
        answer = answer_with_tools("Airbus revenue in 2025?", client=client)
    output = function_outputs(client.responses.create.call_args.kwargs["input"])[0]
    assert json.loads(output["output"])["error"] == "tool_unavailable"
    assert answer.sources == []
    assert "secret" not in caplog.text
    assert answer.tool_trace[0].status == "error"
    assert answer.tool_trace[0].error_code == "tool_unavailable"
    assert "secret" not in answer.tool_trace[0].model_dump_json()
