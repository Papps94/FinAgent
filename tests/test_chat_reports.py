"""Conversational report generation uses the existing jobs, without external services."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock
from fastapi.testclient import TestClient

from app.analysis_models import AnalysisCompanyOption, AnalysisOptionsResponse
from app.chat_report_tool import queue_chat_report
from app.conversation_store import ConversationStore
from app.financial_report_jobs import ReportJobStore, ReportManager
from app.llm import answer_with_tools
from app.models import AskResponse
from app.tool_registry import execute_tool_call
import app.main as main


def options():
    return AnalysisOptionsResponse(companies=[
        AnalysisCompanyOption(company_id="airbus", name="Airbus", fiscal_years=[2024, 2025]),
        AnalysisCompanyOption(company_id="safran", name="Safran", fiscal_years=[2025]),
    ], metrics=[], accounting_bases=[], consolidation_scopes=[])


def manager(tmp_path):
    store = ReportJobStore(tmp_path / "jobs.sqlite3", tmp_path / "pdfs")
    store.initialize()
    return ReportManager(store)


def arguments(companies=None, years=None, report_type="company_comparison", focus=None):
    return {"company_ids": companies if companies is not None else ["airbus", "safran"],
            "fiscal_years": years if years is not None else [2024, 2025],
            "report_type": report_type, "focus_areas": focus or []}


def test_direct_report_request_queues_existing_job_and_persists_focus(tmp_path, monkeypatch):
    monkeypatch.setattr("app.chat_report_tool.analysis_options", options)
    jobs = manager(tmp_path)
    result = execute_tool_call("generate_financial_report", json.dumps(arguments(focus=["profitability", "cash_flow"])),
                               report_manager=jobs)
    assert result.report_job is not None
    assert result.report_job.status.value == "queued"
    assert jobs.get(result.report_job.report_id).request.focus_areas == ["profitability", "cash_flow"]
    assert json.loads(result.output)["report_id"] == result.report_job.report_id
    assert result.sources == []


def test_ambiguous_and_unavailable_report_selections_never_queue(tmp_path, monkeypatch):
    monkeypatch.setattr("app.chat_report_tool.analysis_options", options)
    jobs = manager(tmp_path)
    missing, job = queue_chat_report(arguments(companies=[], years=[]), jobs)
    assert missing["error"] == "clarification_required" and job is None
    unavailable, job = queue_chat_report(arguments(companies=["unknown"], years=[2025],
                                                   report_type="single_company"), jobs)
    assert unavailable["error"] == "unavailable_company" and job is None
    bad_year, job = queue_chat_report(arguments(companies=["airbus"], years=[2023], report_type="single_company"), jobs)
    assert bad_year["error"] == "unavailable_year" and job is None
    assert jobs.store._connect().execute("SELECT COUNT(*) FROM report_jobs").fetchone()[0] == 0


def test_model_cannot_invent_selection_absent_from_chat(tmp_path, monkeypatch):
    monkeypatch.setattr("app.chat_report_tool.analysis_options", options)
    jobs = manager(tmp_path)
    response, job = queue_chat_report(arguments(), jobs,
                                      selection_context="Please generate a report for Airbus in 2025.")
    assert response == {"ok": False, "error": "clarification_required", "missing": ["companies", "years"]}
    assert job is None
    assert jobs.store._connect().execute("SELECT COUNT(*) FROM report_jobs").fetchone()[0] == 0


def test_follow_up_uses_history_and_queues_once(tmp_path, monkeypatch):
    monkeypatch.setattr("app.chat_report_tool.analysis_options", options)
    jobs = manager(tmp_path)
    client = Mock()
    call = SimpleNamespace(type="function_call", name="generate_financial_report", call_id="call-1",
                           arguments=json.dumps(arguments()))
    client.responses.create.side_effect = [
        SimpleNamespace(output=[call], output_text=""),
        SimpleNamespace(output=[], output_text="The comparison report is queued."),
    ]
    history = [{"role": "user", "content": "Compare Airbus and Safran for 2024 and 2025."},
               {"role": "assistant", "content": "I can analyze both years."}]
    answer = answer_with_tools("Now generate the report", history=history,
                               client=client, report_manager=jobs)
    assert answer.report_job is not None
    assert answer.report_job.request.company_ids == ["airbus", "safran"]
    first = client.responses.create.call_args_list[0].kwargs
    assert first["input"][0:2] == history
    second = client.responses.create.call_args_list[1].kwargs
    assert second["tool_choice"] == "none"
    assert any(item.get("type") == "function_call_output" for item in second["input"] if isinstance(item, dict))
    assert jobs.store._connect().execute("SELECT COUNT(*) FROM report_jobs").fetchone()[0] == 1


def test_conversation_reopens_report_job_without_model_call(tmp_path, monkeypatch):
    monkeypatch.setattr("app.chat_report_tool.analysis_options", options)
    jobs = manager(tmp_path)
    _, job = queue_chat_report(arguments(), jobs)
    conversations = ConversationStore(tmp_path / "conversations.sqlite3")
    conversation = conversations.create()
    conversations.append_exchange(conversation.id, 0, "Generate our report",
                                  AskResponse(answer="Queued.", report_job=job))
    reopened = ConversationStore(conversations.path).get(conversation.id)
    assert reopened.messages[1].report_job.report_id == job.report_id
    assert reopened.messages[1].report_job.request.company_ids == ["airbus", "safran"]
    assert conversations.snapshot(conversation.id)[1][0]["content"] == "Generate our report"


def test_ask_api_returns_and_persists_structured_job(tmp_path, monkeypatch):
    monkeypatch.setattr("app.chat_report_tool.analysis_options", options)
    jobs = manager(tmp_path)
    conversations = ConversationStore(tmp_path / "api-conversations.sqlite3")
    model = Mock()
    call = SimpleNamespace(type="function_call", name="generate_financial_report", call_id="report-call",
                           arguments=json.dumps(arguments()))
    model.responses.create.side_effect = [
        SimpleNamespace(output=[call], output_text=""),
        SimpleNamespace(output=[], output_text="Your comparison report is queued."),
    ]
    monkeypatch.setattr("app.llm._client_and_model", lambda client: (model, "test-model"))
    main.app.dependency_overrides[main.get_report_manager] = lambda: jobs
    main.app.dependency_overrides[main.get_conversation_store] = lambda: conversations
    try:
        client = TestClient(main.app)
        created = client.post("/conversations").json()
        response = client.post("/ask", json={"conversation_id": created["id"],
                                             "question": "Generate Airbus and Safran 2024–2025 report"})
        assert response.status_code == 200
        payload = response.json()
        assert payload["report_job"]["status"] == "queued"
        assert payload["report_job"]["request"]["company_ids"] == ["airbus", "safran"]
        reopened = client.get(f"/conversations/{created['id']}").json()
        assert reopened["messages"][1]["report_job"]["report_id"] == payload["report_job"]["report_id"]
        assert jobs.get(payload["report_job"]["report_id"]).status.value == "queued"
    finally:
        main.app.dependency_overrides.clear()


def test_concurrent_asks_cannot_queue_an_orphaned_report_job(tmp_path, monkeypatch):
    """The losing turn is rejected before GPT can execute a report tool."""
    monkeypatch.setattr("app.chat_report_tool.analysis_options", options)
    jobs = manager(tmp_path)
    conversations = ConversationStore(tmp_path / "concurrent-conversations.sqlite3")
    session = conversations.create()
    entered = Event()
    release = Event()
    calls = []

    def report_answer(question, *, history, report_manager, model, reasoning_effort):
        calls.append(question)
        entered.set()
        assert release.wait(timeout=10)
        _, job = queue_chat_report(arguments(), report_manager)
        return AskResponse(answer="Your report is queued.", report_job=job)

    monkeypatch.setattr(main, "answer_with_rag", report_answer)
    main.app.dependency_overrides[main.get_report_manager] = lambda: jobs
    main.app.dependency_overrides[main.get_conversation_store] = lambda: conversations
    try:
        with TestClient(main.app) as client, ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(client.post, "/ask", json={"conversation_id": session.id,
                                                         "question": "Generate the report"})
            assert entered.wait(timeout=10)
            second = client.post("/ask", json={"conversation_id": session.id,
                                                "question": "Generate the report again"})
            assert second.status_code == 409
            assert client.delete(f"/conversations/{session.id}").status_code == 409
            assert client.patch(f"/conversations/{session.id}/model", json={
                "model": conversations.get(session.id).model,
                "reasoning_effort": conversations.get(session.id).reasoning_effort,
            }).status_code == 409
            release.set()
            completed = first.result(timeout=10)
            assert completed.status_code == 200
            assert len(calls) == 1
            report_id = completed.json()["report_job"]["report_id"]
            assert jobs.get(report_id).report_id == report_id
            assert jobs.store._connect().execute("SELECT COUNT(*) FROM report_jobs").fetchone()[0] == 1
            messages = conversations.get(session.id).messages
            assert messages[1].report_job.report_id == report_id
    finally:
        release.set()
        main.app.dependency_overrides.clear()


def test_provider_failure_after_queue_preserves_job_handle(tmp_path, monkeypatch):
    monkeypatch.setattr("app.chat_report_tool.analysis_options", options)
    jobs = manager(tmp_path)
    model = Mock()
    call = SimpleNamespace(type="function_call", name="generate_financial_report", call_id="report-call",
                           arguments=json.dumps(arguments()))
    # Simulate the existing safe provider wrapper's public failure type.
    from app.llm import LLMServiceError
    model.responses.create.side_effect = [SimpleNamespace(output=[call], output_text=""),
                                          LLMServiceError("provider unavailable")]
    answer = answer_with_tools("Generate Airbus and Safran report for 2024 and 2025",
                               client=model, report_manager=jobs)
    assert answer.report_job is not None
    assert "queued" in answer.answer


def test_model_call_budget_after_queue_still_returns_report_handle(tmp_path, monkeypatch):
    from app.ai_limits import request_budget
    monkeypatch.setattr("app.chat_report_tool.analysis_options", options)
    monkeypatch.setenv("FINAGENT_CHAT_MAX_MODEL_CALLS", "1")
    jobs = manager(tmp_path)
    model = Mock()
    call = SimpleNamespace(type="function_call", name="generate_financial_report", call_id="report-call",
                           arguments=json.dumps(arguments()))
    model.responses.create.return_value = SimpleNamespace(output=[call], output_text="")
    with request_budget("chat"):
        answer = answer_with_tools("Generate Airbus and Safran report for 2024 and 2025",
                                   client=model, report_manager=jobs)
    assert model.responses.create.call_count == 1
    assert answer.report_job is not None
    assert jobs.get(answer.report_job.report_id).status.value == "queued"
    assert "queued" in answer.answer
