"""Offline limits and report de-duplication regressions."""

from concurrent.futures import ThreadPoolExecutor
import json
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient
import pytest

import app.main as main
from app.ai_limits import AIConcurrencyGate, AIResourceLimitError, budgeted_parse, request_budget
from app.financial_report_jobs import ReportJobStore, ReportManager, ReportQueueFullError
from app.financial_report_models import ReportRequest
from app.llm import _create_response, answer_with_tools
from app.embeddings import OpenAIEmbeddingProvider
from app.models import AskResponse


def _report() -> ReportRequest:
    return ReportRequest(report_type="company_comparison", company_ids=["airbus", "safran"],
                         fiscal_years=[2024, 2025])


def test_question_limit_rejects_before_provider(monkeypatch):
    monkeypatch.setenv("FINAGENT_CHAT_MAX_QUESTION_CHARS", "256")
    called = Mock()
    monkeypatch.setattr(main, "answer_with_rag", called)
    response = TestClient(main.app).post("/ask", json={"question": "x" * 257})
    assert response.status_code == 413
    assert response.json()["detail"] == "Question is too long; shorten it and try again"
    called.assert_not_called()


def test_busy_chat_rejects_before_provider_and_recovers(monkeypatch):
    gate = AIConcurrencyGate(1)
    monkeypatch.setattr(main, "chat_gate", gate)
    entered, release = Event(), Event()
    calls = []

    def answer(question, *, report_manager):
        calls.append(question)
        entered.set()
        assert release.wait(10)
        return AskResponse(answer="Done")

    monkeypatch.setattr(main, "answer_with_rag", answer)
    client = TestClient(main.app)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(client.post, "/ask", json={"question": "First"})
            assert entered.wait(10)
            busy = client.post("/ask", json={"question": "Second"})
            assert busy.status_code == 429
            assert busy.json()["detail"] == "AI Assistant is busy; retry in a moment"
            release.set()
            assert first.result(10).status_code == 200
        assert client.post("/ask", json={"question": "Third"}).status_code == 200
        assert calls == ["First", "Third"]
    finally:
        release.set()


def test_responses_output_and_cumulative_budget_use_provider_usage(monkeypatch):
    monkeypatch.setenv("FINAGENT_CHAT_MAX_MODEL_CALLS", "2")
    monkeypatch.setenv("FINAGENT_CHAT_MAX_TOTAL_TOKENS", "1000")
    monkeypatch.setenv("FINAGENT_CHAT_MAX_OUTPUT_TOKENS", "512")
    client = Mock()
    client.responses.create.return_value = SimpleNamespace(usage=SimpleNamespace(total_tokens=700))
    with request_budget("chat") as budget:
        _create_response(client, model="test-model", input="hello")
        _create_response(client, model="test-model", input="hello")
        with pytest.raises(AIResourceLimitError):
            _create_response(client, model="test-model", input="hello")
    assert budget.calls == 2 and budget.observed_tokens == 1400
    assert client.responses.create.call_count == 2
    assert client.responses.create.call_args.kwargs["max_output_tokens"] == 512


def test_structured_financial_extraction_shares_an_analysis_budget(monkeypatch):
    monkeypatch.setenv("FINAGENT_ANALYSIS_MAX_MODEL_CALLS", "1")
    monkeypatch.setenv("FINAGENT_ANALYSIS_MAX_OUTPUT_TOKENS", "2048")
    client = Mock()
    client.responses.parse.return_value = SimpleNamespace(usage=SimpleNamespace(total_tokens=400))
    with request_budget("analysis"):
        budgeted_parse(client, model="test-model", input="statement", text_format=object)
        with pytest.raises(AIResourceLimitError):
            budgeted_parse(client, model="test-model", input="statement", text_format=object)
    assert client.responses.parse.call_count == 1
    assert client.responses.parse.call_args.kwargs["max_output_tokens"] == 2048


def test_query_embeddings_consume_the_same_request_budget(monkeypatch):
    monkeypatch.setenv("FINAGENT_CHAT_MAX_MODEL_CALLS", "1")
    client = Mock()
    client.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(index=0, embedding=[0.1, 0.2])],
        usage=SimpleNamespace(total_tokens=9),
    )
    provider = OpenAIEmbeddingProvider(client=client, dimensions=2)
    with request_budget("chat") as budget:
        assert provider.embed_texts(["revenue"]) == [[0.1, 0.2]]
        with pytest.raises(AIResourceLimitError):
            provider.embed_texts(["assets"])
    assert budget.observed_tokens == 9
    assert client.embeddings.create.call_count == 1


def test_tool_budget_exhaustion_is_not_hidden_as_a_retrieval_error(monkeypatch):
    client = Mock()
    client.responses.create.return_value = SimpleNamespace(
        output=[SimpleNamespace(type="function_call", name="search_reports", call_id="c1",
                                arguments=json.dumps({"query": "revenue", "top_k": 5}))],
        usage=SimpleNamespace(total_tokens=100),
    )
    def exhausted(*args, **kwargs):
        raise AIResourceLimitError("The AI request budget was reached; narrow the request and try again")
    monkeypatch.setattr("app.llm.execute_tool_call", exhausted)
    with request_budget("chat"), pytest.raises(AIResourceLimitError):
        answer_with_tools("What was revenue?", client=client)
    assert client.responses.create.call_count == 1


def test_identical_active_reports_share_one_job_across_managers(tmp_path, monkeypatch):
    path, pdfs = tmp_path / "jobs.sqlite3", tmp_path / "pdfs"
    first = ReportManager(ReportJobStore(path, pdfs))
    second = ReportManager(ReportJobStore(path, pdfs))
    request = _report()
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = list(pool.map(lambda manager: manager.submit(request), [first, second]))
    assert jobs[0].report_id == jobs[1].report_id
    assert len(first.list_recent()) == 1
    different = first.submit(request.model_copy(update={"analytical_brief": "Focus on cash flow"}))
    assert different.report_id != jobs[0].report_id
    monkeypatch.setenv("FINAGENT_REPORT_MAX_ACTIVE_JOBS", "2")
    with pytest.raises(ReportQueueFullError):
        first.submit(request.model_copy(update={"analytical_brief": "Focus on margins"}))
    # A duplicate still reuses its job even when the queue is full.
    assert first.submit(request).report_id == jobs[0].report_id


def test_report_api_reuses_active_job_and_returns_the_same_download_handle(tmp_path):
    jobs = ReportManager(ReportJobStore(tmp_path / "api-jobs.sqlite3", tmp_path / "pdfs"))
    main.app.dependency_overrides[main.get_report_manager] = lambda: jobs
    try:
        client = TestClient(main.app)
        payload = _report().model_dump(mode="json")
        first = client.post("/reports", json=payload)
        duplicate = client.post("/reports", json=payload)
        assert first.status_code == duplicate.status_code == 202
        assert first.json()["report_id"] == duplicate.json()["report_id"]
        assert jobs.get(first.json()["report_id"]).status.value == "queued"
    finally:
        main.app.dependency_overrides.clear()
