"""Conversation model selection and report-model metadata without paid calls."""

from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient

import app.main as main
import app.model_catalog as catalog
from app.conversation_store import ConversationStore
from app.financial_report_jobs import ReportJobStore, ReportManager
from app.financial_report_models import ReportRequest
from app.llm import answer_with_tools
from app.models import AskResponse
from app.rag import RAGModelUnavailableError


def test_catalog_uses_account_listing_and_falls_back_safely(monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "gpt-5.6-terra")
    monkeypatch.setattr(catalog, "_account_models", lambda _window: frozenset({
        "gpt-5.6-terra", "gpt-5-mini", "text-embedding-3-small"}))
    options = catalog.model_catalog()
    assert [item.id for item in options.models] == ["gpt-5.6-terra", "gpt-5-mini"]
    assert all(item.verified for item in options.models)
    assert catalog.validate_selected_model("gpt-5-mini") == "gpt-5-mini"
    assert catalog.validate_selection("gpt-5-mini", "high") == ("gpt-5-mini", "high")
    assert catalog.model_catalog().models[-1].reasoning_efforts == ["low", "medium", "high"]
    monkeypatch.setattr(catalog, "_account_models", lambda _window: None)
    assert [item.id for item in catalog.model_catalog().models] == ["gpt-5.6-terra"]
    assert catalog.validate_selected_model("gpt-5.6-terra") == "gpt-5.6-terra"


def test_account_list_exposes_gpt6_but_rejects_unlisted_or_unsupported_efforts(monkeypatch):
    monkeypatch.setattr(catalog, "_account_models", lambda _window: frozenset({
        "gpt-6-luna", "gpt-5-mini"}))
    models = catalog.model_catalog().models
    assert "gpt-6-luna" in [item.id for item in models if item.verified]
    assert "xhigh" in next(item.reasoning_efforts for item in models if item.id == "gpt-6-luna")
    assert "xhigh" not in next(item.reasoning_efforts for item in models if item.id == "gpt-5-mini")
    from pytest import raises
    with raises(catalog.ModelChoiceError):
        catalog.validate_selection("gpt-5-mini", "xhigh")
    with raises(catalog.ModelChoiceError):
        catalog.validate_selection("gpt-6-astra", "high")


def test_api_persists_selection_and_passes_it_to_generation(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_MODEL", "gpt-5.6-terra")
    monkeypatch.setattr(catalog, "_account_models", lambda _window: frozenset({
        "gpt-5.6-terra", "gpt-5-mini"}))
    store = ConversationStore(tmp_path / "conversations.sqlite3")
    main.app.dependency_overrides[main.get_conversation_store] = lambda: store
    calls = []

    def offline_answer(question, *, history, report_manager, model, reasoning_effort):
        calls.append((model, reasoning_effort))
        return AskResponse(answer="A general answer.", model_used=model,
                           reasoning_effort_used=reasoning_effort)

    monkeypatch.setattr(main, "answer_with_rag", offline_answer)
    try:
        client = TestClient(main.app)
        created = client.post("/conversations", json={"model": "gpt-5-mini"})
        assert created.status_code == 201
        conversation_id = created.json()["id"]
        assert created.json()["model"] == "gpt-5-mini"
        assert created.json()["reasoning_effort"] == "medium"
        first = client.post("/ask", json={"question": "What is a margin?",
                                           "conversation_id": conversation_id})
        assert first.status_code == 200
        assert first.json()["model_used"] == "gpt-5-mini"
        assert first.json()["reasoning_effort_used"] == "medium"
        changed = client.patch(f"/conversations/{conversation_id}/model",
                               json={"model": "gpt-5.6-terra", "reasoning_effort": "xhigh"})
        assert changed.json()["model"] == "gpt-5.6-terra"
        assert changed.json()["reasoning_effort"] == "xhigh"
        second = client.post("/ask", json={"question": "And liquidity?",
                                            "conversation_id": conversation_id})
        assert second.status_code == 200
        assert calls == [("gpt-5-mini", "medium"), ("gpt-5.6-terra", "xhigh")]
        reopened = ConversationStore(store.path).get(conversation_id)
        assert reopened.model == "gpt-5.6-terra"
        assert [item.model_used for item in reopened.messages if item.role == "assistant"] == [
            "gpt-5-mini", "gpt-5.6-terra"]
        assert [item.reasoning_effort_used for item in reopened.messages if item.role == "assistant"] == [
            "medium", "xhigh"]
        assert client.post("/conversations", json={"model": "text-embedding-3-small"}).status_code == 422
        assert client.post("/conversations", json={"model": "gpt-5-mini",
                                                         "reasoning_effort": "xhigh"}).status_code == 422
        assert client.patch(f"/conversations/{conversation_id}/model",
                            json={"model": "gpt-5.6-sol"}).status_code == 422
    finally:
        main.app.dependency_overrides.clear()


def test_responses_requests_use_selected_model_and_return_provider_model():
    client = Mock()
    client.responses.create.return_value = SimpleNamespace(
        output=[], output_text="A general answer.", model="gpt-5-mini-2025-08-07")
    client.responses.create.return_value.reasoning = SimpleNamespace(effort="high")
    answer = answer_with_tools("What is a margin?", client=client, model="gpt-5-mini",
                               reasoning_effort="high")
    assert client.responses.create.call_args.kwargs["model"] == "gpt-5-mini"
    assert client.responses.create.call_args.kwargs["reasoning"] == {"effort": "high"}
    assert answer.model_used == "gpt-5-mini-2025-08-07"
    assert answer.reasoning_effort_used == "high"


def test_unavailable_model_returns_safe_http_error(monkeypatch):
    def unavailable(*_args, **_kwargs):
        raise RAGModelUnavailableError("provider details must remain private")

    monkeypatch.setattr(main, "answer_with_rag", unavailable)
    response = TestClient(main.app).post("/ask", json={"question": "What is a margin?"})
    assert response.status_code == 503
    assert response.json() == {
        "detail": "The selected model or reasoning level is unavailable. Choose another setting."
    }


def test_report_job_uses_chat_model_or_explicit_report_override(monkeypatch, tmp_path):
    request = ReportRequest(report_type="single_company", company_ids=["airbus"],
                            fiscal_years=[2025])
    manager = ReportManager(ReportJobStore(tmp_path / "jobs.sqlite3", tmp_path / "pdfs"))
    monkeypatch.delenv("OPENAI_REPORT_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_REPORT_REASONING_EFFORT", raising=False)
    selected = manager.submit(request, model="gpt-5-mini", reasoning_effort="high")
    assert manager.get(selected.report_id).model_requested == "gpt-5-mini"
    assert manager.get(selected.report_id).reasoning_effort_requested == "high"
    monkeypatch.setenv("OPENAI_REPORT_MODEL", "gpt-5.6-terra")
    monkeypatch.setenv("OPENAI_REPORT_REASONING_EFFORT", "xhigh")
    overridden = manager.submit(request, model="gpt-5-mini", reasoning_effort="high")
    assert manager.get(overridden.report_id).model_requested == "gpt-5.6-terra"
    assert manager.get(overridden.report_id).reasoning_effort_requested == "xhigh"
    completed = manager.store.complete(overridden.report_id, "ai_interpretation",
                                       attempted=True, accepted=True, fallback_reason=None,
                                       model_used="gpt-5.6-terra", reasoning_effort_used="xhigh")
    assert completed.model_used == "gpt-5.6-terra"
    assert completed.reasoning_effort_used == "xhigh"
