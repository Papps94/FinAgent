"""Persistent chat sessions without external model or Qdrant calls."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.conversation_store import ConversationConflictError, ConversationNotFoundError, ConversationStore
from app.models import AnswerSource, AskResponse
from app.tool_trace import ToolTrace


def answer() -> AskResponse:
    return AskResponse(answer="Airbus revenue [S1].", sources=[AnswerSource(
        source_id="S1", chunk_id="chunk-1", company="Airbus", reporting_year=2025,
        document_type="FY report", source_filename="airbus.pdf", page_numbers=[24],
        section_path=["Income statement"], content_type="table", similarity_score=0.9,
    )], tool_trace=[ToolTrace(tool_name="search_reports", argument_summary={"top_k": 5},
                              duration_ms=3, status="success", executed=True,
                              result_metadata={"source_count": 1})])


@pytest.fixture
def store(tmp_path):
    return ConversationStore(tmp_path / "sessions.sqlite3")


def test_session_lifecycle_and_reopen_preserves_evidence(store):
    created = store.create()
    assert store.list()[0].id == created.id
    revision, history = store.snapshot(created.id)
    assert (revision, history) == (0, [])
    store.append_exchange(created.id, revision, "Airbus 2025 revenue?", answer())
    detail = store.get(created.id)
    assert [message.role for message in detail.messages] == ["user", "assistant"]
    assert [message.sequence for message in detail.messages] == [1, 2]
    assert detail.title == "Airbus 2025 revenue?"
    assert detail.messages[1].sources[0].chunk_id == "chunk-1"
    assert detail.messages[1].tool_trace[0].tool_name == "search_reports"
    reopened = ConversationStore(store.path).get(created.id)
    assert reopened.messages == detail.messages
    assert store.rename(created.id, "Research").title == "Research"
    store.delete(created.id)
    with pytest.raises(ConversationNotFoundError):
        store.get(created.id)


def test_context_is_bounded_isolated_and_does_not_include_tool_payloads(store):
    first, second = store.create(), store.create()
    for index in range(10):
        revision, _ = store.snapshot(first.id)
        store.append_exchange(first.id, revision, f"Airbus question {index}", answer())
    revision, history = store.snapshot(first.id)
    assert revision == 10
    assert len(history) <= 12
    assert history[0]["role"] == "user" and history[-1]["role"] == "assistant"
    assert sum(len(item["content"]) for item in history) <= 12000
    assert "chunk-1" not in json.dumps(history)
    assert store.snapshot(second.id) == (0, [])


def test_concurrent_writes_cannot_interleave_or_overwrite(store):
    session = store.create()
    revision, _ = store.snapshot(session.id)
    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = list(executor.map(lambda n: _attempt_append(store, session.id, revision, n), range(2)))
    assert sorted(outcomes) == ["conflict", "saved"]
    assert [message.sequence for message in store.get(session.id).messages] == [1, 2]


def _attempt_append(store, session_id, revision, number):
    try:
        store.append_exchange(session_id, revision, f"question {number}", answer())
        return "saved"
    except ConversationConflictError:
        return "conflict"


def test_deleted_and_malformed_history_is_safe(store):
    session = store.create()
    store.append_exchange(session.id, 0, "Question", answer())
    with store._connect() as db:
        db.execute("UPDATE messages SET sources_json='invalid' WHERE role='assistant'")
    assert len(store.get(session.id).messages) == 1
    assert store.snapshot(session.id) == (1, [])
    store.delete(session.id)
    with pytest.raises(ConversationNotFoundError):
        store.append_exchange(session.id, 1, "Question", answer())


def test_conversation_api_uses_history_and_persists_only_success(monkeypatch, store):
    main.app.dependency_overrides[main.get_conversation_store] = lambda: store
    calls = []

    def fake_answer(question, *, history, report_manager, model, reasoning_effort):
        calls.append((question, history))
        return answer()

    monkeypatch.setattr(main, "answer_with_rag", fake_answer)
    try:
        with TestClient(main.app) as client:
            created = client.post("/conversations").json()
            first = client.post("/ask", json={"question": "Airbus 2025 revenue?",
                                              "conversation_id": created["id"]})
            assert first.status_code == 200
            assert first.json()["conversation_id"] == created["id"]
            second = client.post("/ask", json={"question": "What about 2024?",
                                               "conversation_id": created["id"]})
            assert second.status_code == 200
            assert calls[0][1] == []
            assert calls[1][1] == [
                {"role": "user", "content": "Airbus 2025 revenue?"},
                {"role": "assistant", "content": "Airbus revenue [S1]."},
            ]
            reopened = client.get(f"/conversations/{created['id']}").json()
            assert len(reopened["messages"]) == 4
            assert reopened["messages"][1]["sources"][0]["source_id"] == "S1"
            assert reopened["messages"][1]["tool_trace"][0]["tool_name"] == "search_reports"
            assert client.patch(f"/conversations/{created['id']}", json={"title": "Research"}).json()["title"] == "Research"
            assert client.get("/conversations").json()[0]["message_count"] == 4
            assert client.delete(f"/conversations/{created['id']}").status_code == 204
            assert client.post("/ask", json={"question": "Again?", "conversation_id": created["id"]}).status_code == 404
    finally:
        main.app.dependency_overrides.clear()


def test_failed_ask_does_not_append_and_legacy_request_stays_stateless(monkeypatch, store):
    main.app.dependency_overrides[main.get_conversation_store] = lambda: store
    session = store.create()

    def failed(question, *, history, report_manager, model, reasoning_effort):
        from app.rag import RAGServiceError
        raise RAGServiceError("secret provider detail")

    monkeypatch.setattr(main, "answer_with_rag", failed)
    try:
        with TestClient(main.app) as client:
            response = client.post("/ask", json={"question": "Failed?", "conversation_id": session.id})
            assert response.status_code == 502
            assert "secret" not in response.text
            assert store.get(session.id).messages == []
            monkeypatch.setattr(main, "answer_with_rag", lambda question, *, history, report_manager, model, reasoning_effort: answer())
            recovered = client.post("/ask", json={"question": "Retry", "conversation_id": session.id})
            assert recovered.status_code == 200
            assert len(store.get(session.id).messages) == 2
            monkeypatch.setattr(main, "answer_with_rag", lambda question, *, report_manager: AskResponse(answer="General answer", sources=[]))
            legacy = client.post("/ask", json={"question": "General question"})
            assert legacy.json() == {"answer": "General answer", "sources": []}
            assert len(store.get(session.id).messages) == 2
    finally:
        main.app.dependency_overrides.clear()
