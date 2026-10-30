"""Tests for the RAG-backed /ask endpoint without external calls."""

from fastapi.testclient import TestClient

import app.main as main
from app.models import AnswerSource, AskResponse
from app.rag import RAGConfigurationError, RAGServiceError
from app.tool_trace import ToolTrace

client = TestClient(main.app)


def test_ask_returns_grounded_answer_and_sources(monkeypatch) -> None:
    received_questions = []

    def fake_answer_with_rag(question: str, *, report_manager) -> AskResponse:
        received_questions.append(question)
        return AskResponse(
            answer="Airbus reported revenue growth [S1].",
            sources=[
                AnswerSource(
                    source_id="S1",
                    chunk_id="airbus-revenue",
                    company="Airbus",
                    reporting_year=2025,
                    document_type="FY financial report",
                    source_filename="airbus-report.pdf",
                    page_numbers=[24, 25],
                    section_path=["Financial statements", "Revenue"],
                    content_type="mixed",
                    similarity_score=0.91,
                )
            ],
        )

    monkeypatch.setattr(main, "answer_with_rag", fake_answer_with_rag)

    response = client.post("/ask", json={"question": "What is revenue?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Airbus reported revenue growth [S1].",
        "sources": [
            {
                "source_id": "S1",
                "chunk_id": "airbus-revenue",
                "company": "Airbus",
                "reporting_year": 2025,
                "document_type": "FY financial report",
                "source_filename": "airbus-report.pdf",
                "page_numbers": [24, 25],
                "section_path": ["Financial statements", "Revenue"],
                "content_type": "mixed",
                "similarity_score": 0.91,
            }
        ],
    }
    assert received_questions == ["What is revenue?"]


def test_ask_requires_a_question() -> None:
    response = client.post("/ask", json={})

    assert response.status_code == 422


def test_ask_optionally_returns_execution_trace_without_changing_legacy_fields(monkeypatch) -> None:
    def fake_answer_with_rag(question: str, *, report_manager) -> AskResponse:
        return AskResponse(answer="ROE is 20%.", sources=[], tool_trace=[
            ToolTrace(tool_name="calculate_roe", argument_summary={"input_count": 2},
                      duration_ms=2, status="success", executed=True,
                      result_metadata={"calculated": True, "source_count": 0})
        ])

    monkeypatch.setattr(main, "answer_with_rag", fake_answer_with_rag)
    response = client.post("/ask", json={"question": "Calculate ROE"})
    assert response.status_code == 200
    assert response.json()["answer"] == "ROE is 20%."
    assert response.json()["sources"] == []
    assert response.json()["tool_trace"][0]["tool_name"] == "calculate_roe"


def test_ask_rejects_an_empty_question() -> None:
    response = client.post("/ask", json={"question": ""})

    assert response.status_code == 422


def test_ask_returns_503_when_rag_is_not_configured(monkeypatch) -> None:
    def fake_answer_with_rag(question: str, *, report_manager) -> AskResponse:
        raise RAGConfigurationError("missing test key")

    monkeypatch.setattr(main, "answer_with_rag", fake_answer_with_rag)

    response = client.post("/ask", json={"question": "What is revenue?"})

    assert response.status_code == 503
    assert response.json() == {"detail": "The RAG service is not configured"}
    assert "key" not in response.text.lower()


def test_ask_returns_502_when_provider_fails(monkeypatch) -> None:
    def fake_answer_with_rag(question: str, *, report_manager) -> AskResponse:
        raise RAGServiceError("provider test failure")

    monkeypatch.setattr(main, "answer_with_rag", fake_answer_with_rag)

    response = client.post("/ask", json={"question": "What is revenue?"})

    assert response.status_code == 502
    assert response.json() == {
        "detail": "The RAG service could not answer the request"
    }
    assert "provider test failure" not in response.text
