"""Tests for the /ask orchestration boundary without external calls."""

import logging

import pytest

from app.embeddings import EmbeddingConfigurationError
from app.llm import GeneratedAnswer, LLMConfigurationError
from app.models import AnswerSource
from app.tool_trace import ToolTrace
from app.rag import RAGConfigurationError, RAGServiceError, _wants_deep_research, answer_question


def test_deep_research_intent_is_scoped_to_investigative_questions_and_followups() -> None:
    assert _wants_deep_research("Why did Safran earnings reverse in 2025?", None)
    assert _wants_deep_research("And Airbus?", [
        {"role": "user", "content": "Investigate Safran's earnings drivers."},
        {"role": "assistant", "content": "Source-backed analysis."},
    ])
    assert not _wants_deep_research("Explain what ROE means.", None)
    assert not _wants_deep_research("What was Airbus revenue?", None)


def source() -> AnswerSource:
    return AnswerSource(
        source_id="S1",
        chunk_id="airbus-revenue",
        company="Airbus",
        reporting_year=2025,
        document_type="FY financial report",
        source_filename="airbus-report.pdf",
        page_numbers=[24],
        section_path=["Revenue"],
        content_type="narrative",
        similarity_score=0.91,
    )


def test_answer_question_returns_generated_answer_and_sources() -> None:
    calls = []
    provider = object()
    store = object()

    def fake_generator(question, *, provider, store):
        calls.append((question, provider, store))
        return GeneratedAnswer("Revenue increased [S1].", [source()])

    response = answer_question(
        "What happened to revenue?",
        provider=provider,
        store=store,
        answer_generator=fake_generator,
    )

    assert calls == [("What happened to revenue?", provider, store)]
    assert response.answer == "Revenue increased [S1]."
    assert response.sources[0].source_id == "S1"


def test_direct_answer_can_return_no_sources() -> None:
    def fake_generator(question, *, provider, store):
        return GeneratedAnswer("ROE is a profitability ratio.", [])

    response = answer_question("What is ROE?", answer_generator=fake_generator)
    assert response.answer == "ROE is a profitability ratio."
    assert response.sources == []


def test_answer_question_forwards_optional_safe_tool_trace() -> None:
    step = ToolTrace(tool_name="search_reports", argument_summary={"top_k": 5},
                     duration_ms=14, status="success", executed=True,
                     result_metadata={"source_count": 1})

    def fake_generator(question, *, provider, store):
        return GeneratedAnswer("Revenue [S1].", [source()], [step])

    response = answer_question("Revenue?", answer_generator=fake_generator)
    assert response.tool_trace == [step]


@pytest.mark.parametrize(
    "error", [LLMConfigurationError(), EmbeddingConfigurationError()]
)
def test_configuration_errors_are_mapped(error) -> None:
    def fake_generator(question, *, provider, store):
        raise error

    with pytest.raises(RAGConfigurationError):
        answer_question("Question", answer_generator=fake_generator)


def test_failures_log_only_exception_type(caplog) -> None:
    def fake_generator(question, *, provider, store):
        raise RuntimeError("question-text retrieved-text secret-key")

    with caplog.at_level(logging.ERROR), pytest.raises(RAGServiceError):
        answer_question("question-text", answer_generator=fake_generator)

    assert "RuntimeError" in caplog.text
    assert "question-text" not in caplog.text
    assert "retrieved-text" not in caplog.text
    assert "secret-key" not in caplog.text
