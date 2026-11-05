"""Application service for bounded tool-assisted answer generation."""

import logging
import re
from app.embeddings import EmbeddingConfigurationError, EmbeddingProvider
from app.llm import GeneratedAnswer, LLMConfigurationError, LLMModelUnavailableError, answer_with_tools
from app.models import AskResponse
from app.vector_store import QdrantVectorStore
from app.ai_limits import AIResourceLimitError


logger = logging.getLogger(__name__)
_DEEP_REQUEST = re.compile(
    r"\b(why|drivers?|causes?|investigat\w*|reconcil\w*|in.depth|"
    r"deep\s+analys\w*|what\s+(?:led\s+to|explains?))\b|"
    r"\bexplain\b.{0,70}\b(change|reversal|divergence|decline|increase)\b",
    re.IGNORECASE,
)


def _wants_deep_research(question: str, history: list[dict[str, str]] | None) -> bool:
    if _DEEP_REQUEST.search(question):
        return True
    if re.match(r"^\s*(?:and|what about|compare both)\b", question, re.I) and history:
        previous = next((item.get("content", "") for item in reversed(history)
                         if item.get("role") == "user"), "")
        return bool(_DEEP_REQUEST.search(previous))
    return False


class RAGConfigurationError(Exception):
    """Raised when retrieval or generation is not configured."""


class RAGServiceError(Exception):
    """Raised when retrieval or grounded generation fails safely."""


class RAGModelUnavailableError(RAGServiceError):
    """The selected conversation model is unavailable."""


def answer_question(
    question: str,
    *,
    history: list[dict[str, str]] | None = None,
    provider: EmbeddingProvider | None = None,
    store: QdrantVectorStore | None = None,
    report_manager=None,
    model: str | None = None,
    reasoning_effort: str | None = None,
    answer_generator=answer_with_tools,
) -> AskResponse:
    """Generate an answer through the existing bounded explicit-tool loop."""
    try:
        kwargs = {"provider": provider, "store": store}
        if history is not None:
            kwargs["history"] = history
        if report_manager is not None:
            kwargs["report_manager"] = report_manager
        if model is not None:
            kwargs["model"] = model
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
        if _wants_deep_research(question, history) and answer_generator is answer_with_tools:
            kwargs["research_depth"] = "deep"
        generated: GeneratedAnswer = answer_generator(question, **kwargs)
    except AIResourceLimitError:
        raise
    except (LLMConfigurationError, EmbeddingConfigurationError) as exc:
        raise RAGConfigurationError("Answer service is not configured") from exc
    except LLMModelUnavailableError as exc:
        raise RAGModelUnavailableError("The selected model is unavailable") from exc
    except Exception as exc:
        logger.error("Answer generation failed (%s)", type(exc).__name__)
        raise RAGServiceError("Answer generation failed") from exc

    return AskResponse(answer=generated.answer, sources=generated.sources,
                       tool_trace=generated.tool_trace, report_job=generated.report_job,
                       model_used=generated.model_used,
                       reasoning_effort_used=generated.reasoning_effort_used)
