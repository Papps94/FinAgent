"""Embedding provider interfaces and the OpenAI implementation."""

import logging
import os
from typing import Any, Protocol, Sequence

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from app.ai_limits import current_budget


load_dotenv()

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_MODEL_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}
logger = logging.getLogger(__name__)


class EmbeddingConfigurationError(Exception):
    """Raised when an embedding provider is not configured correctly."""


class EmbeddingServiceError(Exception):
    """Raised when an embedding provider request fails safely."""


class EmbeddingResponseError(Exception):
    """Raised when an embedding provider returns invalid vectors."""


class EmbeddingProvider(Protocol):
    """Small provider contract used by indexing and retrieval."""

    provider_name: str
    model_name: str
    dimensions: int

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one embedding for every input text, in input order."""


class OpenAIEmbeddingProvider:
    """Generate embeddings with the OpenAI Embeddings API."""

    provider_name = "openai"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model_name: str | None = None,
        dimensions: int | None = None,
        client: Any | None = None,
    ) -> None:
        self.model_name = model_name or os.getenv(
            "OPENAI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL
        )
        if dimensions is None:
            dimensions = DEFAULT_MODEL_DIMENSIONS.get(self.model_name)
        if dimensions is None or dimensions <= 0:
            raise EmbeddingConfigurationError(
                "Embedding dimensions must be configured for this model"
            )
        self.dimensions = dimensions

        configured_key = api_key or os.getenv("OPENAI_API_KEY")
        if client is None and not configured_key:
            raise EmbeddingConfigurationError("OPENAI_API_KEY is not configured")

        self._client = client or OpenAI(api_key=configured_key)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Return validated float embeddings in the original input order."""
        values = list(texts)
        if not values:
            return []
        if any(not value.strip() for value in values):
            raise ValueError("Embedding inputs must not be empty")

        budget = current_budget()
        if budget is not None:
            budget.before_call()
        try:
            response = self._client.embeddings.create(
                model=self.model_name,
                input=values,
                encoding_format="float",
                dimensions=self.dimensions,
            )
        except OpenAIError as exc:
            logger.error("OpenAI embedding request failed (%s)", type(exc).__name__)
            raise EmbeddingServiceError("The embedding provider request failed") from exc
        if budget is not None:
            budget.record(response)

        ordered = sorted(response.data, key=lambda item: item.index)
        if len(ordered) != len(values):
            raise EmbeddingResponseError(
                "The embedding provider returned an unexpected vector count"
            )

        vectors = [list(item.embedding) for item in ordered]
        if any(len(vector) != self.dimensions for vector in vectors):
            raise EmbeddingResponseError(
                "The embedding provider returned an unexpected vector size"
            )
        return vectors
