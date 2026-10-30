"""Tests for embedding providers without external API requests."""

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from openai import OpenAIError

from app.embeddings import (
    EmbeddingConfigurationError,
    EmbeddingResponseError,
    EmbeddingServiceError,
    OpenAIEmbeddingProvider,
)


def test_openai_provider_returns_vectors_in_input_order() -> None:
    client = Mock()
    client.embeddings.create.return_value = SimpleNamespace(
        data=[
            SimpleNamespace(index=1, embedding=[0.0, 1.0, 0.0]),
            SimpleNamespace(index=0, embedding=[1.0, 0.0, 0.0]),
        ]
    )
    provider = OpenAIEmbeddingProvider(
        client=client,
        model_name="test-model",
        dimensions=3,
    )

    vectors = provider.embed_texts(["first", "second"])

    assert vectors == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    client.embeddings.create.assert_called_once_with(
        model="test-model",
        input=["first", "second"],
        encoding_format="float",
        dimensions=3,
    )


def test_openai_provider_requires_key_without_injected_client(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(EmbeddingConfigurationError):
        OpenAIEmbeddingProvider(model_name="test-model", dimensions=3)


def test_openai_provider_rejects_wrong_vector_size() -> None:
    client = Mock()
    client.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(index=0, embedding=[1.0, 0.0])]
    )
    provider = OpenAIEmbeddingProvider(
        client=client,
        model_name="test-model",
        dimensions=3,
    )

    with pytest.raises(EmbeddingResponseError):
        provider.embed_texts(["text"])


def test_openai_provider_logs_only_safe_error_type(caplog) -> None:
    client = Mock()
    client.embeddings.create.side_effect = OpenAIError(
        "provider failure containing secret-test-key"
    )
    provider = OpenAIEmbeddingProvider(
        api_key="secret-test-key",
        client=client,
        model_name="test-model",
        dimensions=3,
    )

    with caplog.at_level(logging.ERROR), pytest.raises(EmbeddingServiceError):
        provider.embed_texts(["text"])

    assert "OpenAIError" in caplog.text
    assert "secret-test-key" not in caplog.text
    assert "provider failure" not in caplog.text
