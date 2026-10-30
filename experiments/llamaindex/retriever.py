"""Thin adapter around LlamaIndex's in-memory vector index and retriever."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from llama_index.core import VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters

from .fake_embeddings import DeterministicHashEmbedding
from .models import RetrievalHit


class OfflineLlamaIndexRetriever:
    """Build and query an in-memory LlamaIndex index with no service clients."""

    def __init__(
        self,
        nodes: Sequence[TextNode],
        *,
        embed_model: DeterministicHashEmbedding | None = None,
    ) -> None:
        if not nodes:
            raise ValueError("At least one TextNode is required")
        self.embed_model = embed_model or DeterministicHashEmbedding()
        self.index = VectorStoreIndex(
            nodes=list(nodes),
            embed_model=self.embed_model,
            show_progress=False,
        )

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: dict[str, str | int] | None = None,
    ) -> list[RetrievalHit]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        metadata_filters = None
        if filters:
            metadata_filters = MetadataFilters(
                filters=[
                    ExactMatchFilter(key=key, value=value)
                    for key, value in sorted(filters.items())
                ]
            )
        retriever = self.index.as_retriever(
            similarity_top_k=top_k,
            filters=metadata_filters,
        )
        results = retriever.retrieve(query)
        return [
            RetrievalHit(
                chunk_id=result.node.node_id,
                similarity_score=float(result.score) if result.score is not None else None,
                metadata=dict(result.node.metadata),
            )
            for result in results
        ]

