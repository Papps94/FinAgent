"""Read-only LlamaIndex adapter for FinAgent's existing Qdrant payloads."""

from __future__ import annotations

from typing import Any, Sequence

from llama_index.core import VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.bridge.pydantic import Field, PrivateAttr
from llama_index.core.schema import MetadataMode
from llama_index.core.schema import BaseNode, TextNode
from llama_index.core.vector_stores import FilterCondition, FilterOperator
from llama_index.core.vector_stores.types import (
    BasePydanticVectorStore,
    MetadataFilter,
    MetadataFilters,
    VectorStoreQuery,
    VectorStoreQueryMode,
    VectorStoreQueryResult,
)
from qdrant_client import QdrantClient, models

from app.embeddings import EmbeddingProvider
from app.indexing import collection_identity, normalized_key
from app.retrieval import RetrievalResult, _result_from_point
from app.vector_store import QdrantVectorStore


class ReadOnlyVectorStoreError(RuntimeError):
    """Raised when a write is attempted through the experiment adapter."""


class FinAgentEmbeddingAdapter(BaseEmbedding):
    """Expose FinAgent's embedding-provider contract to LlamaIndex."""

    dimensions: int = Field(ge=1)
    _provider: EmbeddingProvider = PrivateAttr()

    def __init__(self, provider: EmbeddingProvider) -> None:
        super().__init__(model_name=provider.model_name, dimensions=provider.dimensions)
        self._provider = provider

    def _embed_one(self, text: str) -> list[float]:
        vectors = self._provider.embed_texts([text])
        if len(vectors) != 1 or len(vectors[0]) != self.dimensions:
            raise ValueError("The embedding provider returned an invalid query vector")
        return vectors[0]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embed_one(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._embed_one(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embed_one(text)


def default_llamaindex_payload_is_compatible(payload: dict[str, Any]) -> bool:
    """Whether the payload contains LlamaIndex's serialized-node fields.

    FinAgent payloads intentionally use their own explicit schema. They contain
    ``text`` but not LlamaIndex's ``_node_content`` and ``_node_type`` fields,
    so the default adapter should not be assumed compatible.
    """

    return bool(payload.get("_node_content") and payload.get("_node_type"))


def payload_to_text_node(payload: dict[str, Any], point_id: object) -> TextNode:
    """Map one production payload into a LlamaIndex node without mutation."""

    required = {
        "chunk_id",
        "text",
        "company",
        "reporting_year",
        "document_type",
        "source_filename",
        "page_start",
        "page_end",
        "page_numbers",
        "section_path",
        "content_type",
        "source_spans",
    }
    missing = required.difference(payload)
    if missing:
        raise ValueError(f"Qdrant payload is missing fields: {sorted(missing)}")
    metadata = {key: value for key, value in payload.items() if key != "text"}
    metadata["qdrant_point_id"] = str(point_id)
    keys = sorted(metadata)
    return TextNode(
        id_=str(payload["chunk_id"]),
        text=str(payload["text"]),
        metadata=metadata,
        excluded_embed_metadata_keys=keys,
        excluded_llm_metadata_keys=keys,
    )


def _qdrant_filter(filters: MetadataFilters | None) -> models.Filter | None:
    if filters is None:
        return None
    if filters.condition not in (None, FilterCondition.AND):
        raise ValueError("Only AND metadata filters are supported in this experiment")

    conditions: list[models.FieldCondition] = []
    for item in filters.filters:
        if not isinstance(item, MetadataFilter):
            raise ValueError("Nested metadata filters are not supported")
        if item.operator != FilterOperator.EQ:
            raise ValueError("Only exact-match metadata filters are supported")
        conditions.append(
            models.FieldCondition(
                key=item.key,
                match=models.MatchValue(value=item.value),
            )
        )
    return models.Filter(must=conditions) if conditions else None


class FinAgentQdrantReadOnlyAdapter(BasePydanticVectorStore):
    """Expose FinAgent Qdrant points through LlamaIndex's vector-store API.

    Only ``query`` is implemented. Every mutation method fails explicitly.
    """

    stores_text: bool = True
    is_embedding_query: bool = True
    collection_name: str
    dimensions: int
    _client: QdrantClient = PrivateAttr()

    def __init__(
        self,
        *,
        client: QdrantClient,
        collection_name: str,
        dimensions: int,
    ) -> None:
        super().__init__(collection_name=collection_name, dimensions=dimensions)
        self._client = client

    @property
    def client(self) -> QdrantClient:
        return self._client

    def add(self, nodes: Sequence[BaseNode], **kwargs: Any) -> list[str]:
        raise ReadOnlyVectorStoreError("The experiment adapter is read-only")

    def delete(self, ref_doc_id: str, **delete_kwargs: Any) -> None:
        raise ReadOnlyVectorStoreError("The experiment adapter is read-only")

    def delete_nodes(
        self,
        node_ids: list[str] | None = None,
        filters: MetadataFilters | None = None,
        **delete_kwargs: Any,
    ) -> None:
        raise ReadOnlyVectorStoreError("The experiment adapter is read-only")

    def clear(self) -> None:
        raise ReadOnlyVectorStoreError("The experiment adapter is read-only")

    def query(
        self, query: VectorStoreQuery, **kwargs: Any
    ) -> VectorStoreQueryResult:
        if query.mode != VectorStoreQueryMode.DEFAULT:
            raise ValueError("Only dense default-mode retrieval is supported")
        if query.query_embedding is None:
            raise ValueError("A precomputed query embedding is required")
        if len(query.query_embedding) != self.dimensions:
            raise ValueError(
                f"Expected a {self.dimensions}-dimension query embedding"
            )

        response = self._client.query_points(
            collection_name=self.collection_name,
            query=query.query_embedding,
            query_filter=_qdrant_filter(query.filters),
            limit=query.similarity_top_k,
            with_payload=True,
            with_vectors=False,
        )
        nodes: list[TextNode] = []
        similarities: list[float] = []
        ids: list[str] = []
        for point in response.points:
            node = payload_to_text_node(dict(point.payload or {}), point.id)
            nodes.append(node)
            similarities.append(float(point.score))
            ids.append(node.node_id)
        return VectorStoreQueryResult(
            nodes=nodes,
            similarities=similarities,
            ids=ids,
        )


def _metadata_filters(
    *,
    company: str | None,
    reporting_year: int | None,
    document_type: str | None,
    document_id: str | None,
) -> MetadataFilters | None:
    values: list[MetadataFilter] = []
    if company is not None:
        values.append(
            MetadataFilter(
                key="company_key",
                value=normalized_key(company),
                operator=FilterOperator.EQ,
            )
        )
    if reporting_year is not None:
        values.append(
            MetadataFilter(
                key="reporting_year",
                value=reporting_year,
                operator=FilterOperator.EQ,
            )
        )
    if document_type is not None:
        values.append(
            MetadataFilter(
                key="document_type_key",
                value=normalized_key(document_type),
                operator=FilterOperator.EQ,
            )
        )
    if document_id is not None:
        values.append(
            MetadataFilter(
                key="document_id",
                value=document_id,
                operator=FilterOperator.EQ,
            )
        )
    return MetadataFilters(filters=values) if values else None


def retrieve_chunks_with_llamaindex(
    question: str,
    provider: EmbeddingProvider,
    store: QdrantVectorStore,
    *,
    top_k: int = 5,
    company: str | None = None,
    reporting_year: int | None = None,
    document_type: str | None = None,
    document_id: str | None = None,
) -> list[RetrievalResult]:
    """Retrieve raw Qdrant neighbors through LlamaIndex.

    The call signature and return type match FinAgent's ``retrieve_chunks``.
    Unlike production retrieval, this intentionally does not apply FinAgent's
    financial reranker.
    """

    if not question.strip():
        raise ValueError("question must not be empty")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    store.validate_collection(collection_identity(provider))
    vector_store = FinAgentQdrantReadOnlyAdapter(
        client=store.client,
        collection_name=store.collection_name,
        dimensions=provider.dimensions,
    )
    index = VectorStoreIndex.from_vector_store(
        vector_store,
        embed_model=FinAgentEmbeddingAdapter(provider),
    )
    retriever = index.as_retriever(
        similarity_top_k=top_k,
        filters=_metadata_filters(
            company=company,
            reporting_year=reporting_year,
            document_type=document_type,
            document_id=document_id,
        ),
    )
    results: list[RetrievalResult] = []
    for item in retriever.retrieve(question):
        payload = dict(item.node.metadata)
        payload["text"] = item.node.get_content(metadata_mode=MetadataMode.NONE)
        results.append(_result_from_point(float(item.score), payload))
    return results
