"""Minimal Qdrant storage operations for FinAgent chunks."""

import os
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models


load_dotenv()

DEFAULT_QDRANT_URL = "http://localhost:6333"
DEFAULT_COLLECTION_NAME = "finagent_chunks_openai_text_embedding_3_small_v1"


class VectorStoreError(Exception):
    """Base exception for safe vector-store failures."""


class CollectionNotFoundError(VectorStoreError):
    """Raised when retrieval is attempted before indexing."""


class IncompatibleCollectionError(VectorStoreError):
    """Raised instead of destructively recreating an incompatible collection."""


@dataclass(frozen=True)
class CollectionIdentity:
    provider: str
    model: str
    dimensions: int
    input_version: str

    def as_metadata(self) -> dict[str, str | int]:
        return {
            "provider": self.provider,
            "model": self.model,
            "dimensions": self.dimensions,
            "input_version": self.input_version,
        }


@dataclass(frozen=True)
class SearchFilters:
    company_key: str | None = None
    reporting_year: int | None = None
    document_type_key: str | None = None
    document_id: str | None = None


@dataclass(frozen=True)
class VectorPoint:
    point_id: str
    vector: list[float]
    payload: dict[str, Any]


class QdrantVectorStore:
    """Typed wrapper around the small subset of Qdrant used by FinAgent."""

    _PAYLOAD_INDEXES = {
        "company_key": models.PayloadSchemaType.KEYWORD,
        "reporting_year": models.PayloadSchemaType.INTEGER,
        "document_type_key": models.PayloadSchemaType.KEYWORD,
        "document_id": models.PayloadSchemaType.KEYWORD,
    }

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        *,
        create_payload_indexes: bool = True,
    ) -> None:
        self.client = client
        self.collection_name = collection_name
        self.create_payload_indexes = create_payload_indexes

    @classmethod
    def from_environment(cls) -> "QdrantVectorStore":
        url = os.getenv("QDRANT_URL", DEFAULT_QDRANT_URL)
        api_key = os.getenv("QDRANT_API_KEY")
        collection_name = os.getenv(
            "QDRANT_COLLECTION", DEFAULT_COLLECTION_NAME
        )
        return cls(
            QdrantClient(url=url, api_key=api_key or None),
            collection_name,
        )

    def ensure_collection(self, identity: CollectionIdentity) -> None:
        """Create a compatible collection, or validate the existing one."""
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=identity.dimensions,
                    distance=models.Distance.COSINE,
                ),
                metadata={"finagent": identity.as_metadata()},
            )
        else:
            self.validate_collection(identity)

        if self.create_payload_indexes:
            self._ensure_payload_indexes()

    def validate_collection(self, identity: CollectionIdentity) -> None:
        """Fail safely if collection vector settings or identity differ."""
        if not self.client.collection_exists(self.collection_name):
            raise CollectionNotFoundError(
                f"Qdrant collection '{self.collection_name}' does not exist"
            )

        info = self.client.get_collection(self.collection_name)
        vector_config = info.config.params.vectors
        if not isinstance(vector_config, models.VectorParams):
            raise IncompatibleCollectionError(
                "The Qdrant collection does not use one unnamed dense vector"
            )
        if (
            vector_config.size != identity.dimensions
            or vector_config.distance != models.Distance.COSINE
        ):
            raise IncompatibleCollectionError(
                "The Qdrant collection has incompatible vector settings"
            )

        metadata = (info.config.metadata or {}).get("finagent")
        if metadata != identity.as_metadata():
            raise IncompatibleCollectionError(
                "The Qdrant collection belongs to a different embedding space"
            )

    def _ensure_payload_indexes(self) -> None:
        info = self.client.get_collection(self.collection_name)
        existing = set(info.payload_schema)
        for field_name, field_type in self._PAYLOAD_INDEXES.items():
            if field_name not in existing:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=field_type,
                    wait=True,
                )

    def retrieve_payloads(
        self, point_ids: Sequence[str]
    ) -> dict[str, dict[str, Any]]:
        if not point_ids:
            return {}
        records = self.client.retrieve(
            collection_name=self.collection_name,
            ids=list(point_ids),
            with_payload=True,
            with_vectors=False,
        )
        return {str(record.id): dict(record.payload or {}) for record in records}

    def upsert(self, points: Sequence[VectorPoint]) -> None:
        if not points:
            return
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(
                    id=point.point_id,
                    vector=point.vector,
                    payload=point.payload,
                )
                for point in points
            ],
            wait=True,
        )

    def update_payload(self, point_id: str, payload: Mapping[str, Any]) -> None:
        self.client.set_payload(
            collection_name=self.collection_name,
            payload=dict(payload),
            points=[point_id],
            wait=True,
        )

    def document_point_ids(self, document_id: str) -> set[str]:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            ]
        )
        point_ids: set[str] = set()
        offset: int | str | None = None
        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            point_ids.update(str(record.id) for record in records)
            if offset is None:
                return point_ids

    def delete_points(self, point_ids: Sequence[str]) -> None:
        if not point_ids:
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.PointIdsList(points=list(point_ids)),
            wait=True,
        )

    def search(
        self,
        query_vector: list[float],
        *,
        limit: int,
        filters: SearchFilters | None = None,
    ) -> list[models.ScoredPoint]:
        conditions: list[models.FieldCondition] = []
        if filters:
            for field_name in (
                "company_key",
                "reporting_year",
                "document_type_key",
                "document_id",
            ):
                value = getattr(filters, field_name)
                if value is not None:
                    conditions.append(
                        models.FieldCondition(
                            key=field_name,
                            match=models.MatchValue(value=value),
                        )
                    )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=models.Filter(must=conditions) if conditions else None,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return list(response.points)
