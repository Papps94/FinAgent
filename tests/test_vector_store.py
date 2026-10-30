"""Tests for the Qdrant storage wrapper using in-memory Qdrant."""

from qdrant_client import QdrantClient, models

from app.vector_store import (
    CollectionIdentity,
    IncompatibleCollectionError,
    QdrantVectorStore,
    SearchFilters,
    VectorPoint,
)


def identity(model: str = "test-model", dimensions: int = 3) -> CollectionIdentity:
    return CollectionIdentity(
        provider="test",
        model=model,
        dimensions=dimensions,
        input_version="chunk-text-v1",
    )


def memory_store(name: str = "chunks") -> QdrantVectorStore:
    return QdrantVectorStore(
        QdrantClient(":memory:"),
        name,
        create_payload_indexes=False,
    )


def test_collection_is_created_and_validated() -> None:
    store = memory_store()

    store.ensure_collection(identity())
    store.validate_collection(identity())

    info = store.client.get_collection(store.collection_name)
    assert info.config.params.vectors.size == 3
    assert info.config.params.vectors.distance == models.Distance.COSINE
    assert info.config.metadata == {"finagent": identity().as_metadata()}


def test_incompatible_collection_is_not_recreated() -> None:
    store = memory_store()
    store.client.create_collection(
        collection_name=store.collection_name,
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
        metadata={"finagent": identity(dimensions=2).as_metadata()},
    )

    try:
        store.ensure_collection(identity(dimensions=3))
    except IncompatibleCollectionError:
        pass
    else:
        raise AssertionError("Expected an incompatible collection error")

    assert store.client.get_collection(store.collection_name).config.params.vectors.size == 2


def test_upsert_search_filter_update_and_delete() -> None:
    store = memory_store()
    store.ensure_collection(identity())
    store.upsert(
        [
            VectorPoint(
                point_id="00000000-0000-0000-0000-000000000001",
                vector=[1.0, 0.0, 0.0],
                payload={
                    "chunk_id": "airbus-1",
                    "company_key": "airbus",
                    "reporting_year": 2025,
                    "document_type_key": "annual_report",
                    "document_id": "airbus:2025:report.pdf",
                },
            ),
            VectorPoint(
                point_id="00000000-0000-0000-0000-000000000002",
                vector=[0.0, 1.0, 0.0],
                payload={
                    "chunk_id": "safran-1",
                    "company_key": "safran",
                    "reporting_year": 2025,
                    "document_type_key": "annual_report",
                    "document_id": "safran:2025:report.pdf",
                },
            ),
        ]
    )

    results = store.search(
        [1.0, 0.0, 0.0],
        limit=5,
        filters=SearchFilters(company_key="airbus", reporting_year=2025),
    )
    assert [point.payload["chunk_id"] for point in results] == ["airbus-1"]

    point_id = "00000000-0000-0000-0000-000000000001"
    store.update_payload(point_id, {"content_type": "narrative"})
    assert store.retrieve_payloads([point_id])[point_id]["content_type"] == "narrative"

    assert store.document_point_ids("airbus:2025:report.pdf") == {point_id}
    store.delete_points([point_id])
    assert store.retrieve_payloads([point_id]) == {}
