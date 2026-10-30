from __future__ import annotations

import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

pytest.importorskip("llama_index.core")

from app.indexing import payload_for_chunk
from app.vector_store import CollectionIdentity, QdrantVectorStore, VectorPoint
from experiments.llamaindex.evaluation import load_evaluation_cases
from experiments.llamaindex.models import EvaluationCase
from experiments.llamaindex.qdrant_adapter import (
    FinAgentEmbeddingAdapter,
    FinAgentQdrantReadOnlyAdapter,
    ReadOnlyVectorStoreError,
    default_llamaindex_payload_is_compatible,
    retrieve_chunks_with_llamaindex,
)
from experiments.llamaindex.query_vectors import (
    CachedQueryVector,
    load_query_vector_cache,
    missing_questions,
    question_sha256,
    write_query_vector_cache,
)
from experiments.llamaindex.real_vector_benchmark import (
    PROJECT_ROOT,
    RealVectorConfigurations,
    benchmark_cases,
    inspect_collection_read_only,
    run,
)


class FakeProvider:
    provider_name = "openai"
    model_name = "text-embedding-3-small-test"
    dimensions = 3

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]


def _chunk(
    chunk_id: str,
    text: str,
    *,
    company: str = "Safran",
    year: int = 2025,
    index: int = 1,
) -> dict[str, object]:
    return {
        "chunk_id": chunk_id,
        "company": company,
        "reporting_year": year,
        "document_type": "Universal registration document",
        "source_filename": "report.pdf",
        "chunk_index": index,
        "page_start": index,
        "page_end": index,
        "page_numbers": [index],
        "section_path": ["GROUP CONSOLIDATED FINANCIAL STATEMENTS"],
        "content_type": "table",
        "token_count": 20,
        "source_spans": [{"page_number": index, "start": 0, "end": len(text)}],
        "text": text,
    }


def _store() -> tuple[QdrantVectorStore, list[dict[str, object]]]:
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(
        client, "benchmark", create_payload_indexes=False
    )
    identity = CollectionIdentity(
        provider=FakeProvider.provider_name,
        model=FakeProvider.model_name,
        dimensions=FakeProvider.dimensions,
        input_version="chunk-text-v1",
    )
    store.ensure_collection(identity)
    chunks = [
        _chunk(
            "owners-profit",
            "Consolidated net income profit attributable to owners of the parent 7,177.",
            index=1,
        ),
        _chunk(
            "parent-income",
            "Parent company financial statements net income 4,500.",
            index=2,
        ),
        _chunk(
            "adjusted-income",
            "Adjusted recurring operating income 5,200.",
            index=3,
        ),
        _chunk(
            "airbus-income",
            "Consolidated net income attributable to owners.",
            company="Airbus",
            index=4,
        ),
    ]
    vectors = [
        [0.80, 0.60, 0.0],
        [0.95, 0.31, 0.0],
        [0.90, 0.435889894, 0.0],
        [1.0, 0.0, 0.0],
    ]
    store.upsert(
        [
            VectorPoint(
                point_id=index + 1,
                vector=vector,
                payload=payload_for_chunk(chunk, FakeProvider()),
            )
            for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]
    )
    return store, chunks


def _case() -> EvaluationCase:
    return EvaluationCase(
        case_id="safran-net-income",
        question="Safran 2025 IFRS consolidated net income attributable to owners of the parent",
        filters={"company": "Safran", "reporting_year": 2025},
        relevant_chunk_ids=("owners-profit",),
        expected_provenance={
            "owners-profit": {
                "company": "Safran",
                "reporting_year": 2025,
                "page_numbers": [1],
            }
        },
        ground_truth={"fact_record_path": "unused", "fact_id": "unused"},
        manual_review_required=True,
        review_note="Synthetic test case.",
    )


def _without_latency(result: dict[str, object]) -> dict[str, object]:
    copied = json.loads(json.dumps(result))
    for case in copied["cases"]:
        for configuration in case["configurations"].values():
            configuration.pop("latency_ms")
    for configuration in copied["aggregate"].values():
        configuration.pop("mean_latency_ms")
    return copied


def test_existing_payload_requires_custom_mapping_for_stable_chunk_ids() -> None:
    store, chunks = _store()
    payload = payload_for_chunk(chunks[0], FakeProvider())

    assert not default_llamaindex_payload_is_compatible(payload)
    inspection = inspect_collection_read_only(store)
    assert inspection.point_count == 4
    assert inspection.dimensions == 3
    assert inspection.distance == "Cosine"
    assert not inspection.default_llamaindex_adapter_compatible
    assert inspection.custom_read_only_adapter_compatible


def test_same_real_vectors_filters_and_scores_are_reused_by_both_paths() -> None:
    store, _ = _store()
    configurations = RealVectorConfigurations(store, dimensions=3)
    case = _case()
    vector = [1.0, 0.0, 0.0]

    finagent = configurations.finagent_vector_baseline(case, vector, limit=3)
    llamaindex = configurations.llamaindex_vector(case, vector, limit=3)

    assert [item.chunk_id for item in finagent] == [
        "parent-income",
        "adjusted-income",
        "owners-profit",
    ]
    assert [item.chunk_id for item in llamaindex] == [item.chunk_id for item in finagent]
    assert [item.score for item in llamaindex] == pytest.approx(
        [item.score for item in finagent]
    )
    assert all(item.company == "Safran" for item in llamaindex)


def test_financial_reranker_changes_order_without_changing_similarity_scores() -> None:
    store, _ = _store()
    configurations = RealVectorConfigurations(store, dimensions=3)
    case = _case()

    reranked = configurations.llamaindex_with_financial_reranker(
        case, [1.0, 0.0, 0.0], limit=3
    )

    assert reranked[0].chunk_id == "owners-profit"
    assert reranked[0].score == pytest.approx(0.8)


def test_compatible_retriever_returns_finagent_results_and_preserves_filters() -> None:
    store, _ = _store()

    results = retrieve_chunks_with_llamaindex(
        _case().question,
        FakeProvider(),
        store,
        top_k=3,
        company="Safran",
        reporting_year=2025,
    )

    assert [result.chunk_id for result in results] == [
        "parent-income",
        "adjusted-income",
        "owners-profit",
    ]
    assert all(isinstance(result.page_numbers, list) for result in results)
    assert all(result.company == "Safran" for result in results)


def test_embedding_adapter_uses_exact_finagent_provider_configuration() -> None:
    provider = FakeProvider()
    adapter = FinAgentEmbeddingAdapter(provider)

    assert adapter.model_name == provider.model_name
    assert adapter.dimensions == provider.dimensions
    assert adapter.get_query_embedding("question") == [1.0, 0.0, 0.0]


def test_benchmark_metrics_and_rankings_are_deterministic() -> None:
    store, _ = _store()
    configurations = RealVectorConfigurations(store, dimensions=3)
    case = _case()
    vectors = {question_sha256(case.question): [1.0, 0.0, 0.0]}

    first = benchmark_cases(configurations, [case], vectors)
    second = benchmark_cases(configurations, [case], vectors)

    assert _without_latency(first) == _without_latency(second)
    assert first["aggregate"]["finagent_vector_baseline"]["hit_at_3"] == 1.0
    assert first["aggregate"]["finagent_existing_retrieval"]["hit_at_1"] == 1.0
    assert first["aggregate"]["llamaindex_vector"]["hit_at_3"] == 1.0
    assert first["aggregate"]["llamaindex_financial_reranker"]["hit_at_1"] == 1.0
    assert (
        first["cases"][0]["agreement"]["raw_qdrant_vs_llamaindex"]["overlap_at_3"]
        == 1.0
    )


def test_adapter_rejects_every_mutation_and_leaves_points_unchanged() -> None:
    store, _ = _store()
    before_records, _ = store.client.scroll(
        collection_name="benchmark",
        limit=100,
        with_payload=True,
        with_vectors=True,
    )
    before = [record.model_dump(mode="json") for record in before_records]
    adapter = FinAgentQdrantReadOnlyAdapter(
        client=store.client, collection_name="benchmark", dimensions=3
    )

    with pytest.raises(ReadOnlyVectorStoreError):
        adapter.add([])
    with pytest.raises(ReadOnlyVectorStoreError):
        adapter.delete("anything")
    with pytest.raises(ReadOnlyVectorStoreError):
        adapter.delete_nodes([])
    with pytest.raises(ReadOnlyVectorStoreError):
        adapter.clear()

    after_records, _ = store.client.scroll(
        collection_name="benchmark",
        limit=100,
        with_payload=True,
        with_vectors=True,
    )
    assert [record.model_dump(mode="json") for record in after_records] == before


def test_query_vector_cache_is_versioned_validated_and_reusable(tmp_path: Path) -> None:
    path = tmp_path / "query_vectors-v1.jsonl"
    question = "What was revenue?"
    record = CachedQueryVector(
        question_sha256=question_sha256(question),
        embedding_model="test-model",
        dimensions=3,
        embedding_input_version="chunk-text-v1",
        vector=(1.0, 0.0, 0.0),
    )
    write_query_vector_cache(path, [record])

    loaded = load_query_vector_cache(
        path,
        model="test-model",
        dimensions=3,
        input_version="chunk-text-v1",
    )

    assert loaded[question_sha256(question)] == [1.0, 0.0, 0.0]
    assert missing_questions([question], loaded) == []
    assert missing_questions([question, "Missing"], loaded) == ["Missing"]


def test_default_run_never_enters_paid_embedding_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def qdrant_unavailable() -> object:
        raise ConnectionError("offline")

    def paid_path_forbidden(**kwargs: object) -> object:
        raise AssertionError("paid embedding path was called")

    monkeypatch.setattr(
        "experiments.llamaindex.real_vector_benchmark.QdrantVectorStore.from_environment",
        qdrant_unavailable,
    )
    monkeypatch.setattr(
        "experiments.llamaindex.real_vector_benchmark._prepare_paid_vectors",
        paid_path_forbidden,
    )
    protected_paths = sorted((PROJECT_ROOT / "data" / "processed").rglob("*.jsonl"))
    before = {
        path: (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
        for path in protected_paths
    }

    result, json_path, markdown_path = run(
        dataset_path=PROJECT_ROOT
        / "experiments"
        / "llamaindex"
        / "evaluation_cases.jsonl",
        query_cache_path=tmp_path / "absent-query-cache.jsonl",
        output_dir=tmp_path,
        allow_paid=False,
        now=datetime(2026, 10, 14, 12, 0, tzinfo=timezone.utc),
    )

    assert result["status"] == "blocked"
    assert result["configuration"]["paid_api_calls_made"] is False
    assert len(result["dataset"]["missing_query_vectors"]) == 8
    assert json_path.is_file()
    assert markdown_path.is_file()
    assert {
        path: (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
        for path in protected_paths
    } == before


def test_paid_mode_requires_explicit_confirmation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Paid mode requires"):
        run(
            dataset_path=PROJECT_ROOT
            / "experiments"
            / "llamaindex"
            / "evaluation_cases.jsonl",
            query_cache_path=tmp_path / "cache.jsonl",
            output_dir=tmp_path,
            allow_paid=True,
            paid_confirmation=None,
        )
