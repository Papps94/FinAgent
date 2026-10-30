"""Real-vector retrieval benchmark for FinAgent and LlamaIndex.

The default execution path is free and read-only. It requires both a running
production Qdrant collection and cached real query vectors. OpenAI is imported
only inside the explicit paid cache-preparation path.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from time import perf_counter
from typing import Any, Iterable, Sequence

from llama_index.core import VectorStoreIndex
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.schema import MetadataMode, QueryBundle
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters
from pydantic import Field
from qdrant_client import models

from app.embeddings import DEFAULT_EMBEDDING_MODEL, DEFAULT_MODEL_DIMENSIONS
from app.indexing import EMBEDDING_INPUT_VERSION, normalized_key
from app.retrieval import RetrievalResult, _result_from_point, rerank_results
from app.vector_store import (
    CollectionIdentity,
    QdrantVectorStore,
    SearchFilters,
)

from .corpus import discover_chunk_files, load_chunks
from .dataset import validate_fact_derived_cases
from .evaluation import (
    expected_provenance_correctness,
    hit_at_k,
    load_evaluation_cases,
    metadata_filter_correctness,
    provenance_correctness,
    recall_at_k,
    reciprocal_rank,
)
from .models import EvaluationCase, RetrievalHit
from .qdrant_adapter import (
    FinAgentQdrantReadOnlyAdapter,
    default_llamaindex_payload_is_compatible,
)
from .query_vectors import (
    CachedQueryVector,
    load_query_vector_cache,
    missing_questions,
    question_sha256,
    write_query_vector_cache,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = Path(__file__).with_name("evaluation_cases.jsonl")
DEFAULT_QUERY_CACHE = (
    PROJECT_ROOT / "data" / "experiments" / "llamaindex" / "query_vectors-v1.jsonl"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "experiments" / "llamaindex"
RESULT_SCHEMA_VERSION = "llamaindex-real-vector-benchmark-v2"
PAID_CONFIRMATION = "ALLOW_OPENAI_EMBEDDING_CHARGES"
K_VALUES = (1, 3, 5, 10)


class PrecomputedOnlyEmbedding(BaseEmbedding):
    """Embedding model guard: every embedding attempt is an error."""

    dimensions: int = Field(ge=1)

    def __init__(self, dimensions: int) -> None:
        super().__init__(model_name="precomputed-query-vectors-only", dimensions=dimensions)

    def _fail(self) -> list[float]:
        raise RuntimeError("The real-vector benchmark requires a cached query vector")

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._fail()

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._fail()

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._fail()


@dataclass(frozen=True)
class CollectionInspection:
    collection_name: str
    point_count: int
    distance: str
    dimensions: int
    provider: str
    embedding_model: str
    embedding_input_version: str
    payload_keys: tuple[str, ...]
    default_llamaindex_adapter_compatible: bool
    custom_read_only_adapter_compatible: bool


def inspect_collection_read_only(store: QdrantVectorStore) -> CollectionInspection:
    """Inspect one point and collection configuration without any mutation."""

    info = store.client.get_collection(store.collection_name)
    vector_config = info.config.params.vectors
    if not isinstance(vector_config, models.VectorParams):
        raise ValueError("Expected one unnamed dense Qdrant vector")
    metadata = (info.config.metadata or {}).get("finagent")
    if not isinstance(metadata, dict):
        raise ValueError("Collection is missing FinAgent embedding-space metadata")

    records, _ = store.client.scroll(
        collection_name=store.collection_name,
        limit=1,
        with_payload=True,
        with_vectors=True,
    )
    if not records:
        raise ValueError("The production collection is empty")
    record = records[0]
    payload = dict(record.payload or {})
    vector = record.vector
    if not isinstance(vector, list) or len(vector) != vector_config.size:
        raise ValueError("Stored vector shape does not match collection configuration")

    required = {
        "chunk_id",
        "text",
        "company",
        "company_key",
        "reporting_year",
        "document_type",
        "document_type_key",
        "source_filename",
        "page_numbers",
        "section_path",
        "content_type",
        "source_spans",
        "embedding_model",
        "embedding_dimensions",
        "embedding_input_version",
    }
    custom_compatible = not required.difference(payload)
    return CollectionInspection(
        collection_name=store.collection_name,
        point_count=int(info.points_count or 0),
        distance=str(vector_config.distance.value),
        dimensions=int(vector_config.size),
        provider=str(metadata.get("provider", "")),
        embedding_model=str(metadata.get("model", "")),
        embedding_input_version=str(metadata.get("input_version", "")),
        payload_keys=tuple(sorted(payload)),
        default_llamaindex_adapter_compatible=default_llamaindex_payload_is_compatible(
            payload
        ),
        custom_read_only_adapter_compatible=custom_compatible,
    )


def _production_filters(case: EvaluationCase) -> SearchFilters:
    company = case.filters.get("company")
    document_type = case.filters.get("document_type")
    year = case.filters.get("reporting_year")
    return SearchFilters(
        company_key=normalized_key(str(company)) if company is not None else None,
        reporting_year=int(year) if year is not None else None,
        document_type_key=(
            normalized_key(str(document_type)) if document_type is not None else None
        ),
    )


def _llamaindex_filters(case: EvaluationCase) -> MetadataFilters | None:
    filters: list[ExactMatchFilter] = []
    company = case.filters.get("company")
    if company is not None:
        filters.append(
            ExactMatchFilter(key="company_key", value=normalized_key(str(company)))
        )
    if "reporting_year" in case.filters:
        filters.append(
            ExactMatchFilter(
                key="reporting_year", value=int(case.filters["reporting_year"])
            )
        )
    document_type = case.filters.get("document_type")
    if document_type is not None:
        filters.append(
            ExactMatchFilter(
                key="document_type_key", value=normalized_key(str(document_type))
            )
        )
    return MetadataFilters(filters=filters) if filters else None


def _node_to_retrieval_result(item: Any) -> RetrievalResult:
    payload = dict(item.node.metadata)
    payload["text"] = item.node.get_content(metadata_mode=MetadataMode.NONE)
    return _result_from_point(float(item.score), payload)


class RealVectorConfigurations:
    """Run the three comparable configurations with one supplied query vector."""

    def __init__(self, store: QdrantVectorStore, *, dimensions: int) -> None:
        self.store = store
        self.adapter = FinAgentQdrantReadOnlyAdapter(
            client=store.client,
            collection_name=store.collection_name,
            dimensions=dimensions,
        )
        self.index = VectorStoreIndex.from_vector_store(
            self.adapter,
            embed_model=PrecomputedOnlyEmbedding(dimensions),
        )

    def finagent_vector_baseline(
        self, case: EvaluationCase, vector: list[float], *, limit: int
    ) -> list[RetrievalResult]:
        points = self.store.search(
            vector,
            limit=limit,
            filters=_production_filters(case),
        )
        return [
            _result_from_point(float(point.score), dict(point.payload or {}))
            for point in points
        ]

    def llamaindex_vector(
        self, case: EvaluationCase, vector: list[float], *, limit: int
    ) -> list[RetrievalResult]:
        retriever = self.index.as_retriever(
            similarity_top_k=limit,
            filters=_llamaindex_filters(case),
        )
        query = QueryBundle(query_str=case.question, embedding=vector)
        return [_node_to_retrieval_result(item) for item in retriever.retrieve(query)]

    def llamaindex_with_financial_reranker(
        self, case: EvaluationCase, vector: list[float], *, limit: int
    ) -> list[RetrievalResult]:
        candidate_limit = min(max(limit * 6, 30), 60)
        candidates = self.llamaindex_vector(case, vector, limit=candidate_limit)
        return rerank_results(case.question, candidates)[:limit]

    def finagent_existing_retrieval(
        self, case: EvaluationCase, vector: list[float], *, limit: int
    ) -> list[RetrievalResult]:
        """Reproduce production candidate expansion plus financial reranking."""

        candidate_limit = limit if limit > 10 else min(max(limit * 6, 30), 60)
        candidates = self.finagent_vector_baseline(
            case, vector, limit=candidate_limit
        )
        return rerank_results(case.question, candidates)[:limit]


def _as_hit(result: RetrievalResult) -> RetrievalHit:
    metadata = asdict(result)
    metadata.pop("score")
    metadata.pop("text")
    return RetrievalHit(
        chunk_id=result.chunk_id,
        similarity_score=result.score,
        metadata=metadata,
    )


def _evaluate_ranking(
    results: list[RetrievalResult], case: EvaluationCase
) -> dict[str, Any]:
    relevant = set(case.relevant_chunk_ids)
    values: dict[str, Any] = {}
    for k in K_VALUES:
        hits = [_as_hit(item) for item in results[:k]]
        values[f"hit_at_{k}"] = hit_at_k(hits, relevant)
        values[f"recall_at_{k}"] = recall_at_k(hits, relevant)
        values[f"metadata_filter_correctness_at_{k}"] = (
            metadata_filter_correctness(hits, case.filters)
        )
        values[f"provenance_correctness_at_{k}"] = provenance_correctness(hits)
        values[f"expected_provenance_correctness_at_{k}"] = (
            expected_provenance_correctness(hits, case)
        )
    values["mrr_at_10"] = reciprocal_rank(
        [_as_hit(item) for item in results[:10]], relevant
    )
    return values


def _agreement(
    left: list[RetrievalResult], right: list[RetrievalResult]
) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for k in K_VALUES:
        left_ids = [item.chunk_id for item in left[:k]]
        right_ids = [item.chunk_id for item in right[:k]]
        overlap = set(left_ids).intersection(right_ids)
        shared_rank_deltas = [
            abs(left_ids.index(chunk_id) - right_ids.index(chunk_id))
            for chunk_id in overlap
        ]
        denominator = max(len(left_ids), len(right_ids), 1)
        values[f"overlap_at_{k}"] = len(overlap) / denominator
        values[f"exact_order_at_{k}"] = left_ids == right_ids
        values[f"mean_rank_delta_at_{k}"] = (
            fmean(shared_rank_deltas) if shared_rank_deltas else None
        )
    return values


def benchmark_cases(
    configurations: RealVectorConfigurations,
    cases: Sequence[EvaluationCase],
    query_vectors: dict[str, list[float]],
) -> dict[str, Any]:
    per_case: list[dict[str, Any]] = []
    names = (
        "finagent_existing_retrieval",
        "llamaindex_vector",
        "finagent_vector_baseline",
        "llamaindex_financial_reranker",
    )
    for case in cases:
        vector = query_vectors[question_sha256(case.question)]
        rankings: dict[str, list[RetrievalResult]] = {}
        latencies: dict[str, float] = {}
        calls = (
            configurations.finagent_existing_retrieval,
            configurations.llamaindex_vector,
            configurations.finagent_vector_baseline,
            configurations.llamaindex_with_financial_reranker,
        )
        for name, call in zip(names, calls, strict=True):
            started = perf_counter()
            rankings[name] = call(case, vector, limit=10)
            latencies[name] = (perf_counter() - started) * 1000

        config_results = {
            name: {
                "latency_ms": latencies[name],
                "metrics": _evaluate_ranking(rankings[name], case),
                "ranking": [
                    {
                        "rank": rank,
                        "chunk_id": item.chunk_id,
                        "similarity_score": item.score,
                        "company": item.company,
                        "reporting_year": item.reporting_year,
                        "source_filename": item.source_filename,
                        "page_numbers": item.page_numbers,
                        "section_path": item.section_path,
                        "content_type": item.content_type,
                    }
                    for rank, item in enumerate(rankings[name], start=1)
                ],
            }
            for name in names
        }
        per_case.append(
            {
                "case": case.to_dict(),
                "configurations": config_results,
                "agreement": {
                    "finagent_existing_vs_llamaindex": _agreement(
                        rankings[names[0]], rankings[names[1]]
                    ),
                    "raw_qdrant_vs_llamaindex": _agreement(
                        rankings[names[2]], rankings[names[1]]
                    ),
                    "finagent_existing_vs_llamaindex_reranked": _agreement(
                        rankings[names[0]], rankings[names[3]]
                    ),
                },
            }
        )

    aggregate: dict[str, Any] = {}
    for name in names:
        metric_names = per_case[0]["configurations"][name]["metrics"]
        aggregate[name] = {
            "mean_latency_ms": fmean(
                item["configurations"][name]["latency_ms"] for item in per_case
            ),
            **{
                metric: fmean(
                    item["configurations"][name]["metrics"][metric]
                    for item in per_case
                )
                for metric in metric_names
            },
        }
    return {"aggregate": aggregate, "cases": per_case}


def _safe_error(exc: Exception) -> dict[str, str]:
    return {"type": type(exc).__name__, "message": "Local Qdrant is unavailable or incompatible"}


def _write_outputs(
    result: dict[str, Any], output_dir: Path, timestamp: datetime
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"real-vector-benchmark-v2-{timestamp.strftime('%Y%m%dT%H%M%SZ')}"
    json_path = output_dir / f"{stem}.json"
    markdown_path = output_dir / f"{stem}.md"
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# FinAgent vs LlamaIndex real-vector retrieval benchmark",
        "",
        f"Status: **{result['status']}**",
        "",
    ]
    if result["status"] == "blocked":
        lines.extend(["## Blockers", ""])
        lines.extend(f"- {item}" for item in result["blockers"])
        lines.extend(
            [
                "",
                "No retrieval configuration ran and no fake vectors were substituted.",
            ]
        )
    else:
        lines.extend(["## Aggregate results", ""])
        for name, metrics in result["benchmark"]["aggregate"].items():
            lines.append(f"### {name}")
            lines.append("")
            lines.append(f"- Mean latency: {metrics['mean_latency_ms']:.3f} ms")
            for k in K_VALUES:
                lines.append(
                    f"- Hit@{k}: {metrics[f'hit_at_{k}']:.3f}; "
                    f"Recall@{k}: {metrics[f'recall_at_{k}']:.3f}"
                )
            lines.append(f"- MRR@10: {metrics['mrr_at_10']:.3f}")
            lines.append("")
        lines.extend(["## Per-question results", ""])
        for item in result["benchmark"]["cases"]:
            case = item["case"]
            review_label = "provisional" if case["manual_review_required"] else "reviewed"
            lines.append(f"### {case['case_id']} ({review_label})")
            lines.append("")
            lines.append(f"Question: {case['question']}")
            lines.append("")
            for name, configuration in item["configurations"].items():
                top_ids = ", ".join(
                    entry["chunk_id"] for entry in configuration["ranking"][:5]
                )
                metrics = configuration["metrics"]
                lines.append(
                    f"- **{name}** — {configuration['latency_ms']:.3f} ms; "
                    f"Hit@5={metrics['hit_at_5']:.3f}; top IDs: {top_ids}"
                )
            agreement = item["agreement"]["finagent_existing_vs_llamaindex"]
            lines.append(
                f"- Existing FinAgent/LlamaIndex overlap@10: "
                f"{agreement['overlap_at_10']:.3f}"
            )
            lines.append("")
        baseline_agreement = all(
            item["agreement"]["raw_qdrant_vs_llamaindex"]["exact_order_at_10"]
            for item in result["benchmark"]["cases"]
        )
        lines.extend(
            [
                "## Conclusion",
                "",
                (
                    "Raw Qdrant and the read-only LlamaIndex adapter produced "
                    "the same top-10 ordering for every case. Any difference "
                    "from existing FinAgent retrieval is therefore attributable "
                    "to FinAgent's financial reranker."
                    if baseline_agreement
                    else "FinAgent and LlamaIndex had at least one top-10 ranking difference."
                ),
                "",
            ]
        )
    lines.extend(
        [
            "## Limitations",
            "",
            "- All ground-truth cases are provisional pending human retrieval review.",
            "- Latency is a local single-run measurement, not a load test.",
            "- This benchmark evaluates retrieval only, not answer generation.",
        ]
    )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, markdown_path


def _prepare_paid_vectors(
    *,
    cases: Sequence[EvaluationCase],
    current: dict[str, list[float]],
    cache_path: Path,
    model: str,
    dimensions: int,
    input_version: str,
) -> tuple[dict[str, list[float]], float]:
    missing = missing_questions((case.question for case in cases), current)
    if not missing:
        return current, 0.0
    from app.embeddings import OpenAIEmbeddingProvider

    provider = OpenAIEmbeddingProvider(model_name=model, dimensions=dimensions)
    started = perf_counter()
    generated = provider.embed_texts(missing)
    embedding_latency_ms = (perf_counter() - started) * 1000
    combined = dict(current)
    for question, vector in zip(missing, generated, strict=True):
        combined[question_sha256(question)] = vector
    records = [
        CachedQueryVector(
            question_sha256=digest,
            embedding_model=model,
            dimensions=dimensions,
            embedding_input_version=input_version,
            vector=tuple(vector),
        )
        for digest, vector in combined.items()
    ]
    write_query_vector_cache(cache_path, records)
    return combined, embedding_latency_ms


def run(
    *,
    dataset_path: Path,
    query_cache_path: Path,
    output_dir: Path,
    allow_paid: bool = False,
    paid_confirmation: str | None = None,
    now: datetime | None = None,
) -> tuple[dict[str, Any], Path, Path]:
    if allow_paid and paid_confirmation != PAID_CONFIRMATION:
        raise ValueError(
            f"Paid mode requires --paid-confirmation {PAID_CONFIRMATION}"
        )
    cases = load_evaluation_cases(dataset_path)
    chunk_paths = discover_chunk_files(PROJECT_ROOT / "data" / "processed")
    chunks = load_chunks(chunk_paths)
    validate_fact_derived_cases(cases, chunks=chunks, project_root=PROJECT_ROOT)

    model = os.getenv("OPENAI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    dimensions = DEFAULT_MODEL_DIMENSIONS.get(model, 1536)
    input_version = EMBEDDING_INPUT_VERSION
    blockers: list[str] = []
    inspection: CollectionInspection | None = None
    store: QdrantVectorStore | None = None
    qdrant_error: dict[str, str] | None = None
    try:
        environment_store = QdrantVectorStore.from_environment()
        store = QdrantVectorStore(
            environment_store.client,
            environment_store.collection_name,
            create_payload_indexes=False,
        )
        inspection = inspect_collection_read_only(store)
        model = inspection.embedding_model
        dimensions = inspection.dimensions
        input_version = inspection.embedding_input_version
        identity = CollectionIdentity(
            provider=inspection.provider,
            model=model,
            dimensions=dimensions,
            input_version=input_version,
        )
        store.validate_collection(identity)
        if inspection.distance != models.Distance.COSINE.value:
            blockers.append("Production Qdrant distance is not cosine")
        if not inspection.custom_read_only_adapter_compatible:
            blockers.append("Production point payload is incompatible with the read-only adapter")
    except Exception as exc:
        qdrant_error = _safe_error(exc)
        store = None
        blockers.append("Local production Qdrant collection is unavailable or incompatible")

    vectors = load_query_vector_cache(
        query_cache_path,
        model=model,
        dimensions=dimensions,
        input_version=input_version,
    )
    missing = missing_questions((case.question for case in cases), vectors)
    paid_calls_made = False
    query_embedding_latency_ms = 0.0
    query_embedding_source = "cache"
    if allow_paid:
        paid_calls_made = bool(missing)
        vectors, query_embedding_latency_ms = _prepare_paid_vectors(
            cases=cases,
            current=vectors,
            cache_path=query_cache_path,
            model=model,
            dimensions=dimensions,
            input_version=input_version,
        )
        if paid_calls_made:
            query_embedding_source = "openai_batch"
        missing = missing_questions((case.question for case in cases), vectors)
    if missing:
        blockers.append(f"{len(missing)} benchmark query vectors are not cached")

    timestamp = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    result: dict[str, Any] = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "created_at": timestamp.isoformat().replace("+00:00", "Z"),
        "status": "blocked" if blockers else "completed",
        "blockers": blockers,
        "configuration": {
            "embedding_model": model,
            "dimensions": dimensions,
            "embedding_input_version": input_version,
            "distance": "Cosine",
            "k_values": list(K_VALUES),
            "query_cache": str(query_cache_path),
            "document_reembedding": False,
            "paid_api_calls_made": paid_calls_made,
            "query_embedding": {
                "source": query_embedding_source,
                "latency_ms": query_embedding_latency_ms,
            },
            "answer_generation": {
                "executed": False,
                "latency_ms": None,
            },
        },
        "collection_inspection": asdict(inspection) if inspection else None,
        "qdrant_error": qdrant_error,
        "dataset": {
            "case_count": len(cases),
            "manual_review_required_count": sum(
                case.manual_review_required for case in cases
            ),
            "missing_query_vectors": [
                {
                    "case_id": case.case_id,
                    "question": case.question,
                    "question_sha256": question_sha256(case.question),
                }
                for case in cases
                if question_sha256(case.question) not in vectors
            ],
        },
        "benchmark": None,
    }
    if not blockers:
        assert store is not None
        configurations = RealVectorConfigurations(store, dimensions=dimensions)
        result["benchmark"] = benchmark_cases(configurations, cases, vectors)

    json_path, markdown_path = _write_outputs(result, output_dir, timestamp)
    return result, json_path, markdown_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare FinAgent and LlamaIndex using existing real vectors."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--query-cache", type=Path, default=DEFAULT_QUERY_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--allow-paid-query-embeddings", action="store_true")
    parser.add_argument("--paid-confirmation")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result, json_path, markdown_path = run(
        dataset_path=args.dataset,
        query_cache_path=args.query_cache,
        output_dir=args.output_dir,
        allow_paid=args.allow_paid_query_embeddings,
        paid_confirmation=args.paid_confirmation,
    )
    print(f"Status: {result['status']}")
    for blocker in result["blockers"]:
        print(f"BLOCKED: {blocker}")
    print(f"JSON: {json_path}")
    print(f"Report: {markdown_path}")
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
