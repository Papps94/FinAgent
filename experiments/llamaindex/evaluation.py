"""Transparent retrieval metrics for the offline experiment."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import fmean
from typing import Any, Iterable

from .models import EvaluationCase, RetrievalHit
from .retriever import OfflineLlamaIndexRetriever


REQUIRED_PROVENANCE_FIELDS = {
    "chunk_id",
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


def load_evaluation_cases(path: Path) -> list[EvaluationCase]:
    cases: list[EvaluationCase] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                cases.append(EvaluationCase.from_dict(json.loads(line)))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid evaluation case at {path}:{line_number}") from exc
    if not cases:
        raise ValueError(f"No evaluation cases found in {path}")
    return cases


def hit_at_k(hits: Iterable[RetrievalHit], relevant_ids: set[str]) -> float:
    return float(any(hit.chunk_id in relevant_ids for hit in hits))


def recall_at_k(hits: Iterable[RetrievalHit], relevant_ids: set[str]) -> float:
    if not relevant_ids:
        raise ValueError("At least one relevant chunk ID is required")
    retrieved = {hit.chunk_id for hit in hits}
    return len(retrieved.intersection(relevant_ids)) / len(relevant_ids)


def reciprocal_rank(hits: Iterable[RetrievalHit], relevant_ids: set[str]) -> float:
    for rank, hit in enumerate(hits, start=1):
        if hit.chunk_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def metadata_filter_correctness(
    hits: list[RetrievalHit], filters: dict[str, str | int]
) -> float:
    if not filters:
        return 1.0
    if not hits:
        return 0.0
    correct = sum(
        all(hit.metadata.get(key) == value for key, value in filters.items())
        for hit in hits
    )
    return correct / len(hits)


def _has_valid_provenance(hit: RetrievalHit) -> bool:
    metadata = hit.metadata
    if REQUIRED_PROVENANCE_FIELDS.difference(metadata):
        return False
    pages = metadata.get("page_numbers")
    if not isinstance(pages, list) or not pages or not all(isinstance(page, int) for page in pages):
        return False
    return (
        metadata.get("chunk_id") == hit.chunk_id
        and isinstance(metadata.get("section_path"), list)
        and isinstance(metadata.get("source_spans"), list)
        and metadata.get("page_start") == min(pages)
        and metadata.get("page_end") == max(pages)
    )


def provenance_correctness(hits: list[RetrievalHit]) -> float:
    if not hits:
        return 0.0
    return sum(_has_valid_provenance(hit) for hit in hits) / len(hits)


def expected_provenance_correctness(
    hits: list[RetrievalHit], case: EvaluationCase
) -> float:
    """Check retrieved relevant nodes against the fact-derived expectations."""

    expected_hits = [hit for hit in hits if hit.chunk_id in case.relevant_chunk_ids]
    if not expected_hits:
        return 0.0
    checks: list[bool] = []
    for hit in expected_hits:
        expected = case.expected_provenance.get(hit.chunk_id, {})
        checks.append(
            bool(expected)
            and all(hit.metadata.get(key) == value for key, value in expected.items())
        )
    return sum(checks) / len(checks)


def evaluate_cases(
    retriever: OfflineLlamaIndexRetriever,
    cases: Iterable[EvaluationCase],
    *,
    top_k: int,
) -> dict[str, Any]:
    case_results: list[dict[str, Any]] = []
    for case in cases:
        hits = retriever.retrieve(case.question, top_k=top_k, filters=case.filters)
        relevant_ids = set(case.relevant_chunk_ids)
        metrics = {
            "hit_at_k": hit_at_k(hits, relevant_ids),
            "recall_at_k": recall_at_k(hits, relevant_ids),
            "reciprocal_rank": reciprocal_rank(hits, relevant_ids),
            "metadata_filter_correctness": metadata_filter_correctness(hits, case.filters),
            "provenance_correctness": provenance_correctness(hits),
            "expected_provenance_correctness": expected_provenance_correctness(hits, case),
        }
        case_results.append(
            {
                "case": case.to_dict(),
                "metrics": metrics,
                "retrieved": [hit.to_dict() for hit in hits],
            }
        )

    if not case_results:
        raise ValueError("At least one evaluation case is required")
    metric_names = case_results[0]["metrics"]
    aggregate = {
        name: fmean(result["metrics"][name] for result in case_results)
        for name in metric_names
    }
    return {"aggregate": aggregate, "cases": case_results}

