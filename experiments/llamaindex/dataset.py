"""Validation for fact-derived retrieval judgments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from .models import EvaluationCase


def _safe_project_path(project_root: Path, relative_path: str) -> Path:
    root = project_root.resolve()
    resolved = (root / relative_path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Ground-truth path leaves the project: {relative_path}") from exc
    return resolved


def _find_verified_fact(path: Path, fact_id: str) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            fact = record.get("fact", {})
            if fact.get("fact_id") == fact_id:
                if str(record.get("verification_status", "")).casefold() != "verified":
                    raise ValueError(f"Fact {fact_id} is not VERIFIED")
                return record
    raise ValueError(f"Verified fact not found: {fact_id} in {path}")


def validate_fact_derived_cases(
    cases: Iterable[EvaluationCase],
    *,
    chunks: Iterable[dict[str, Any]],
    project_root: Path,
) -> None:
    """Prove every reference is present in a persisted VERIFIED fact and chunk."""

    chunks_by_id = {str(chunk["chunk_id"]): chunk for chunk in chunks}
    for case in cases:
        fact_path = _safe_project_path(
            project_root, case.ground_truth["fact_record_path"]
        )
        record = _find_verified_fact(fact_path, case.ground_truth["fact_id"])
        fact_chunk_ids = {
            str(item["chunk_id"]) for item in record["fact"].get("provenance", [])
        }
        expected_ids = set(case.relevant_chunk_ids)
        if not expected_ids or not expected_ids.issubset(fact_chunk_ids):
            raise ValueError(
                f"Case {case.case_id} references chunks not supported by its verified fact"
            )
        for chunk_id in expected_ids:
            chunk = chunks_by_id.get(chunk_id)
            if chunk is None:
                raise ValueError(f"Case {case.case_id} references missing chunk {chunk_id}")
            expected = case.expected_provenance.get(chunk_id)
            if not expected or any(chunk.get(key) != value for key, value in expected.items()):
                raise ValueError(
                    f"Case {case.case_id} has provenance inconsistent with {chunk_id}"
                )

