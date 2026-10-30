"""Versioned cache for real benchmark-question embeddings."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


QUERY_VECTOR_SCHEMA_VERSION = "finagent-query-vector-v1"


def question_sha256(question: str) -> str:
    return hashlib.sha256(question.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CachedQueryVector:
    question_sha256: str
    embedding_model: str
    dimensions: int
    embedding_input_version: str
    vector: tuple[float, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": QUERY_VECTOR_SCHEMA_VERSION,
            "question_sha256": self.question_sha256,
            "embedding_model": self.embedding_model,
            "dimensions": self.dimensions,
            "embedding_input_version": self.embedding_input_version,
            "vector": list(self.vector),
        }


def load_query_vector_cache(
    path: Path,
    *,
    model: str,
    dimensions: int,
    input_version: str,
) -> dict[str, list[float]]:
    if not path.exists():
        return {}
    vectors: dict[str, list[float]] = {}
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if value.get("schema_version") != QUERY_VECTOR_SCHEMA_VERSION:
                continue
            if (
                value.get("embedding_model") != model
                or value.get("dimensions") != dimensions
                or value.get("embedding_input_version") != input_version
            ):
                continue
            vector = [float(item) for item in value.get("vector", [])]
            if len(vector) != dimensions:
                raise ValueError(
                    f"Invalid query-vector dimensions at {path}:{line_number}"
                )
            digest = str(value["question_sha256"])
            if digest in vectors and vectors[digest] != vector:
                raise ValueError(f"Conflicting cached vector for {digest}")
            vectors[digest] = vector
    return vectors


def missing_questions(
    questions: Iterable[str], vectors: dict[str, list[float]]
) -> list[str]:
    return [question for question in questions if question_sha256(question) not in vectors]


def write_query_vector_cache(
    path: Path,
    records: Sequence[CachedQueryVector],
) -> None:
    """Atomically write a complete cache; intended only for explicit paid mode."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for record in sorted(records, key=lambda item: item.question_sha256):
                handle.write(json.dumps(record.to_dict(), separators=(",", ":")))
                handle.write("\n")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()

