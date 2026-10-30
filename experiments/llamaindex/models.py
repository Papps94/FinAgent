"""Small, framework-independent data models for the experiment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class EvaluationCase:
    """One retrieval judgment derived from an existing verified fact."""

    case_id: str
    question: str
    filters: dict[str, str | int]
    relevant_chunk_ids: tuple[str, ...]
    expected_provenance: dict[str, dict[str, Any]]
    ground_truth: dict[str, str]
    manual_review_required: bool
    review_note: str

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "EvaluationCase":
        return cls(
            case_id=str(value["case_id"]),
            question=str(value["question"]),
            filters=dict(value.get("filters", {})),
            relevant_chunk_ids=tuple(value["relevant_chunk_ids"]),
            expected_provenance=dict(value["expected_provenance"]),
            ground_truth=dict(value["ground_truth"]),
            manual_review_required=bool(value["manual_review_required"]),
            review_note=str(value["review_note"]),
        )

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["relevant_chunk_ids"] = list(self.relevant_chunk_ids)
        return value


@dataclass(frozen=True)
class RetrievalHit:
    """Stable representation of one LlamaIndex retrieval result."""

    chunk_id: str
    similarity_score: float | None
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

