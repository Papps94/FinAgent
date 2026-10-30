from __future__ import annotations

import pytest

from experiments.llamaindex.compare_complete_rag import (
    CASES,
    _read_verified_references,
    _reference_for,
    _reference_value_coverage,
    _retrieval_assessment,
    run_comparison,
)
from experiments.llamaindex.complete_rag import PaidOperationApprovalRequired


def test_comparison_is_paid_gated_before_readiness() -> None:
    with pytest.raises(PaidOperationApprovalRequired):
        run_comparison(top_k=5, allow_paid=False, confirmation=None)


def test_cases_use_existing_verified_vinci_references() -> None:
    references = _read_verified_references()

    resolved = [_reference_for(case, references) for case in CASES]

    assert len(resolved) == 5
    assert all(
        item["status"] in {"verified_fact_evidence", "reviewed_statement_evidence"}
        for item in resolved
    )
    assert all(item["expected_values"] for item in resolved)
    assert all(item["page_numbers"] for item in resolved)
    assert len(resolved[-1]["expected_values"]) == 2


def test_total_revenue_uses_total_revenue_row_not_revenue_fact() -> None:
    references = _read_verified_references()
    total_revenue_cases = [case for case in CASES if case.concept == "total_revenue"]

    resolved = [_reference_for(case, references) for case in total_revenue_cases]

    assert resolved[0]["expected_values"] == ["75372"]
    assert resolved[1]["expected_values"] == ["75372", "72459"]
    assert all(item["evidence_text"] == "Total revenue 75,372 72,459" for item in resolved)
    assert all("74,599" not in item["evidence_text"] for item in resolved)


def test_every_vinci_comparison_question_names_vinci() -> None:
    assert all("VINCI" in case.question for case in CASES)


def test_answer_value_coverage_is_not_presented_as_correctness() -> None:
    result = _reference_value_coverage(
        "Revenue increased from EUR 71,623 million to EUR 74,599 million.",
        ["74599", "71623"],
    )

    assert result["all_reference_values_present"] is True
    assert "screening" in result["interpretation"]
    assert "manual review" in result["interpretation"]
    assert "correctness" in result["interpretation"]


def test_retrieval_quality_uses_page_overlap_not_similarity() -> None:
    result = _retrieval_assessment([[1, 2], [5]], [2, 3])

    assert result["reference_page_overlap"] == [2]
    assert result["has_reference_page_overlap"] is True
    assert "similarity" in result["interpretation"]
