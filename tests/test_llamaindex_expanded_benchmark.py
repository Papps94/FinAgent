from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from experiments.llamaindex.complete_rag import PaidOperationApprovalRequired
from experiments.llamaindex.expanded_benchmark import (
    DEFAULT_DATASET,
    assess_answer,
    load_cases,
    run,
    validate_source_evidence,
)


def test_expanded_dataset_covers_companies_and_categories() -> None:
    cases = load_cases()

    assert {case.company for case in cases} == {"Airbus", "Safran", "Vinci"}
    assert {
        "financial_figure",
        "year_over_year",
        "ifrs_vs_adjusted",
        "parent_attribution",
        "insufficient_evidence",
    }.issubset({case.category for case in cases})
    assert all(case.company.casefold() in case.question.casefold() for case in cases)


def test_vinci_total_revenue_references_are_correct_and_distinct() -> None:
    cases = {case.case_id: case for case in load_cases()}

    annual = cases["vinci_total_revenue_2025"].reference
    yoy = cases["vinci_total_revenue_yoy_2025"].reference
    distinction = cases["vinci_revenue_excluding_concession_2025"].reference

    assert annual["expected_values"] == ["75372"]
    assert yoy["expected_values"] == ["75372", "72459"]
    assert annual["evidence"][0]["quote"] == "Total revenue 75,372 72,459"
    assert distinction["expected_values"] == ["74599", "75372"]
    assert "Revenue (*) 74,599 71,623" in distinction["evidence"][0]["quote"]


def test_all_supported_references_are_contiguous_in_canonical_chunks() -> None:
    result = validate_source_evidence(load_cases())

    assert result["case_count"] == 13
    assert result["evidence_quotes_checked"] == 11


def test_answer_screening_requires_expected_value_and_expected_citation() -> None:
    case = next(case for case in load_cases() if case.case_id == "vinci_total_revenue_2025")
    sources = [
        {
            "source_id": "S1",
            "chunk_id": case.reference["relevant_chunk_ids"][0],
        }
    ]

    supported = assess_answer("VINCI Total revenue was EUR 75,372 million [S1].", sources, case)
    unsupported = assess_answer("VINCI Total revenue was EUR 75,372 million.", sources, case)

    assert supported["automatic_screen_pass"] is True
    assert supported["factual_correctness"] == "requires_manual_review"
    assert unsupported["automatic_screen_pass"] is False


def test_insufficient_case_requires_explicit_insufficiency() -> None:
    case = next(
        case for case in load_cases() if case.case_id == "vinci_adjusted_ebitda_insufficient"
    )

    result = assess_answer(
        "The supplied evidence is insufficient to determine VINCI adjusted EBITDA.",
        [],
        case,
    )

    assert result["automatic_screen_pass"] is True
    assert result["states_insufficient_evidence"] is True


def test_default_run_is_paid_gated_and_does_not_modify_production_data(tmp_path: Path) -> None:
    protected = sorted(Path("data/processed").rglob("*.jsonl"))
    before = {
        path: (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
        for path in protected
    }

    with pytest.raises(PaidOperationApprovalRequired):
        run(dataset_path=DEFAULT_DATASET, output_dir=tmp_path)

    after = {
        path: (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
        for path in protected
    }
    assert after == before
