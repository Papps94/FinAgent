"""Offline citation evaluation cases; snippets are synthetic financial fixtures."""

import pytest

from app.answer_evidence import answer_is_supported
from app.models import AnswerSource


def source(source_id: str, company: str, year: int, text: str) -> AnswerSource:
    return AnswerSource(
        source_id=source_id, chunk_id=f"chunk-{source_id}", company=company,
        reporting_year=year, document_type="Annual report",
        source_filename=f"{company.lower()}.pdf", page_numbers=[42],
        section_path=["Consolidated income statement"], content_type="table",
        similarity_score=0.9, evidence_text=text,
    )


@pytest.mark.parametrize(("answer", "sources", "expected"), [
    ("Airbus revenue was EUR 73,420 million in 2025 [S1].",
     [source("S1", "Airbus", 2025, "Revenue 73,420")], True),
    ("Airbus revenue was EUR 74,420 million in 2025 [S1].",
     [source("S1", "Airbus", 2025, "Revenue 73,420")], False),
    ("Airbus net income was EUR 73,420 million in 2025 [S1].",
     [source("S1", "Airbus", 2025, "Revenue 73,420")], False),
    ("Airbus total revenue was EUR 73,420 million in 2025 [S1].",
     [source("S1", "Airbus", 2025, "Revenue 73,420")], False),
    ("Safran revenue was EUR 73,420 million in 2025 [S1].",
     [source("S1", "Airbus", 2025, "Revenue 73,420")], False),
    ("Airbus revenue was EUR 73,420 million in 2024 [S1].",
     [source("S1", "Airbus", 2025, "Revenue 73,420")], False),
    ("Airbus revenue was 90 million in 2025 [S1].",
     [source("S1", "Airbus", 2025, "Revenue 90 (2024)")], False),
    ("Airbus revenue was EUR 73,420 million in 2025 [S1].",
     [source("S1", "Airbus", 2025, "Revenue 73,420"),
      source("S2", "Airbus", 2025, "Revenue 74,420")], True),
    ("Airbus revenue was EUR 73,420 million in 2025 [S1][S2].",
     [source("S1", "Airbus", 2025, "Revenue 73,420"),
      source("S2", "Airbus", 2025, "Revenue 74,420")], False),
    ("Airbus revenue was EUR 73,420 million in 2025.",
     [source("S1", "Airbus", 2025, "Revenue 73,420")], False),
    ("Airbus revenue was 73,420 million [S1]. Safran revenue was 30,000 million [S2].",
     [source("S1", "Airbus", 2025, "Revenue 73,420"),
      source("S2", "Safran", 2025, "Revenue 30,000")], True),
    ("Airbus operating margin was 20% [S1].",
     [source("S1", "Airbus", 2025, "Operating profit 20")], False),
    ("Airbus net income was 100 million [S1].",
     [source("S1", "Airbus", 2025, "Net income 20; Equity 100")], False),
    ("Airbus revenue was 100 million in 2025 [S1].",
     [source("S1", "Airbus", 2025, "Revenue 100 90")], False),
    ("Airbus revenue was 100 million in 2025 [S1].",
     [source("S1", "Airbus", 2025, "EUR million 2024 2025\nRevenue 90 100")], True),
    ("Airbus revenue was 90 million in 2025 [S1].",
     [source("S1", "Airbus", 2025, "EUR million 2024 2025\nRevenue 90 100")], False),
])
def test_report_claims_require_matching_cited_evidence(answer, sources, expected) -> None:
    assert answer_is_supported(answer, sources, []) is expected


def test_deterministic_ratio_must_be_available_and_linked_to_its_input_sources() -> None:
    sources = [source("S1", "Airbus", 2025, "Net income 20"),
               source("S2", "Airbus", 2025, "Equity 100")]
    available = {"metric_name": "roe", "status": "available", "value": "20.0",
                 "unit": "%", "source_ids": ["S1", "S2"]}
    assert answer_is_supported("Airbus ROE was 20.0% [S1][S2].", sources,
                               [available])
    assert not answer_is_supported("Airbus ROE was 25.0% [S1][S2].", sources,
                                   [available])
    assert not answer_is_supported("Airbus ROE was 20.0% [S1][S2].", sources,
                                   [{**available, "status": "unavailable"}])


def test_no_current_evidence_rejects_report_figures_but_allows_hypotheticals() -> None:
    assert not answer_is_supported("The reported ROE was 20%.", [], [],
                                   "What was Airbus ROE in 2025?")
    assert answer_is_supported("If net income is 20 and equity is 100, ROE is 20%.",
                               [], [], "If income is 20 and equity is 100, what is ROE?")


def test_explicit_insufficiency_needs_no_decorative_citation() -> None:
    sources = [source("S1", "Airbus", 2025, "Revenue 73,420")]
    assert answer_is_supported("I cannot verify the requested profit figure from the available evidence.",
                               sources, [])
    assert not answer_is_supported("The profit was 42 million.", sources, [])


def test_markdown_year_heading_does_not_need_its_own_citation() -> None:
    sources = [source("S1", "Airbus", 2025, "Revenue 73,420")]
    answer = "## Airbus FY2025\nRevenue was EUR 73,420 million [S1]."
    assert answer_is_supported(answer, sources, [])


def test_directional_financial_claim_requires_directional_evidence() -> None:
    sources = [source("S1", "Airbus", 2024, "Revenue 90"),
               source("S2", "Airbus", 2025, "Revenue 100")]
    assert not answer_is_supported("Airbus revenue increased [S1][S2].", sources, [])
    change = {"concept": "revenue", "status": "available",
              "absolute_change": "10", "source_ids": ["S1", "S2"]}
    assert answer_is_supported("Airbus revenue increased [S1][S2].", sources,
                               [{"changes": [change]}])
    assert not answer_is_supported("Airbus revenue decreased [S1][S2].", sources,
                                   [{"changes": [change]}])
