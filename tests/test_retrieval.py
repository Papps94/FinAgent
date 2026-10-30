"""Tests for semantic retrieval using fake vectors and in-memory Qdrant."""

import pytest
from qdrant_client import QdrantClient

from app.indexing import index_chunks
from app.retrieval import RetrievalResult, rerank_results, retrieve_chunks
from app.vector_store import CollectionNotFoundError, QdrantVectorStore


class SemanticFakeProvider:
    provider_name = "fake"
    model_name = "fake-model"
    dimensions = 3

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_texts(self, texts):
        values = list(texts)
        self.calls.append(values)
        vectors = []
        for text in values:
            lowered = text.lower()
            if "revenue" in lowered:
                vectors.append([1.0, 0.0, 0.0])
            elif "debt" in lowered:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return vectors


def chunk(
    chunk_id: str,
    company: str,
    text: str,
    page_number: int,
    *,
    reporting_year: int = 2025,
) -> dict:
    return {
        "chunk_id": chunk_id,
        "company": company,
        "reporting_year": reporting_year,
        "document_type": "FY financial report",
        "source_filename": f"{company.lower()}-report.pdf",
        "chunk_index": page_number,
        "page_start": page_number,
        "page_end": page_number,
        "page_numbers": [page_number],
        "section_path": ["Financial statements", "Revenue"],
        "content_type": "narrative",
        "token_count": 8,
        "source_spans": [
            {"page_number": page_number, "line_start": 1, "line_end": 2}
        ],
        "text": text,
    }


def memory_store() -> QdrantVectorStore:
    return QdrantVectorStore(
        QdrantClient(":memory:"),
        "chunks",
        create_payload_indexes=False,
    )


def test_retrieval_returns_ranked_chunks_with_provenance_and_filters() -> None:
    provider = SemanticFakeProvider()
    store = memory_store()
    chunks = [
        chunk("airbus-revenue", "Airbus", "Revenue increased strongly.", 24),
        chunk("airbus-debt", "Airbus", "Debt decreased.", 35),
        chunk("safran-revenue", "Safran", "Revenue also increased.", 12),
    ]
    index_chunks(chunks, provider, store)
    provider.calls.clear()

    results = retrieve_chunks(
        "What happened to revenue?",
        provider,
        store,
        top_k=5,
        company="Airbus",
        reporting_year=2025,
    )

    assert provider.calls == [["What happened to revenue?"]]
    assert [result.chunk_id for result in results] == [
        "airbus-revenue",
        "airbus-debt",
    ]
    assert results[0].score > results[1].score
    assert results[0].company == "Airbus"
    assert results[0].reporting_year == 2025
    assert results[0].document_type == "FY financial report"
    assert results[0].page_numbers == [24]
    assert results[0].section_path[-1] == "Revenue"
    assert results[0].source_spans[0]["page_number"] == 24
    assert results[0].text == "Revenue increased strongly."


def test_retrieval_validates_question_and_top_k_before_embedding() -> None:
    provider = SemanticFakeProvider()
    store = memory_store()

    with pytest.raises(ValueError):
        retrieve_chunks("", provider, store)
    with pytest.raises(ValueError):
        retrieve_chunks("Revenue?", provider, store, top_k=0)

    assert provider.calls == []


def test_retrieval_requires_an_existing_compatible_collection() -> None:
    provider = SemanticFakeProvider()
    store = memory_store()

    with pytest.raises(CollectionNotFoundError):
        retrieve_chunks("Revenue?", provider, store)

    assert provider.calls == []


@pytest.mark.parametrize(
    ("company", "reporting_year", "expected_chunk_id"),
    [
        ("Airbus", 2024, "airbus-2024-revenue"),
        ("Airbus", 2025, "airbus-2025-revenue"),
        ("Safran", 2025, "safran-2025-revenue"),
    ],
)
def test_retrieval_filters_multiple_companies_and_years(
    company: str,
    reporting_year: int,
    expected_chunk_id: str,
) -> None:
    provider = SemanticFakeProvider()
    store = memory_store()
    index_chunks(
        [
            chunk(
                "airbus-2024-revenue",
                "Airbus",
                "Revenue in 2024.",
                10,
                reporting_year=2024,
            ),
            chunk(
                "airbus-2025-revenue",
                "Airbus",
                "Revenue in 2025.",
                11,
            ),
            chunk(
                "safran-2025-revenue",
                "Safran",
                "Revenue in 2025.",
                12,
            ),
        ],
        provider,
        store,
    )
    provider.calls.clear()

    results = retrieve_chunks(
        "Revenue?",
        provider,
        store,
        company=company,
        reporting_year=reporting_year,
    )

    assert [item.chunk_id for item in results] == [expected_chunk_id]


def retrieval_result(
    chunk_id: str,
    score: float,
    section_path: list[str],
    text: str,
) -> RetrievalResult:
    return RetrievalResult(
        score=score,
        chunk_id=chunk_id,
        company="Safran",
        reporting_year=2025,
        document_type="Universal registration document",
        page_start=201,
        page_end=202,
        page_numbers=[201, 202],
        section_path=section_path,
        content_type="table",
        source_filename="safran-2025.pdf",
        source_spans=[],
        text=text,
    )


def test_reranking_prefers_consolidated_owners_profit_for_net_income_query() -> None:
    target = retrieval_result(
        "consolidated-owners-profit",
        0.59,
        ["GROUP CONSOLIDATED FINANCIAL STATEMENTS", "Income statement"],
        "Revenue 31,189. Profit for the period 7,182. Attributable to owners of the parent 7,177.",
    )
    parent_company = retrieval_result(
        "parent-company-net-income",
        0.70,
        ["COMMENTS ON THE PARENT COMPANY FINANCIAL STATEMENTS"],
        "Parent company net income was 4,500.",
    )
    adjusted = retrieval_result(
        "adjusted-recurring-income",
        0.68,
        ["ADJUSTED KEY FIGURES"],
        "Adjusted recurring operating income was 5,200.",
    )

    ranked = rerank_results(
        "Safran 2025 IFRS consolidated net income attributable to owners of the parent",
        [parent_company, adjusted, target],
    )

    assert ranked[0].chunk_id == "consolidated-owners-profit"
    assert ranked[0].score == 0.59
