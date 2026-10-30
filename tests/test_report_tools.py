"""Tests for report search with fake embeddings and in-memory Qdrant."""

import pytest
from qdrant_client import QdrantClient

from app.indexing import index_chunks
from app.report_tools import search_reports
from app.vector_store import QdrantVectorStore


class FakeEmbeddingProvider:
    provider_name = "fake"
    model_name = "fake-model"
    dimensions = 3

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_texts(self, texts):
        values = list(texts)
        self.calls.append(values)
        return [
            [1.0, 0.0, 0.0]
            if "revenue" in text.lower()
            else [0.0, 1.0, 0.0]
            for text in values
        ]


def chunk(chunk_id: str, company: str, year: int, text: str) -> dict:
    return {
        "chunk_id": chunk_id,
        "company": company,
        "reporting_year": year,
        "document_type": "FY financial report",
        "source_filename": f"{company.lower()}-{year}.pdf",
        "chunk_index": 0,
        "page_start": 10,
        "page_end": 10,
        "page_numbers": [10],
        "section_path": ["Revenue"],
        "content_type": "narrative",
        "token_count": 5,
        "source_spans": [{"page_number": 10, "line_start": 1, "line_end": 2}],
        "text": text,
    }


def memory_store() -> QdrantVectorStore:
    return QdrantVectorStore(
        QdrantClient(":memory:"), "report_tools", create_payload_indexes=False
    )


def test_search_reports_reuses_retrieval_and_applies_filters() -> None:
    provider = FakeEmbeddingProvider()
    store = memory_store()
    index_chunks(
        [
            chunk("airbus-2025", "Airbus", 2025, "Revenue increased."),
            chunk("safran-2025", "Safran", 2025, "Revenue increased."),
            chunk("airbus-2024", "Airbus", 2024, "Revenue increased."),
        ],
        provider,
        store,
    )
    provider.calls.clear()

    results = search_reports(
        "revenue",
        company="Airbus",
        reporting_year=2025,
        top_k=5,
        provider=provider,
        store=store,
    )

    assert provider.calls == [["revenue"]]
    assert [result.chunk_id for result in results] == ["airbus-2025"]


@pytest.mark.parametrize("query,top_k", [("", 5), ("revenue", 0), ("revenue", 11)])
def test_search_reports_validates_inputs_before_external_work(query, top_k) -> None:
    provider = FakeEmbeddingProvider()
    with pytest.raises(ValueError):
        search_reports(query, top_k=top_k, provider=provider, store=object())
    assert provider.calls == []
