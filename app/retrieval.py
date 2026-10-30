"""Semantic retrieval from the FinAgent Qdrant collection."""

import argparse
import re
from dataclasses import dataclass
from typing import Any

from app.embeddings import EmbeddingProvider, OpenAIEmbeddingProvider
from app.indexing import collection_identity, normalized_key
from app.vector_store import QdrantVectorStore, SearchFilters


@dataclass(frozen=True)
class RetrievalResult:
    score: float
    chunk_id: str
    company: str
    reporting_year: int
    document_type: str
    page_start: int
    page_end: int
    page_numbers: list[int]
    section_path: list[str]
    content_type: str
    source_filename: str
    source_spans: list[dict[str, int]]
    text: str


_WORD_PATTERN = re.compile(r"[a-z0-9]+")
_STOP_WORDS = {
    "a",
    "an",
    "and",
    "compare",
    "for",
    "in",
    "of",
    "the",
    "to",
    "was",
    "what",
    "with",
}


def _tokens(value: str) -> set[str]:
    return {
        token
        for token in _WORD_PATTERN.findall(value.casefold())
        if token not in _STOP_WORDS
    }


def _ranking_score(question: str, result: RetrievalResult) -> float:
    """Blend cosine similarity with deterministic financial-text evidence."""
    query = question.casefold()
    document = " ".join(
        (
            result.company,
            str(result.reporting_year),
            " ".join(result.section_path),
            result.text,
        )
    ).casefold()
    query_tokens = _tokens(query)
    document_tokens = _tokens(document)
    coverage = (
        len(query_tokens & document_tokens) / len(query_tokens)
        if query_tokens
        else 0.0
    )
    score = result.score + 0.18 * coverage

    requests_consolidated = "consolidated" in query_tokens
    is_consolidated = "consolidated" in document or "group financial statements" in document
    is_parent_company = "parent company" in document or "company financial statements" in document
    is_adjusted = "adjusted" in document

    if requests_consolidated:
        if is_consolidated:
            score += 0.14
        if is_parent_company and not is_consolidated:
            score -= 0.14

    if "adjusted" in query_tokens:
        if is_adjusted:
            score += 0.10
    elif is_adjusted:
        score -= 0.06

    requests_net_income = "net income" in query
    has_owners_profit = (
        "owners of the parent" in document
        and ("profit" in document_tokens or "income" in document_tokens)
    )
    if requests_net_income:
        if "net income" in document:
            score += 0.10
        if has_owners_profit:
            score += 0.16
        if "recurring operating income" in document and not has_owners_profit:
            score -= 0.12

    if "owners of the parent" in query and "owners of the parent" in document:
        score += 0.08

    if "margin" in query_tokens:
        if "revenue" in document_tokens and (
            "profit" in document_tokens or "operating" in document_tokens
        ):
            score += 0.05

    return score


def rerank_results(
    question: str,
    results: list[RetrievalResult],
) -> list[RetrievalResult]:
    """Rerank a bounded semantic candidate set without changing source scores."""
    return sorted(
        results,
        key=lambda result: (-_ranking_score(question, result), result.chunk_id),
    )


def retrieve_chunks(
    question: str,
    provider: EmbeddingProvider,
    store: QdrantVectorStore,
    *,
    top_k: int = 5,
    company: str | None = None,
    reporting_year: int | None = None,
    document_type: str | None = None,
    document_id: str | None = None,
) -> list[RetrievalResult]:
    """Embed a question and return the highest-scoring sourced chunks."""
    if not question.strip():
        raise ValueError("question must not be empty")
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    store.validate_collection(collection_identity(provider))
    query_vectors = provider.embed_texts([question])
    if len(query_vectors) != 1 or len(query_vectors[0]) != provider.dimensions:
        raise ValueError("The embedding provider returned an invalid query vector")

    filters = SearchFilters(
        company_key=normalized_key(company) if company else None,
        reporting_year=reporting_year,
        document_type_key=normalized_key(document_type) if document_type else None,
        document_id=document_id,
    )
    candidate_limit = top_k if top_k > 10 else min(max(top_k * 6, 30), 60)
    points = store.search(query_vectors[0], limit=candidate_limit, filters=filters)
    candidates = [
        _result_from_point(point.score, dict(point.payload or {})) for point in points
    ]
    return rerank_results(question, candidates)[:top_k]


def _required(payload: dict[str, Any], name: str) -> Any:
    if name not in payload:
        raise ValueError(f"Qdrant result is missing payload field: {name}")
    return payload[name]


def _result_from_point(score: float, payload: dict[str, Any]) -> RetrievalResult:
    return RetrievalResult(
        score=float(score),
        chunk_id=str(_required(payload, "chunk_id")),
        company=str(_required(payload, "company")),
        reporting_year=int(_required(payload, "reporting_year")),
        document_type=str(_required(payload, "document_type")),
        page_start=int(_required(payload, "page_start")),
        page_end=int(_required(payload, "page_end")),
        page_numbers=list(_required(payload, "page_numbers")),
        section_path=list(_required(payload, "section_path")),
        content_type=str(_required(payload, "content_type")),
        source_filename=str(_required(payload, "source_filename")),
        source_spans=list(_required(payload, "source_spans")),
        text=str(_required(payload, "text")),
    )


def _pages_label(result: RetrievalResult) -> str:
    if result.page_start == result.page_end:
        return str(result.page_start)
    return f"{result.page_start}-{result.page_end}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Retrieve the most relevant FinAgent chunks from Qdrant."
    )
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--company")
    parser.add_argument("--year", type=int)
    parser.add_argument("--document-type")
    args = parser.parse_args()

    results = retrieve_chunks(
        args.question,
        OpenAIEmbeddingProvider(),
        QdrantVectorStore.from_environment(),
        top_k=args.top_k,
        company=args.company,
        reporting_year=args.year,
        document_type=args.document_type,
    )
    for rank, result in enumerate(results, start=1):
        section = " > ".join(result.section_path) or "(no section)"
        print(f"{rank}. score={result.score:.4f}")
        print(f"   chunk_id: {result.chunk_id}")
        print(
            f"   document: {result.company} {result.reporting_year} — "
            f"{result.document_type}"
        )
        print(f"   source: {result.source_filename}")
        print(f"   pages: { _pages_label(result) }")
        print(f"   section: {section}")
        print(f"   content_type: {result.content_type}")
        print()
        print(result.text)
        print()


if __name__ == "__main__":
    main()
