"""Document-search tool backed by the existing semantic retrieval pipeline."""

from collections.abc import Callable

from app.embeddings import EmbeddingProvider, OpenAIEmbeddingProvider
from app.retrieval import RetrievalResult, retrieve_chunks
from app.vector_store import QdrantVectorStore


Retriever = Callable[..., list[RetrievalResult]]


def search_reports(
    query: str,
    company: str | None = None,
    reporting_year: int | None = None,
    top_k: int = 5,
    *,
    provider: EmbeddingProvider | None = None,
    store: QdrantVectorStore | None = None,
    retriever: Retriever = retrieve_chunks,
) -> list[RetrievalResult]:
    """Search indexed reports, creating external clients only when executed."""
    if not query.strip():
        raise ValueError("query must not be empty")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 10:
        raise ValueError("top_k must be an integer between 1 and 10")

    configured_provider = provider or OpenAIEmbeddingProvider()
    configured_store = store or QdrantVectorStore.from_environment()
    return retriever(
        query,
        configured_provider,
        configured_store,
        top_k=top_k,
        company=company,
        reporting_year=reporting_year,
    )
