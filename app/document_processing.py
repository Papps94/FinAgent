"""Orchestrate the existing FinAgent document pipeline without duplicating it."""

from __future__ import annotations

import hashlib
import logging
import uuid
from pathlib import Path
from typing import Callable

from app.chunking import chunk_jsonl, load_page_records
from app.document_models import DocumentStatus
from app.document_store import DocumentJobStore, StoredDocumentJob
from app.embeddings import EmbeddingProvider, OpenAIEmbeddingProvider
from app.fact_store import (
    FactVerificationStatus,
    default_facts_path,
    load_fact_records,
)
from app.indexing import index_chunks, load_chunks
from app.ingestion import ingest_pdf
from app.vector_store import QdrantVectorStore


logger = logging.getLogger(__name__)


class FactWriteLockBusyError(RuntimeError):
    """Raised so a worker can defer a job without marking it failed."""


class NoExtractableTextError(RuntimeError):
    """The PDF has no text that can be indexed without OCR."""


class NoSearchableChunksError(RuntimeError):
    """Extraction produced text, but chunking produced nothing searchable."""


EmbeddingFactory = Callable[[], EmbeddingProvider]
VectorStoreFactory = Callable[[], QdrantVectorStore]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_target(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".processing")


class DocumentProcessor:
    """Prepare searchable pages and vectors; financial validation runs separately."""

    def __init__(
        self,
        store: DocumentJobStore,
        *,
        embedding_factory: EmbeddingFactory = OpenAIEmbeddingProvider,
        vector_store_factory: VectorStoreFactory = QdrantVectorStore.from_environment,
    ) -> None:
        self.store = store
        self.embedding_factory = embedding_factory
        self.vector_store_factory = vector_store_factory

    def process(self, job: StoredDocumentJob) -> None:
        document = job.document

        self.store.set_status(document.document_id, DocumentStatus.INGESTING)
        temporary_pages = _atomic_target(job.pages_path)
        pages = ingest_pdf(
            job.raw_path,
            temporary_pages,
            document.company,
            document.reporting_year,
            document.document_type,
        )
        self.store.update_counts(document.document_id, page_count=len(pages))
        if not any(str(page.get("text") or "").strip() for page in pages):
            temporary_pages.unlink(missing_ok=True)
            raise NoExtractableTextError()
        job.pages_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_pages.replace(job.pages_path)

        self.store.set_status(document.document_id, DocumentStatus.CHUNKING)
        temporary_chunks = _atomic_target(job.chunks_path)
        chunks = chunk_jsonl(job.pages_path, temporary_chunks)
        self.store.update_counts(document.document_id, chunk_count=len(chunks))
        if not chunks:
            temporary_chunks.unlink(missing_ok=True)
            raise NoSearchableChunksError()
        temporary_chunks.replace(job.chunks_path)

        self.store.set_status(document.document_id, DocumentStatus.INDEXING)
        embedding_provider = self.embedding_factory()
        vector_store = self.vector_store_factory()
        index_chunks(load_chunks(job.chunks_path), embedding_provider, vector_store)

        self.store.complete(document.document_id)


def register_existing_reports(
    store: DocumentJobStore,
    *,
    data_root: Path = Path("data"),
) -> int:
    """Register verified legacy artifacts without running any processing stage."""
    registered = 0
    processed_root = data_root / "processed"
    raw_root = data_root / "raw"
    for pages_path in sorted(processed_root.glob("*/*/pages.jsonl")):
        chunks_path = pages_path.with_name("chunks.jsonl")
        facts_path = pages_path.with_name("facts.jsonl")
        if not chunks_path.is_file() or not facts_path.is_file():
            continue
        try:
            pages = load_page_records(pages_path)
            chunks = load_chunks(chunks_path)
            facts = load_fact_records(facts_path)
            if not chunks or not any(str(page.get("text") or "").strip() for page in pages):
                continue
            first = pages[0]
            company = str(first["company"])
            year = int(first["reporting_year"])
            document_type = str(first["document_type"])
            source_filename = str(first["source_filename"])
            company_key = pages_path.parent.parent.name
            if pages_path.parent.name != str(year):
                continue
            raw_path = raw_root / company_key / str(year) / source_filename
            if not raw_path.is_file() or not facts:
                continue
            if any(
                str(chunk["company"]).casefold() != company.casefold()
                or int(chunk["reporting_year"]) != year
                or str(chunk["source_filename"]) != source_filename
                for chunk in chunks
            ):
                continue
            if any(
                record.company.casefold() != company.casefold()
                or record.reporting_year != year
                for record in facts
            ):
                continue
            content_hash = file_sha256(raw_path)
            document_id = str(
                uuid.uuid5(uuid.NAMESPACE_URL, f"finagent://document/{content_hash}")
            )
            result, duplicate = store.create(
                document_id=document_id,
                content_sha256=content_hash,
                original_filename=source_filename,
                stored_filename=source_filename,
                company=company,
                company_key=company_key,
                reporting_year=year,
                document_type=document_type,
                raw_path=raw_path,
                pages_path=pages_path,
                chunks_path=chunks_path,
                facts_path=facts_path,
                status=DocumentStatus.COMPLETED,
                counts=(
                    len(pages),
                    len(chunks),
                    sum(
                        record.verification_status == FactVerificationStatus.VERIFIED
                        for record in facts
                    ),
                    sum(
                        record.verification_status
                        == FactVerificationStatus.REVIEW_REQUIRED
                        for record in facts
                    ),
                ),
            )
            if not duplicate and result.document.status == DocumentStatus.COMPLETED:
                registered += 1
        except (OSError, ValueError, KeyError):
            logger.warning(
                "Skipped legacy document registration (%s)", pages_path.as_posix()
            )
    return registered


def facts_path_for(company: str, reporting_year: int, data_root: Path) -> Path:
    relative = default_facts_path(company, reporting_year).relative_to("data")
    return data_root / relative
