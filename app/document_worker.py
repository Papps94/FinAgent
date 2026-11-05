"""Restart-safe background worker and upload registration for documents."""

from __future__ import annotations

import logging
import os
import re
import threading
import uuid
from pathlib import Path

from app.document_models import DocumentJob, DocumentStatus, DocumentUploadResponse
from app.document_processing import (
    DocumentProcessor,
    FactWriteLockBusyError,
    NoExtractableTextError,
    NoSearchableChunksError,
    facts_path_for,
    register_existing_reports,
)
from app.document_store import (
    DocumentJobStore,
    DuplicateMetadataConflictError,
)
from app.fact_repository import company_id_for_name


logger = logging.getLogger(__name__)
DEFAULT_JOB_DATABASE = Path("data/state/document_jobs.sqlite3")
DEFAULT_MAX_ATTEMPTS = 3


def _safe_filename(filename: str, content_hash: str) -> str:
    original = Path(filename).name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(original).stem).strip("-._")
    stem = stem[:100] or "report"
    return f"{stem}-{content_hash[:12]}.pdf"


class DocumentManager:
    """Own document registration and one bounded local processing worker."""

    def __init__(
        self,
        store: DocumentJobStore,
        *,
        data_root: Path = Path("data"),
        processor: DocumentProcessor | None = None,
        poll_seconds: float = 0.5,
        bootstrap_existing: bool = True,
    ) -> None:
        self.store = store
        self.data_root = data_root
        self.processor = processor or DocumentProcessor(store)
        self.poll_seconds = poll_seconds
        self.bootstrap_existing = bootstrap_existing
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._upload_lock = threading.Lock()

    @classmethod
    def from_environment(cls) -> "DocumentManager":
        database_path = Path(os.getenv("FINAGENT_JOB_DB", str(DEFAULT_JOB_DATABASE)))
        return cls(DocumentJobStore(database_path))

    @property
    def staging_directory(self) -> Path:
        return self.data_root / "state" / "uploads"

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self.store.initialize()
        if self.bootstrap_existing:
            register_existing_reports(self.store, data_root=self.data_root)
        self.store.recover_interrupted()
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="finagent-document-worker",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=5)
        self._thread = None

    def notify(self) -> None:
        self._wake.set()

    def register_upload(
        self,
        staged_path: Path,
        *,
        content_sha256: str,
        original_filename: str,
        company: str,
        reporting_year: int,
        document_type: str,
    ) -> DocumentUploadResponse:
        self.store.initialize()
        normalized_company = " ".join(company.split())
        normalized_document_type = " ".join(document_type.split())
        with self._upload_lock:
            existing = self.store.get_by_hash(content_sha256)
            if existing is not None:
                try:
                    self.store.validate_duplicate_metadata(
                        existing,
                        normalized_company,
                        reporting_year,
                        normalized_document_type,
                    )
                finally:
                    staged_path.unlink(missing_ok=True)
                return DocumentUploadResponse(
                    document=existing.document,
                    duplicate=True,
                )

            company_key = company_id_for_name(normalized_company)
            document_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"finagent://document/{content_sha256}",
                )
            )
            stored_filename = _safe_filename(original_filename, content_sha256)
            raw_path = (
                self.data_root
                / "raw"
                / company_key
                / str(reporting_year)
                / document_id
                / stored_filename
            )
            processed_path = (
                self.data_root
                / "processed"
                / company_key
                / str(reporting_year)
                / "documents"
                / document_id
            )
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            staged_path.replace(raw_path)
            try:
                stored, duplicate = self.store.create(
                    document_id=document_id,
                    content_sha256=content_sha256,
                    original_filename=Path(original_filename).name,
                    stored_filename=stored_filename,
                    company=normalized_company,
                    company_key=company_key,
                    reporting_year=reporting_year,
                    document_type=normalized_document_type,
                    raw_path=raw_path,
                    pages_path=processed_path / "pages.jsonl",
                    chunks_path=processed_path / "chunks.jsonl",
                    facts_path=facts_path_for(
                        normalized_company, reporting_year, self.data_root
                    ),
                    max_attempts=DEFAULT_MAX_ATTEMPTS,
                )
            except Exception:
                raw_path.unlink(missing_ok=True)
                raise
        self.notify()
        return DocumentUploadResponse(document=stored.document, duplicate=duplicate)

    def list_documents(self) -> list[DocumentJob]:
        self.store.initialize()
        return [job.document for job in self.store.list()]

    def get_document(self, document_id: str) -> DocumentJob:
        self.store.initialize()
        return self.store.get(document_id).document

    def retry(self, document_id: str) -> DocumentJob:
        self.store.initialize()
        job = self.store.retry(document_id)
        self.notify()
        return job.document

    def _run(self) -> None:
        while not self._stop.is_set():
            job = self.store.claim_next()
            if job is None:
                self._wake.wait(self.poll_seconds)
                self._wake.clear()
                continue
            try:
                self.processor.process(job)
            except FactWriteLockBusyError:
                self.store.defer(job.document.document_id)
                self._wake.wait(self.poll_seconds)
                self._wake.clear()
            except NoExtractableTextError:
                self.store.fail(
                    job.document.document_id,
                    code="no_extractable_text",
                    message="No extractable text was found in this PDF. Upload a text-searchable PDF; image-only scans require OCR, which is not available yet.",
                )
            except NoSearchableChunksError:
                self.store.fail(
                    job.document.document_id,
                    code="no_searchable_chunks",
                    message="Text was extracted, but no searchable passages could be created. Check the PDF text and retry processing.",
                )
            except Exception as exc:
                current = self.store.get(job.document.document_id).document
                stage = current.status.value
                logger.error(
                    "Document processing failed: job=%s stage=%s type=%s",
                    current.document_id,
                    stage,
                    type(exc).__name__,
                )
                self.store.fail(
                    current.document_id,
                    code=f"{stage}_failed",
                    message=f"Document processing failed during {stage}.",
                )
