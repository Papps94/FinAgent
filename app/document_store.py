"""SQLite persistence and state transitions for document processing jobs."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterable

from app.document_models import ACTIVE_DOCUMENT_STATUSES, DocumentJob, DocumentStatus


class DocumentNotFoundError(LookupError):
    pass


class DuplicateMetadataConflictError(ValueError):
    pass


class InvalidJobTransitionError(ValueError):
    pass


@dataclass(frozen=True)
class StoredDocumentJob:
    document: DocumentJob
    content_sha256: str
    stored_filename: str
    raw_path: Path
    pages_path: Path
    chunks_path: Path
    facts_path: Path


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


class DocumentJobStore:
    """Small durable queue using only Python's standard SQLite library."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS document_jobs (
                    document_id TEXT PRIMARY KEY,
                    content_sha256 TEXT NOT NULL UNIQUE,
                    original_filename TEXT NOT NULL,
                    stored_filename TEXT NOT NULL,
                    company TEXT NOT NULL,
                    company_key TEXT NOT NULL,
                    reporting_year INTEGER NOT NULL,
                    document_type TEXT NOT NULL,
                    raw_path TEXT NOT NULL,
                    pages_path TEXT NOT NULL,
                    chunks_path TEXT NOT NULL,
                    facts_path TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    error_code TEXT,
                    error_message TEXT,
                    page_count INTEGER,
                    chunk_count INTEGER,
                    verified_fact_count INTEGER,
                    review_required_fact_count INTEGER,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS document_jobs_status_idx
                    ON document_jobs(status, created_at);
                CREATE TABLE IF NOT EXISTS fact_write_locks (
                    company_key TEXT NOT NULL,
                    reporting_year INTEGER NOT NULL,
                    document_id TEXT NOT NULL,
                    acquired_at TEXT NOT NULL,
                    PRIMARY KEY(company_key, reporting_year),
                    FOREIGN KEY(document_id) REFERENCES document_jobs(document_id)
                        ON DELETE CASCADE
                );
                """
            )

    @staticmethod
    def _from_row(row: sqlite3.Row) -> StoredDocumentJob:
        document = DocumentJob(
            document_id=row["document_id"],
            original_filename=row["original_filename"],
            source_filename=row["stored_filename"],
            company=row["company"],
            reporting_year=row["reporting_year"],
            document_type=row["document_type"],
            status=DocumentStatus(row["status"]),
            attempt_count=row["attempt_count"],
            max_attempts=row["max_attempts"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            error_code=row["error_code"],
            error_message=row["error_message"],
            page_count=row["page_count"],
            chunk_count=row["chunk_count"],
            verified_fact_count=row["verified_fact_count"],
            review_required_fact_count=row["review_required_fact_count"],
        )
        return StoredDocumentJob(
            document=document,
            content_sha256=row["content_sha256"],
            stored_filename=row["stored_filename"],
            raw_path=Path(row["raw_path"]),
            pages_path=Path(row["pages_path"]),
            chunks_path=Path(row["chunks_path"]),
            facts_path=Path(row["facts_path"]),
        )

    def get(self, document_id: str) -> StoredDocumentJob:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM document_jobs WHERE document_id = ?", (document_id,)
            ).fetchone()
        if row is None:
            raise DocumentNotFoundError(document_id)
        return self._from_row(row)

    def get_by_hash(self, content_sha256: str) -> StoredDocumentJob | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM document_jobs WHERE content_sha256 = ?",
                (content_sha256,),
            ).fetchone()
        return self._from_row(row) if row is not None else None

    def list(self) -> list[StoredDocumentJob]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM document_jobs ORDER BY created_at DESC"
            ).fetchall()
        return [self._from_row(row) for row in rows]

    def find_completed(
        self, company_key: str, reporting_year: int
    ) -> StoredDocumentJob | None:
        """Return the newest completed registered report for a company and year."""

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM document_jobs
                WHERE company_key = ? AND reporting_year = ? AND status = ?
                ORDER BY updated_at DESC, created_at DESC
                LIMIT 1
                """,
                (company_key, reporting_year, DocumentStatus.COMPLETED.value),
            ).fetchone()
        return self._from_row(row) if row is not None else None

    def create(
        self,
        *,
        document_id: str,
        content_sha256: str,
        original_filename: str,
        stored_filename: str,
        company: str,
        company_key: str,
        reporting_year: int,
        document_type: str,
        raw_path: Path,
        pages_path: Path,
        chunks_path: Path,
        facts_path: Path,
        status: DocumentStatus = DocumentStatus.QUEUED,
        max_attempts: int = 3,
        counts: tuple[int | None, int | None, int | None, int | None] = (
            None,
            None,
            None,
            None,
        ),
    ) -> tuple[StoredDocumentJob, bool]:
        existing = self.get_by_hash(content_sha256)
        if existing is not None:
            self._assert_duplicate_metadata(
                existing, company, reporting_year, document_type
            )
            return existing, True

        now = _utc_now()
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO document_jobs (
                        document_id, content_sha256, original_filename,
                        stored_filename, company, company_key, reporting_year,
                        document_type, raw_path, pages_path, chunks_path,
                        facts_path, status, max_attempts, page_count, chunk_count,
                        verified_fact_count, review_required_fact_count,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        document_id,
                        content_sha256,
                        original_filename,
                        stored_filename,
                        company,
                        company_key,
                        reporting_year,
                        document_type,
                        str(raw_path),
                        str(pages_path),
                        str(chunks_path),
                        str(facts_path),
                        status.value,
                        max_attempts,
                        *counts,
                        now,
                        now,
                    ),
                )
        except sqlite3.IntegrityError:
            existing = self.get_by_hash(content_sha256)
            if existing is None:
                raise
            self._assert_duplicate_metadata(
                existing, company, reporting_year, document_type
            )
            return existing, True
        return self.get(document_id), False

    @staticmethod
    def _assert_duplicate_metadata(
        existing: StoredDocumentJob,
        company: str,
        reporting_year: int,
        document_type: str,
    ) -> None:
        document = existing.document
        if (
            document.company.casefold() != company.casefold()
            or document.reporting_year != reporting_year
            or document.document_type.casefold() != document_type.casefold()
        ):
            raise DuplicateMetadataConflictError(
                "The same PDF is already registered with different metadata"
            )

    def validate_duplicate_metadata(
        self,
        existing: StoredDocumentJob,
        company: str,
        reporting_year: int,
        document_type: str,
    ) -> None:
        self._assert_duplicate_metadata(
            existing, company, reporting_year, document_type
        )

    def claim_next(self) -> StoredDocumentJob | None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT document_id FROM document_jobs
                WHERE status = ? AND attempt_count < max_attempts
                ORDER BY created_at ASC LIMIT 1
                """,
                (DocumentStatus.QUEUED.value,),
            ).fetchone()
            if row is None:
                connection.commit()
                return None
            now = _utc_now()
            connection.execute(
                """
                UPDATE document_jobs
                SET status = ?, attempt_count = attempt_count + 1,
                    error_code = NULL, error_message = NULL, updated_at = ?
                WHERE document_id = ? AND status = ?
                """,
                (
                    DocumentStatus.INGESTING.value,
                    now,
                    row["document_id"],
                    DocumentStatus.QUEUED.value,
                ),
            )
            connection.commit()
        return self.get(row["document_id"])

    def set_status(self, document_id: str, status: DocumentStatus) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE document_jobs SET status = ?, updated_at = ? WHERE document_id = ?",
                (status.value, _utc_now(), document_id),
            )

    def update_counts(
        self,
        document_id: str,
        *,
        page_count: int | None = None,
        chunk_count: int | None = None,
        verified_fact_count: int | None = None,
        review_required_fact_count: int | None = None,
    ) -> None:
        updates = {
            "page_count": page_count,
            "chunk_count": chunk_count,
            "verified_fact_count": verified_fact_count,
            "review_required_fact_count": review_required_fact_count,
        }
        selected = {name: value for name, value in updates.items() if value is not None}
        if not selected:
            return
        assignments = ", ".join(f"{name} = ?" for name in selected)
        with self._connect() as connection:
            connection.execute(
                f"UPDATE document_jobs SET {assignments}, updated_at = ? WHERE document_id = ?",
                (*selected.values(), _utc_now(), document_id),
            )

    def complete(self, document_id: str) -> None:
        self.set_status(document_id, DocumentStatus.COMPLETED)

    def fail(self, document_id: str, *, code: str, message: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE document_jobs
                SET status = ?, error_code = ?, error_message = ?, updated_at = ?
                WHERE document_id = ?
                """,
                (
                    DocumentStatus.FAILED.value,
                    code,
                    message,
                    _utc_now(),
                    document_id,
                ),
            )

    def retry(self, document_id: str) -> StoredDocumentJob:
        job = self.get(document_id)
        if job.document.status != DocumentStatus.FAILED:
            raise InvalidJobTransitionError("Only failed document jobs can be retried")
        if job.document.attempt_count >= job.document.max_attempts:
            raise InvalidJobTransitionError("The maximum retry count has been reached")
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE document_jobs
                SET status = ?, error_code = NULL, error_message = NULL, updated_at = ?
                WHERE document_id = ? AND status = ?
                """,
                (
                    DocumentStatus.QUEUED.value,
                    _utc_now(),
                    document_id,
                    DocumentStatus.FAILED.value,
                ),
            )
        return self.get(document_id)

    def requeue(self, document_id: str) -> None:
        self.set_status(document_id, DocumentStatus.QUEUED)

    def defer(self, document_id: str) -> None:
        """Return a lock-contended job to the queue without consuming an attempt."""
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE document_jobs
                SET status = ?, attempt_count = MAX(attempt_count - 1, 0),
                    updated_at = ?
                WHERE document_id = ?
                """,
                (DocumentStatus.QUEUED.value, _utc_now(), document_id),
            )

    def recover_interrupted(self) -> int:
        active_values = tuple(status.value for status in ACTIVE_DOCUMENT_STATUSES)
        placeholders = ",".join("?" for _ in active_values)
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT document_id FROM document_jobs WHERE status IN ({placeholders})",
                active_values,
            ).fetchall()
            if rows:
                now = _utc_now()
                connection.execute(
                    f"""
                    UPDATE document_jobs
                    SET status = ?, error_code = NULL, error_message = NULL, updated_at = ?
                    WHERE status IN ({placeholders})
                    """,
                    (DocumentStatus.QUEUED.value, now, *active_values),
                )
                connection.executemany(
                    "DELETE FROM fact_write_locks WHERE document_id = ?",
                    ((row["document_id"],) for row in rows),
                )
        return len(rows)

    def acquire_fact_lock(self, document_id: str) -> bool:
        job = self.get(document_id)
        company_key = "".join(
            character.lower() if character.isalnum() else "-"
            for character in job.document.company
        ).strip("-")
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO fact_write_locks (
                        company_key, reporting_year, document_id, acquired_at
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (
                        company_key,
                        job.document.reporting_year,
                        document_id,
                        _utc_now(),
                    ),
                )
        except sqlite3.IntegrityError:
            return False
        return True

    def release_fact_lock(self, document_id: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM fact_write_locks WHERE document_id = ?", (document_id,)
            )

    def queued_ids(self) -> Iterable[str]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT document_id FROM document_jobs WHERE status = ?",
                (DocumentStatus.QUEUED.value,),
            ).fetchall()
        return [row["document_id"] for row in rows]
