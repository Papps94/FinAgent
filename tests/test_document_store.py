"""Tests for durable document job state, duplicates, retries, and fact locks."""

from pathlib import Path

import pytest

from app.document_models import DocumentStatus
from app.document_store import (
    DocumentJobStore,
    DuplicateMetadataConflictError,
    InvalidJobTransitionError,
)


def create_job(
    store: DocumentJobStore,
    tmp_path: Path,
    *,
    document_id: str = "doc-1",
    content_hash: str = "a" * 64,
    company: str = "Airbus",
    year: int = 2025,
):
    return store.create(
        document_id=document_id,
        content_sha256=content_hash,
        original_filename="report.pdf",
        stored_filename=f"{document_id}.pdf",
        company=company,
        company_key=company.lower(),
        reporting_year=year,
        document_type="FY financial report",
        raw_path=tmp_path / f"{document_id}.pdf",
        pages_path=tmp_path / document_id / "pages.jsonl",
        chunks_path=tmp_path / document_id / "chunks.jsonl",
        facts_path=tmp_path / company.lower() / str(year) / "facts.jsonl",
    )[0]


@pytest.fixture
def store(tmp_path: Path) -> DocumentJobStore:
    value = DocumentJobStore(tmp_path / "jobs.sqlite3")
    value.initialize()
    return value


def test_duplicate_content_reuses_job_and_conflicting_metadata_is_rejected(
    store: DocumentJobStore, tmp_path: Path
) -> None:
    original = create_job(store, tmp_path)
    duplicate, existed = store.create(
        document_id="other-id",
        content_sha256="a" * 64,
        original_filename="renamed.pdf",
        stored_filename="other.pdf",
        company="Airbus",
        company_key="airbus",
        reporting_year=2025,
        document_type="FY financial report",
        raw_path=tmp_path / "other.pdf",
        pages_path=tmp_path / "other-pages.jsonl",
        chunks_path=tmp_path / "other-chunks.jsonl",
        facts_path=tmp_path / "facts.jsonl",
    )

    assert existed
    assert duplicate.document.document_id == original.document.document_id
    assert len(store.list()) == 1

    with pytest.raises(DuplicateMetadataConflictError):
        store.create(
            document_id="conflict",
            content_sha256="a" * 64,
            original_filename="report.pdf",
            stored_filename="conflict.pdf",
            company="Safran",
            company_key="safran",
            reporting_year=2025,
            document_type="FY financial report",
            raw_path=tmp_path / "conflict.pdf",
            pages_path=tmp_path / "p.jsonl",
            chunks_path=tmp_path / "c.jsonl",
            facts_path=tmp_path / "f.jsonl",
        )


def test_claim_recovery_failure_and_retry_are_restart_safe(
    store: DocumentJobStore, tmp_path: Path
) -> None:
    job = create_job(store, tmp_path)
    claimed = store.claim_next()
    assert claimed is not None
    assert claimed.document.status == DocumentStatus.INGESTING
    assert claimed.document.attempt_count == 1

    store.set_status(job.document.document_id, DocumentStatus.INDEXING)
    assert store.recover_interrupted() == 1
    assert store.get(job.document.document_id).document.status == DocumentStatus.QUEUED

    claimed = store.claim_next()
    assert claimed is not None
    store.fail(claimed.document.document_id, code="indexing_failed", message="Safe failure")
    failed = store.get(claimed.document.document_id).document
    assert failed.status == DocumentStatus.FAILED
    assert failed.error_message == "Safe failure"

    retried = store.retry(failed.document_id)
    assert retried.document.status == DocumentStatus.QUEUED

    with pytest.raises(InvalidJobTransitionError):
        store.retry(failed.document_id)


def test_company_year_fact_lock_prevents_concurrent_writes(
    store: DocumentJobStore, tmp_path: Path
) -> None:
    first = create_job(store, tmp_path)
    second = create_job(
        store,
        tmp_path,
        document_id="doc-2",
        content_hash="b" * 64,
    )

    assert store.acquire_fact_lock(first.document.document_id)
    assert not store.acquire_fact_lock(second.document.document_id)
    store.release_fact_lock(first.document.document_id)
    assert store.acquire_fact_lock(second.document.document_id)


def test_deferred_lock_contention_does_not_consume_an_attempt(
    store: DocumentJobStore, tmp_path: Path
) -> None:
    create_job(store, tmp_path)
    claimed = store.claim_next()
    assert claimed is not None and claimed.document.attempt_count == 1

    store.defer(claimed.document.document_id)

    deferred = store.get(claimed.document.document_id).document
    assert deferred.status == DocumentStatus.QUEUED
    assert deferred.attempt_count == 0
