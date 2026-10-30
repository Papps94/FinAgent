"""Typed contracts for uploaded documents and background processing jobs."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict


class DocumentStatus(str, Enum):
    QUEUED = "queued"
    INGESTING = "ingesting"
    CHUNKING = "chunking"
    INDEXING = "indexing"
    EXTRACTING = "extracting"
    COMPLETED = "completed"
    FAILED = "failed"


ACTIVE_DOCUMENT_STATUSES = (
    DocumentStatus.INGESTING,
    DocumentStatus.CHUNKING,
    DocumentStatus.INDEXING,
    DocumentStatus.EXTRACTING,
)


class DocumentJob(BaseModel):
    """Public indexing status; completion does not certify financial facts."""

    model_config = ConfigDict(frozen=True)

    document_id: str
    original_filename: str
    source_filename: str | None = None
    company: str
    reporting_year: int
    document_type: str
    status: DocumentStatus
    attempt_count: int
    max_attempts: int
    created_at: datetime
    updated_at: datetime
    error_code: str | None = None
    error_message: str | None = None
    page_count: int | None = None
    chunk_count: int | None = None
    verified_fact_count: int | None = None
    review_required_fact_count: int | None = None


class DocumentUploadResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    document: DocumentJob
    duplicate: bool = False

