"""API tests for uploads, persistent status, duplicates, and retries."""

from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.document_models import DocumentJob, DocumentStatus, DocumentUploadResponse
from app.document_store import DocumentNotFoundError, InvalidJobTransitionError
from app.main import app, get_document_manager


def job(status: DocumentStatus = DocumentStatus.QUEUED) -> DocumentJob:
    now = datetime.now(UTC)
    return DocumentJob(
        document_id="doc-1",
        original_filename="report.pdf",
        company="Airbus",
        reporting_year=2025,
        document_type="FY financial report",
        status=status,
        attempt_count=0,
        max_attempts=3,
        created_at=now,
        updated_at=now,
    )


class FakeManager:
    def __init__(self, tmp_path: Path) -> None:
        self.staging_directory = tmp_path / "staging"
        self.registered: list[dict] = []
        self.documents = [job()]
        self.duplicate = False

    def register_upload(self, staged_path, **kwargs):
        self.registered.append({"bytes": staged_path.read_bytes(), **kwargs})
        return DocumentUploadResponse(
            document=self.documents[0], duplicate=self.duplicate
        )

    def list_documents(self):
        return self.documents

    def get_document(self, document_id):
        if document_id != "doc-1":
            raise DocumentNotFoundError(document_id)
        return self.documents[0]

    def retry(self, document_id):
        if document_id != "doc-1":
            raise DocumentNotFoundError(document_id)
        if self.documents[0].status != DocumentStatus.FAILED:
            raise InvalidJobTransitionError("Only failed document jobs can be retried")
        return self.documents[0].model_copy(update={"status": DocumentStatus.QUEUED})


@pytest.fixture
def api(tmp_path: Path):
    manager = FakeManager(tmp_path)
    app.dependency_overrides[get_document_manager] = lambda: manager
    client = TestClient(app)
    yield client, manager
    client.close()
    app.dependency_overrides.clear()


def test_upload_queues_pdf_and_preserves_explicit_metadata(api) -> None:
    client, manager = api
    response = client.post(
        "/documents",
        files={"file": ("report.pdf", b"%PDF-synthetic", "application/pdf")},
        data={
            "company": "Airbus",
            "reporting_year": "2025",
            "document_type": "FY financial report",
        },
    )

    assert response.status_code == 202
    assert response.json()["document"]["status"] == "queued"
    assert not response.json()["duplicate"]
    assert manager.registered[0]["bytes"] == b"%PDF-synthetic"
    assert manager.registered[0]["company"] == "Airbus"
    assert len(manager.registered[0]["content_sha256"]) == 64


def test_upload_rejects_non_pdf_content(api) -> None:
    client, manager = api
    response = client.post(
        "/documents",
        files={"file": ("report.pdf", b"not a pdf", "application/pdf")},
        data={"company": "Airbus", "reporting_year": "2025"},
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "The uploaded file is not a valid PDF"}
    assert manager.registered == []


def test_catalog_status_and_retry_errors_are_explicit(api) -> None:
    client, manager = api
    assert client.get("/documents").json()[0]["document_id"] == "doc-1"
    assert client.get("/documents/doc-1").status_code == 200
    assert client.get("/documents/missing").status_code == 404
    assert client.post("/documents/doc-1/retry").status_code == 409

    manager.documents = [job(DocumentStatus.FAILED)]
    response = client.post("/documents/doc-1/retry")
    assert response.status_code == 202
    assert response.json()["status"] == "queued"
