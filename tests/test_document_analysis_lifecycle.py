"""Exercise the real HTTP/job lifecycle with offline PDF and provider fakes."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app import ingestion, knowledge_analysis
from app.analysis_jobs import AnalysisManager, AnalysisRunStore
from app.analysis_models import AnalysisRequest, AnalysisResponse
from app.document_processing import DocumentProcessor
from app.document_store import DocumentJobStore
from app.document_worker import DocumentManager
from app.main import app, get_analysis_manager, get_document_manager
from app.knowledge_analysis import KnowledgeAnalysisService
from app.statement_models import StatementType
from app.vector_store import QdrantVectorStore


class _PdfPage:
    def extract_text(self):
        return "Consolidated financial statements 2025\nRevenue 100 90"


class _Pdf:
    pages = [_PdfPage()]

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None


class _Embeddings:
    provider_name = "fake"
    model_name = "fake-model"
    dimensions = 3

    def embed_texts(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]


def _poll(client: TestClient, path: str, terminal: set[str]) -> dict:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = client.get(path)
        assert response.status_code == 200
        payload = response.json()
        if payload["status"] in terminal:
            return payload
        time.sleep(0.02)
    pytest.fail(f"Timed out waiting for {path}")


def test_textless_upload_api_reports_failure_and_preserves_retry(
    tmp_path: Path, monkeypatch,
) -> None:
    class Scan:
        pages = [SimpleNamespace(extract_text=lambda: None)]

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    monkeypatch.setattr(ingestion.pdfplumber, "open", lambda _path: Scan())
    documents = DocumentJobStore(tmp_path / "documents.sqlite3")
    provider_calls: list[str] = []
    processor = DocumentProcessor(
        documents,
        embedding_factory=lambda: provider_calls.append("embed") or _Embeddings(),
        vector_store_factory=lambda: provider_calls.append("vector") or object(),
    )
    manager = DocumentManager(
        documents, data_root=tmp_path / "data", processor=processor,
        poll_seconds=0.01, bootstrap_existing=False,
    )
    app.dependency_overrides[get_document_manager] = lambda: manager
    manager.start()
    try:
        with TestClient(app) as client:
            original = b"%PDF-image-only"
            response = client.post(
                "/documents",
                files={"file": ("scan.pdf", original, "application/pdf")},
                data={"company": "Example Corp", "reporting_year": "2025",
                      "document_type": "FY financial report"},
            )
            assert response.status_code == 202
            document_id = response.json()["document"]["document_id"]
            failed = _poll(client, f"/documents/{document_id}", {"failed"})
            assert failed["error_code"] == "no_extractable_text"
            assert failed["page_count"] == 1
            assert failed["chunk_count"] is None
            assert not any(item["status"] == "completed" for item in client.get("/documents").json())
            pdf_response = client.get(f"/documents/{document_id}/file")
            assert pdf_response.status_code == 200
            assert pdf_response.content == original
            assert provider_calls == []

            retry = client.post(f"/documents/{document_id}/retry")
            assert retry.status_code == 202
            assert retry.json()["status"] == "queued"
            failed_again = _poll(client, f"/documents/{document_id}", {"failed"})
            assert failed_again["error_code"] == "no_extractable_text"
            assert failed_again["attempt_count"] == 2
            assert provider_calls == []
    finally:
        manager.stop()
        app.dependency_overrides.clear()


@pytest.mark.parametrize("first_outcome", ["success", "partial", "failed"])
def test_upload_then_analysis_api_exposes_and_retries_incomplete_work(
    tmp_path: Path, monkeypatch, first_outcome: str,
) -> None:
    monkeypatch.setattr(ingestion.pdfplumber, "open", lambda _path: _Pdf())
    documents = DocumentJobStore(tmp_path / "documents.sqlite3")
    vector_store = QdrantVectorStore(
        QdrantClient(":memory:"), "test-chunks", create_payload_indexes=False,
    )
    processor = DocumentProcessor(
        documents, embedding_factory=_Embeddings,
        vector_store_factory=lambda: vector_store,
    )
    document_manager = DocumentManager(
        documents, data_root=tmp_path / "data", processor=processor,
        poll_seconds=0.01, bootstrap_existing=False,
    )
    analysis_calls: list[AnalysisRequest] = []
    extracted: list[StatementType] = []

    def extract(statement_document, *args, **kwargs):
        # This is the real knowledge coordinator reading the artifacts created
        # through /documents. Only paid interpretation is replaced by a fake.
        assert statement_document.pages_path.is_file()
        assert statement_document.chunks_path.is_file()
        statement_type = kwargs["statement_type"]
        extracted.append(statement_type)
        if (first_outcome == "partial" and not analysis_calls
                and statement_type == StatementType.CONSOLIDATED_BALANCE_SHEET):
            raise RuntimeError("provider payload must not reach the API")
        return SimpleNamespace(inventory=SimpleNamespace(company="Example Corp"))

    def analyze(value, repository):
        analysis_calls.append(value)
        if first_outcome == "failed" and len(analysis_calls) == 1:
            raise RuntimeError("provider payload must not reach the API")
        return AnalysisResponse(
            status="unavailable", selection={**value.model_dump(mode="json"),
                                             "metrics": value.metrics},
            observations=[], calculated_metrics=[], comparisons=[], sources=[],
            warnings=[],
        )

    monkeypatch.setattr(knowledge_analysis, "extract_statement_knowledge", extract)
    monkeypatch.setattr(knowledge_analysis, "map_statement_concepts",
                        lambda *args, **kwargs: SimpleNamespace(result=object()))
    monkeypatch.setattr(knowledge_analysis, "qualify_statement_accounting_basis",
                        lambda *args, **kwargs: SimpleNamespace(qualification=object()))
    monkeypatch.setattr(knowledge_analysis, "convert_mapping_run_to_financial_facts",
                        lambda *args, **kwargs: SimpleNamespace(facts=(), issues=()))
    monkeypatch.setattr(knowledge_analysis, "analyze_financials", analyze)
    service = KnowledgeAnalysisService(
        documents, knowledge_store=object(),
        production_repository_factory=lambda: SimpleNamespace(),
        embedding_factory=lambda: object(), vector_store_factory=lambda: object(),
        extractor_factory=lambda: object(), mapper_factory=lambda: object(),
    )
    analysis_manager = AnalysisManager(
        AnalysisRunStore(tmp_path / "analysis.sqlite3"), service, poll_seconds=0.01,
    )
    app.dependency_overrides[get_document_manager] = lambda: document_manager
    app.dependency_overrides[get_analysis_manager] = lambda: analysis_manager
    document_manager.start()
    analysis_manager.start()
    client = TestClient(app)
    try:
        upload = client.post(
            "/documents",
            files={"file": ("example.pdf", b"%PDF-synthetic", "application/pdf")},
            data={"company": "Example Corp", "reporting_year": "2025"},
        )
        assert upload.status_code == 202
        document_id = upload.json()["document"]["document_id"]
        indexed = _poll(client, f"/documents/{document_id}", {"completed", "failed"})
        assert indexed["status"] == "completed"
        assert indexed["page_count"] == 1 and indexed["chunk_count"] >= 1
        assert indexed["verified_fact_count"] is None
        assert not (tmp_path / "data" / "processed" / "example-corp" / "2025" / "facts.jsonl").exists()

        request = AnalysisRequest(company_ids=["example-corp"], fiscal_years=[2025],
                                  metrics=["revenue"])
        created = client.post("/analysis/runs", json=request.model_dump(mode="json"))
        assert created.status_code == 202
        run_id = created.json()["run_id"]
        first = _poll(client, f"/analysis/runs/{run_id}", {"completed", "partial", "failed"})
        assert first["status"] == ("completed" if first_outcome == "success" else first_outcome)
        assert first["cache_hit"] is False
        if first_outcome == "success":
            assert first["result"] is not None and first["error_code"] is None
            assert len(analysis_calls) == 1
            assert len(extracted) == len(StatementType)
            assert client.post("/analysis/runs", json=request.model_dump(mode="json")).json()["cache_hit"] is True
            return
        if first_outcome == "partial":
            assert first["result"]["warnings"][0]["code"] == "knowledge_statement_stage_failed"
            assert first["error_code"] == "statement_stage_failed"
        else:
            assert first["result"] is None
            assert "provider payload" not in first["error_message"]

        retried = client.post(f"/analysis/runs/{run_id}/retry")
        assert retried.status_code == 202
        completed = _poll(client, f"/analysis/runs/{run_id}", {"completed", "failed"})
        assert completed["status"] == "completed"
        assert completed["error_code"] is None and completed["result"] is not None
        assert len(analysis_calls) == 2
        assert len(extracted) == 2 * len(StatementType)
        assert client.post("/analysis/runs", json=request.model_dump(mode="json")).json()["cache_hit"] is True
    finally:
        client.close()
        analysis_manager.stop()
        document_manager.stop()
        app.dependency_overrides.clear()
