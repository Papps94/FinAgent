"""Tests for composition of the existing document pipeline."""

from datetime import date
from pathlib import Path
from types import SimpleNamespace
import time

from qdrant_client import QdrantClient

from app import document_processing, ingestion
from app.document_models import DocumentStatus
from app.document_processing import DocumentProcessor, register_existing_reports
from app.document_store import DocumentJobStore
from app.document_worker import DocumentManager
from app.fact_extraction import ExtractedFactBatch, ExtractedFactCandidate
from app.fact_store import FactVerificationStatus, load_fact_records
from app.financial_facts import (
    AccountingBasis,
    AttributionScope,
    ConsolidationScope,
    FinancialConcept,
    FinancialScale,
    PeriodType,
)
from app.vector_store import QdrantVectorStore


def create_job(store: DocumentJobStore, tmp_path: Path):
    return store.create(
        document_id="doc-1",
        content_sha256="a" * 64,
        original_filename="report.pdf",
        stored_filename="doc-1.pdf",
        company="Airbus",
        company_key="airbus",
        reporting_year=2025,
        document_type="FY financial report",
        raw_path=tmp_path / "doc-1.pdf",
        pages_path=tmp_path / "doc-1" / "pages.jsonl",
        chunks_path=tmp_path / "doc-1" / "chunks.jsonl",
        facts_path=tmp_path / "airbus" / "2025" / "facts.jsonl",
    )[0]


def test_processor_stops_after_indexing_and_does_not_extract_financial_facts(
    tmp_path: Path, monkeypatch
) -> None:
    store = DocumentJobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    raw_path = tmp_path / "doc-1.pdf"
    raw_path.write_bytes(b"%PDF-test")
    job = create_job(store, tmp_path)
    # The shared helper records this same path; create it after the row exists.
    job.raw_path.write_bytes(b"%PDF-test")
    calls: list[str] = []

    def fake_ingest(pdf_path, output_path, company, year, document_type):
        calls.append("ingest")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("{}\n", encoding="utf-8")
        return [{"page_number": 1}, {"page_number": 2}]

    def fake_chunk(input_path, output_path):
        calls.append("chunk")
        output_path.write_text("{}\n", encoding="utf-8")
        return [{"chunk_id": "one"}]

    monkeypatch.setattr(document_processing, "ingest_pdf", fake_ingest)
    monkeypatch.setattr(document_processing, "chunk_jsonl", fake_chunk)
    monkeypatch.setattr(document_processing, "load_chunks", lambda path: [{"chunk_id": "one"}])
    monkeypatch.setattr(
        document_processing,
        "index_chunks",
        lambda chunks, provider, vector_store: calls.append("index"),
    )
    processor = DocumentProcessor(
        store,
        embedding_factory=lambda: object(),
        vector_store_factory=lambda: object(),
    )
    processor.process(job)

    result = store.get(job.document.document_id).document
    assert calls == ["ingest", "chunk", "index"]
    assert result.status == DocumentStatus.COMPLETED
    assert result.page_count == 2
    assert result.chunk_count == 1
    assert result.verified_fact_count is None
    assert result.review_required_fact_count is None


def test_existing_report_registration_requires_matching_valid_artifacts(
    tmp_path: Path, monkeypatch
) -> None:
    data_root = tmp_path / "data"
    processed = data_root / "processed" / "airbus" / "2025"
    raw = data_root / "raw" / "airbus" / "2025"
    processed.mkdir(parents=True)
    raw.mkdir(parents=True)
    pages_path = processed / "pages.jsonl"
    chunks_path = processed / "chunks.jsonl"
    facts_path = processed / "facts.jsonl"
    source_path = raw / "airbus.pdf"
    for path in (pages_path, chunks_path, facts_path):
        path.write_text("fixture", encoding="utf-8")
    source_path.write_bytes(b"%PDF-existing")

    monkeypatch.setattr(
        document_processing,
        "load_page_records",
        lambda path: [{
            "company": "Airbus",
            "reporting_year": 2025,
            "document_type": "FY financial report",
            "source_filename": "airbus.pdf",
        }],
    )
    monkeypatch.setattr(
        document_processing,
        "load_chunks",
        lambda path: [{
            "company": "Airbus",
            "reporting_year": 2025,
            "source_filename": "airbus.pdf",
        }],
    )
    monkeypatch.setattr(
        document_processing,
        "load_fact_records",
        lambda path: [SimpleNamespace(
            company="Airbus",
            reporting_year=2025,
            verification_status=FactVerificationStatus.VERIFIED,
        )],
    )
    store = DocumentJobStore(tmp_path / "jobs.sqlite3")
    store.initialize()

    assert register_existing_reports(store, data_root=data_root) == 1
    assert register_existing_reports(store, data_root=data_root) == 0
    registered = store.list()[0].document
    assert registered.status == DocumentStatus.COMPLETED
    assert registered.page_count == 1
    assert registered.chunk_count == 1
    assert registered.verified_fact_count == 1


class FakePage:
    def extract_text(self):
        return (
            "IFRS Consolidated Financial Statements 2025\n"
            "Consolidated Income Statement (in EUR million) 2025 2024\n"
            "Revenue 100 90"
        )


class FakePdf:
    pages = [FakePage()]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None


class FakeEmbeddingProvider:
    provider_name = "fake"
    model_name = "fake-model"
    dimensions = 3

    def embed_texts(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]


def test_synthetic_upload_indexes_without_automatic_financial_extraction(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(ingestion.pdfplumber, "open", lambda path: FakePdf())
    store = DocumentJobStore(tmp_path / "jobs.sqlite3")
    vector_store = QdrantVectorStore(
        QdrantClient(":memory:"), "chunks", create_payload_indexes=False
    )
    processor = DocumentProcessor(
        store,
        embedding_factory=FakeEmbeddingProvider,
        vector_store_factory=lambda: vector_store,
    )
    manager = DocumentManager(
        store,
        data_root=tmp_path / "data",
        processor=processor,
        poll_seconds=0.01,
        bootstrap_existing=False,
    )
    staged = tmp_path / "synthetic.uploading"
    staged.write_bytes(b"%PDF-synthetic")

    manager.start()
    try:
        accepted = manager.register_upload(
            staged,
            content_sha256="c" * 64,
            original_filename="synthetic.pdf",
            company="Example Corp",
            reporting_year=2025,
            document_type="FY financial report",
        )
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            result = manager.get_document(accepted.document.document_id)
            if result.status in (DocumentStatus.COMPLETED, DocumentStatus.FAILED):
                break
            time.sleep(0.02)
        assert result.status == DocumentStatus.COMPLETED
        assert result.page_count == 1
        assert result.chunk_count == 1
        assert not (
            tmp_path / "data" / "processed" / "example-corp" / "2025" / "facts.jsonl"
        ).exists()
    finally:
        manager.stop()
