"""Read-only coverage and original-PDF navigation contracts."""

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.company_catalog import company_catalog
from app.document_store import DocumentJobStore
from app.fact_store import FactVerificationStatus
from app.financial_facts import DataStatus
from app.main import app, get_document_manager


class FakeFacts:
    def __init__(self, records):
        self._records = records

    def records(self):
        return self._records


def registered_store(tmp_path: Path) -> tuple[DocumentJobStore, Path]:
    store = DocumentJobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    raw = tmp_path / "raw" / "vinci" / "2025" / "report.pdf"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"%PDF-1.4\nsynthetic")
    store.create(
        document_id="vinci-doc", content_sha256="a" * 64,
        original_filename="VINCI-financials.pdf", stored_filename="report.pdf",
        company="VINCI", company_key="vinci", reporting_year=2025,
        document_type="FY financial report", raw_path=raw,
        pages_path=tmp_path / "pages.jsonl", chunks_path=tmp_path / "chunks.jsonl",
        facts_path=tmp_path / "facts.jsonl",
    )
    store.complete("vinci-doc")
    return store, raw


def test_catalog_unifies_profile_document_and_verified_fact_without_claiming_index_is_validation(tmp_path):
    store, _ = registered_store(tmp_path)
    verified = SimpleNamespace(
        company="Safran", reporting_year=2024,
        verification_status=FactVerificationStatus.VERIFIED,
        fact=SimpleNamespace(status=DataStatus.AVAILABLE, fact_id="fact-1"),
    )
    unverified = SimpleNamespace(
        company="VINCI", reporting_year=2025,
        verification_status=FactVerificationStatus.REVIEW_REQUIRED,
        fact=SimpleNamespace(status=DataStatus.AVAILABLE, fact_id="candidate-1"),
    )
    catalog = company_catalog(store, repository=FakeFacts([verified, unverified]),
                              knowledge_database=tmp_path / "absent.sqlite3")
    by_id = {item.company_id: item for item in catalog}
    assert by_id["airbus"].has_profile and not by_id["airbus"].years
    assert by_id["safran"].years[0].verified_fact_count == 1
    assert by_id["vinci"].has_profile is False
    assert by_id["vinci"].years[0].readiness == "indexed_only"
    assert by_id["vinci"].years[0].verified_fact_count == 0


def test_catalog_includes_company_found_only_in_validated_knowledge(tmp_path, monkeypatch):
    store = DocumentJobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    monkeypatch.setattr("app.company_catalog._cached_knowledge_facts",
                        lambda _path: ({("example-holdings", 2025): {"fact-1"}},
                                       {"example-holdings": "Example Holdings"}))
    catalog = company_catalog(store, repository=FakeFacts([]),
                              knowledge_database=tmp_path / "knowledge.sqlite3")
    entry = next(item for item in catalog if item.company_id == "example-holdings")
    assert entry.name == "Example Holdings"
    assert entry.years[0].readiness == "validated_knowledge"
    assert entry.years[0].validated_knowledge_fact_count == 1


def test_registered_original_pdf_is_served_inline_and_outside_paths_are_rejected(tmp_path):
    store, raw = registered_store(tmp_path)
    manager = SimpleNamespace(store=store, data_root=tmp_path)
    app.dependency_overrides[get_document_manager] = lambda: manager
    try:
        client = TestClient(app)
        response = client.get("/documents/vinci-doc/file")
        assert response.status_code == 200
        assert response.content == raw.read_bytes()
        assert "inline" in response.headers["content-disposition"]
        assert client.get("/documents/unknown/file").status_code == 404
        store_path = tmp_path / "outside.pdf"
        store_path.write_bytes(b"%PDF-1.4\nno")
        with store._connect() as connection:
            connection.execute("UPDATE document_jobs SET raw_path=? WHERE document_id=?",
                               (str(store_path), "vinci-doc"))
        assert client.get("/documents/vinci-doc/file").status_code == 404
    finally:
        app.dependency_overrides.clear()
