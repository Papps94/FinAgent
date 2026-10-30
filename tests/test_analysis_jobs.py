"""Offline tests for the asynchronous knowledge-analysis workflow."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.analysis_jobs import AnalysisManager, AnalysisRunNotRetryableError, AnalysisRunStore
from app.analysis_models import AnalysisRequest, AnalysisResponse, AnalysisResultStatus, AnalysisWarning
from app.main import app, get_analysis_manager
from app.knowledge_analysis import KnowledgeAnalysisService


def request(company: str = "airbus") -> AnalysisRequest:
    return AnalysisRequest(
        company_ids=[company],
        fiscal_years=[2025],
        metrics=["revenue", "net_margin"],
    )


def response(value: AnalysisRequest) -> AnalysisResponse:
    return AnalysisResponse(
        status="unavailable",
        selection={
            **value.model_dump(mode="json"),
            "metrics": value.metrics,
        },
        observations=[],
        calculated_metrics=[],
        comparisons=[],
        sources=[],
        warnings=[],
    )


class EmptyDocumentStore:
    def list(self):
        return []


class FakeKnowledgeService:
    document_store = EmptyDocumentStore()

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0

    def run(self, value, progress=None):
        self.calls += 1
        if progress:
            progress(type("Progress", (), {"stage": "mapping"})())
            progress(type("Progress", (), {"stage": "calculating"})())
        if self.fail:
            raise RuntimeError("provider detail must not escape")
        return response(value)


@pytest.mark.parametrize("company", ["airbus", "safran", "vinci"])
def test_run_store_is_durable_and_reuses_completed_request(company: str, tmp_path: Path) -> None:
    store = AnalysisRunStore(tmp_path / "runs.sqlite3")
    store.initialize()
    first = store.create(request(company), revision="document-v1")
    claimed = store.claim_next()
    assert claimed is not None
    completed = store.complete(first.run_id, response(first.request))

    cached = store.create(request(company), revision="document-v1")
    changed = store.create(request(company), revision="document-v2")

    assert completed.status.value == "completed"
    assert cached.run_id == first.run_id
    assert cached.cache_hit is True
    assert changed.run_id != first.run_id
    assert changed.status.value == "queued"


def test_partial_result_is_visible_retryable_and_never_cached(tmp_path: Path) -> None:
    store = AnalysisRunStore(tmp_path / "runs.sqlite3")
    store.initialize()
    first = store.create(request(), revision="document-v1")
    assert store.claim_next() is not None
    incomplete = response(first.request).model_copy(update={"warnings": [AnalysisWarning(
        code="knowledge_statement_stage_failed",
        message="consolidated_balance_sheet: mapping did not complete.",
        company_id="airbus", fiscal_year=2025,
    )]})
    partial = store.complete(first.run_id, incomplete)
    assert partial.status.value == "partial"
    assert partial.result is not None
    assert partial.result.warnings[0].code == "knowledge_statement_stage_failed"
    assert partial.error_code == "statement_stage_failed"
    assert "mapping" not in partial.error_message  # no provider details leak

    repeated = store.create(request(), revision="document-v1")
    assert repeated.run_id != first.run_id
    assert repeated.cache_hit is False
    assert store.retry(first.run_id).status.value == "queued"
    assert store.complete(first.run_id, response(first.request)).status.value == "completed"
    assert store.create(request(), revision="document-v1").run_id == first.run_id


def test_legacy_completed_run_with_hidden_stage_failure_is_reclassified(tmp_path: Path) -> None:
    store = AnalysisRunStore(tmp_path / "runs.sqlite3")
    store.initialize()
    first = store.create(request(), revision="document-v1")
    assert store.claim_next() is not None
    store.complete(first.run_id, response(first.request))
    legacy = response(first.request).model_copy(update={"warnings": [AnalysisWarning(
        code="knowledge_pipeline_issue",
        message="consolidated_income_statement processing failed safely (RuntimeError); v4 remains available.",
        company_id="airbus", fiscal_year=2025,
    )]})
    with store._connect() as connection:
        connection.execute("UPDATE analysis_runs SET result_json=? WHERE run_id=?",
                           (legacy.model_dump_json(), first.run_id))

    store.initialize()
    recovered = store.get(first.run_id)
    assert recovered.status.value == "partial"
    assert recovered.result is not None
    assert recovered.error_code == "statement_stage_failed"
    assert store.create(request(), revision="document-v1").run_id != first.run_id
    assert store.retry(first.run_id).status.value == "queued"


def test_failed_run_has_safe_error_and_explicit_retry(tmp_path: Path) -> None:
    store = AnalysisRunStore(tmp_path / "runs.sqlite3")
    service = FakeKnowledgeService(fail=True)
    manager = AnalysisManager(store, service, poll_seconds=0.01)
    manager.start()
    try:
        run = manager.submit(request())
        import time
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            run = manager.get(run.run_id)
            if run.status.value == "failed":
                break
            time.sleep(0.01)
        assert run.status.value == "failed"
        assert run.error_message == "Financial analysis could not be completed safely."
        assert "provider detail" not in run.error_message
        retried = manager.retry(run.run_id)
        assert retried.status.value == "queued"
    finally:
        manager.stop()


def test_analysis_run_api_uses_injected_manager(tmp_path: Path) -> None:
    manager = AnalysisManager(
        AnalysisRunStore(tmp_path / "runs.sqlite3"),
        FakeKnowledgeService(),
        poll_seconds=0.01,
    )
    manager.store.initialize()
    app.dependency_overrides[get_analysis_manager] = lambda: manager
    client = TestClient(app)
    try:
        created = client.post("/analysis/runs", json=request().model_dump(mode="json"))
        assert created.status_code == 202
        run_id = created.json()["run_id"]
        fetched = client.get(f"/analysis/runs/{run_id}")
        assert fetched.status_code == 200
        assert fetched.json()["status"] == "queued"
        assert client.get("/analysis/runs/missing").status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_analysis_api_exposes_partial_result_and_retries_to_completion(tmp_path: Path) -> None:
    class FlakyKnowledgeService(FakeKnowledgeService):
        def run(self, value, progress=None):
            self.calls += 1
            if self.calls == 1:
                return response(value).model_copy(update={"warnings": [AnalysisWarning(
                    code="knowledge_statement_stage_failed",
                    message="consolidated_income_statement: extraction did not complete.",
                    company_id="airbus", fiscal_year=2025,
                )]})
            return response(value)

    service = FlakyKnowledgeService()
    manager = AnalysisManager(AnalysisRunStore(tmp_path / "runs.sqlite3"), service,
                              poll_seconds=0.01)
    app.dependency_overrides[get_analysis_manager] = lambda: manager
    manager.start()
    client = TestClient(app)
    try:
        created = client.post("/analysis/runs", json=request().model_dump(mode="json"))
        assert created.status_code == 202
        run_id = created.json()["run_id"]
        import time
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            payload = client.get(f"/analysis/runs/{run_id}").json()
            if payload["status"] == "partial":
                break
            time.sleep(0.01)
        assert payload["status"] == "partial"
        assert payload["result"]["warnings"][0]["code"] == "knowledge_statement_stage_failed"
        assert payload["error_code"] == "statement_stage_failed"

        retried = client.post(f"/analysis/runs/{run_id}/retry")
        assert retried.status_code == 202
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            payload = client.get(f"/analysis/runs/{run_id}").json()
            if payload["status"] == "completed":
                break
            time.sleep(0.01)
        assert payload["status"] == "completed"
        assert payload["error_code"] is None
        assert service.calls == 2
        cached = client.post("/analysis/runs", json=request().model_dump(mode="json"))
        assert cached.json()["run_id"] == run_id
        assert cached.json()["cache_hit"] is True
    finally:
        client.close()
        manager.stop()
        app.dependency_overrides.clear()


def test_knowledge_service_runs_existing_pipeline_for_airbus_safran_and_vinci(
    tmp_path: Path, monkeypatch
) -> None:
    from app import knowledge_analysis

    jobs = []
    for index, company in enumerate(("Airbus", "Safran", "Vinci"), 1):
        raw = tmp_path / f"{company}.pdf"
        pages = tmp_path / f"{company}-pages.jsonl"
        chunks = tmp_path / f"{company}-chunks.jsonl"
        raw.write_bytes(b"%PDF-fixture")
        pages.write_text("sentinel pages", encoding="utf-8")
        chunks.write_text("sentinel chunks", encoding="utf-8")
        jobs.append(SimpleNamespace(
            document=SimpleNamespace(
                document_id=f"doc-{index}", company=company, reporting_year=2025,
                document_type="FY financial report", original_filename=raw.name,
                status=SimpleNamespace(value="completed"),
            ),
            content_sha256=str(index) * 64,
            stored_filename=raw.name,
            pages_path=pages,
            chunks_path=chunks,
        ))

    class Documents:
        def list(self):
            return jobs

        def find_completed(self, company_id, year):
            return next(
                (item for item in jobs if item.document.company.casefold() == company_id and year == 2025),
                None,
            )

    calls: list[tuple[str, str, str]] = []
    monkeypatch.setattr(
        knowledge_analysis,
        "extract_statement_knowledge",
        lambda document, *args, **kwargs: (
            calls.append(("extract", document.company, kwargs["statement_type"].value))
            or SimpleNamespace(inventory=SimpleNamespace(company=document.company))
        ),
    )
    monkeypatch.setattr(
        knowledge_analysis,
        "map_statement_concepts",
        lambda inventory, *args, **kwargs: (
            calls.append(("map", inventory.company, "mapped"))
            or SimpleNamespace(result=object())
        ),
    )
    monkeypatch.setattr(
        knowledge_analysis,
        "qualify_statement_accounting_basis",
        lambda inventory, document, store: SimpleNamespace(qualification=object()),
    )
    monkeypatch.setattr(
        knowledge_analysis,
        "convert_mapping_run_to_financial_facts",
        lambda *args, **kwargs: SimpleNamespace(facts=(), issues=()),
    )
    monkeypatch.setattr(
        knowledge_analysis,
        "analyze_financials",
        lambda value, repository: response(value),
    )
    production = SimpleNamespace(coverage=lambda: {
        name.casefold(): (name, [2025]) for name in ("Airbus", "Safran", "Vinci")
    })
    service = KnowledgeAnalysisService(
        Documents(),
        knowledge_store=object(),
        production_repository_factory=lambda: production,
        embedding_factory=lambda: object(),
        vector_store_factory=lambda: object(),
        extractor_factory=lambda: object(),
        mapper_factory=lambda: object(),
    )

    result = service.run(AnalysisRequest(
        company_ids=["airbus", "safran", "vinci"],
        fiscal_years=[2025],
        metrics=["revenue"],
    ))

    assert result.status.value == "unavailable"
    from app.statement_models import StatementType
    assert calls == [
        item
        for company in ("Airbus", "Safran", "Vinci")
        for statement_type in StatementType
        for item in (("extract", company, statement_type.value), ("map", company, "mapped"))
    ]
    assert all(item.pages_path.read_text(encoding="utf-8") == "sentinel pages" for item in jobs)
    assert all(item.chunks_path.read_text(encoding="utf-8") == "sentinel chunks" for item in jobs)


def test_statement_failure_is_partial_without_exposing_provider_details(tmp_path: Path,
                                                                       monkeypatch) -> None:
    from app import knowledge_analysis
    from app.statement_models import StatementType

    document = SimpleNamespace(
        document=SimpleNamespace(document_id="doc-1", company="Airbus",
                                 reporting_year=2025, document_type="FY financial report",
                                 status=SimpleNamespace(value="completed")),
        stored_filename="report.pdf", pages_path=tmp_path / "pages.jsonl",
        chunks_path=tmp_path / "chunks.jsonl", content_sha256="a" * 64,
    )

    class Documents:
        def list(self):
            return [document]

        def find_completed(self, company_id, year):
            return document if (company_id, year) == ("airbus", 2025) else None

    def extract(_document, *args, **kwargs):
        if kwargs["statement_type"] == StatementType.CONSOLIDATED_BALANCE_SHEET:
            raise RuntimeError("provider response containing secret text")
        return SimpleNamespace(inventory=SimpleNamespace(company="Airbus"))

    monkeypatch.setattr(knowledge_analysis, "extract_statement_knowledge", extract)
    monkeypatch.setattr(knowledge_analysis, "map_statement_concepts",
                        lambda *args, **kwargs: SimpleNamespace(result=object()))
    monkeypatch.setattr(knowledge_analysis, "qualify_statement_accounting_basis",
                        lambda *args, **kwargs: SimpleNamespace(qualification=object()))
    monkeypatch.setattr(knowledge_analysis, "convert_mapping_run_to_financial_facts",
                        lambda *args, **kwargs: SimpleNamespace(facts=(), issues=()))
    monkeypatch.setattr(knowledge_analysis, "analyze_financials",
                        lambda value, repository: response(value).model_copy(
                            update={"status": AnalysisResultStatus.COMPLETE}))
    service = KnowledgeAnalysisService(
        Documents(), knowledge_store=object(),
        production_repository_factory=lambda: SimpleNamespace(),
        embedding_factory=lambda: object(), vector_store_factory=lambda: object(),
        extractor_factory=lambda: object(), mapper_factory=lambda: object(),
    )
    result = service.run(request())
    assert result.status == AnalysisResultStatus.PARTIAL
    failed = [warning for warning in result.warnings
              if warning.code == "knowledge_statement_stage_failed"]
    assert len(failed) == 1
    assert "consolidated_balance_sheet" in failed[0].message
    assert "provider response" not in failed[0].message
