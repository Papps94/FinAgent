"""Recent report jobs remain discoverable without starting generation."""

from fastapi.testclient import TestClient

from app.financial_report_jobs import ReportJobStore, ReportManager
from app.financial_report_models import ReportRequest
from app.main import app, get_report_manager


def test_recent_report_jobs_survive_store_reopen_and_are_listed_by_api(tmp_path):
    store = ReportJobStore(tmp_path / "jobs.sqlite3", tmp_path / "pdfs")
    first = store.create(ReportRequest(report_type="single_company", company_ids=["airbus"], fiscal_years=[2025]))
    second = store.create(ReportRequest(report_type="single_company", company_ids=["safran"], fiscal_years=[2025]))
    reopened = ReportManager(ReportJobStore(tmp_path / "jobs.sqlite3", tmp_path / "pdfs"))
    app.dependency_overrides[get_report_manager] = lambda: reopened
    try:
        response = TestClient(app).get("/reports")
        assert response.status_code == 200
        assert [item["report_id"] for item in response.json()] == [second.report_id, first.report_id]
        assert all(item["status"] == "queued" for item in response.json())
    finally:
        app.dependency_overrides.clear()
