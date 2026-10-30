from pathlib import Path

from fastapi.testclient import TestClient

from app.analysis_statements import read_statements
from app.financial_knowledge_store import FinancialKnowledgeStore
from app.statement_validation import validate_statement_extraction
from test_statement_knowledge import batch_for, measure, synthetic_context, value


def inventory(model="fake"):
    return validate_statement_extraction(
        batch_for((measure("m1", "Revenue", 1, 4,
                           (value(2024, 0, "190"), value(2025, 1, "210"))),)),
        synthetic_context(["Revenue 190 210"]),
        extractor_provider="fake", extractor_model=model,
    )


def test_missing_database_is_not_created(tmp_path: Path):
    path = tmp_path / "absent.sqlite3"
    assert read_statements(path, "example", 2025).statements == []
    assert not path.exists()


def test_latest_inventory_preserves_evidence_without_writes(tmp_path: Path):
    path = tmp_path / "knowledge.sqlite3"
    store = FinancialKnowledgeStore(path)
    old = inventory()
    store.save_inventory(old)
    latest = inventory("new-model").model_copy(update={"statement_title": "Latest statement"})
    store.save_inventory(latest)
    before = path.read_bytes()
    result = read_statements(path, "example", 2025)
    assert len(result.statements) == 1
    statement = result.statements[0]
    assert statement["statement_title"] == "Latest statement"
    assert statement["measures"][0]["values"][0]["parsed_decimal"] == "190"
    assert statement["evidence_spans"]
    assert "usage" not in statement and "extractor_model" not in statement
    assert read_statements(path, "other", 2025).statements == []
    assert read_statements(path, "example", 2024).statements == []
    assert path.read_bytes() == before


def test_statement_endpoint_is_read_only_and_errors_are_safe(tmp_path, monkeypatch):
    import app.main as main
    path = tmp_path / "knowledge.sqlite3"
    FinancialKnowledgeStore(path).save_inventory(inventory())
    monkeypatch.setattr(main, "DEFAULT_KNOWLEDGE_DATABASE", path)
    client = TestClient(main.app)
    response = client.get("/analysis/statements?company_id=example&reporting_year=2025")
    assert response.status_code == 200
    assert response.json()["statements"][0]["company"] == "Example"
    def fail(*args):
        raise RuntimeError("private provider detail")
    monkeypatch.setattr(main, "read_statements", fail)
    response = client.get("/analysis/statements?company_id=example&reporting_year=2025")
    assert response.status_code == 503
    assert "private" not in response.text
