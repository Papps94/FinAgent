"""Read-only presentation of stored statement inventories; never starts extraction."""

import sqlite3
from pathlib import Path

from pydantic import BaseModel

from app.fact_repository import company_id_for_name
from app.statement_models import StatementInventory


class StatementViews(BaseModel):
    statements: list[dict]


def read_statements(database: Path, company_id: str, reporting_year: int) -> StatementViews:
    if not database.is_file():
        return StatementViews(statements=[])
    # URI read-only mode also prevents accidental database creation or migration.
    connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "SELECT inventory_json FROM extraction_runs WHERE status = 'completed' "
            "AND inventory_json IS NOT NULL AND reporting_year = ? "
            "ORDER BY completed_at, created_at, run_id", (reporting_year,)
        ).fetchall()
    finally:
        connection.close()
    latest = {}
    for (payload,) in rows:
        inventory = StatementInventory.model_validate_json(payload)
        if company_id_for_name(inventory.company) != company_id:
            continue
        # Keep distinct documents separate; never silently combine restatements.
        latest[(inventory.document_id, inventory.statement_type)] = inventory
    fields = {
        "statement_id", "company", "reporting_year", "source_filename", "statement_type",
        "statement_title", "accounting_basis", "consolidation_scope", "default_currency",
        "default_scale", "validation_status", "validation_issues", "measures",
        "evidence_spans", "coverage", "page_start", "page_end",
    }
    return StatementViews(statements=[
        inventory.model_dump(mode="json", include=fields) for inventory in latest.values()
    ])
