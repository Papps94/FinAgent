"""Independent SQLite persistence for document-driven financial knowledge."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from app.accounting_basis_models import AccountingBasisQualification
from app.concept_models import ConceptMappingRun, FinancialConceptCatalog
from app.statement_models import StatementInventory, StatementType


KNOWLEDGE_DATABASE_SCHEMA_VERSION = "financial-knowledge-sqlite-v3"
_COMPATIBLE_SCHEMA_VERSIONS = {
    "financial-knowledge-sqlite-v1",
    "financial-knowledge-sqlite-v2",
    KNOWLEDGE_DATABASE_SCHEMA_VERSION,
}


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


class FinancialKnowledgeStore:
    """Transactional store isolated from production ``facts.jsonl`` files."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS knowledge_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS extraction_runs (
                    run_id TEXT PRIMARY KEY,
                    cache_key TEXT NOT NULL UNIQUE,
                    document_id TEXT NOT NULL,
                    document_content_sha256 TEXT NOT NULL,
                    artifact_sha256 TEXT NOT NULL,
                    company TEXT NOT NULL,
                    reporting_year INTEGER NOT NULL,
                    statement_type TEXT NOT NULL,
                    extractor_provider TEXT NOT NULL,
                    extractor_model TEXT NOT NULL,
                    extraction_schema_version TEXT NOT NULL,
                    extraction_prompt_version TEXT NOT NULL,
                    status TEXT NOT NULL,
                    validation_status TEXT,
                    coverage_candidate_rows INTEGER,
                    coverage_extracted_rows INTEGER,
                    usage_json TEXT NOT NULL DEFAULT '{}',
                    issues_json TEXT NOT NULL DEFAULT '[]',
                    inventory_json TEXT,
                    created_at TEXT NOT NULL,
                    completed_at TEXT
                );
                CREATE INDEX IF NOT EXISTS extraction_runs_document_idx
                    ON extraction_runs(document_id, statement_type, created_at);
                CREATE TABLE IF NOT EXISTS financial_statements (
                    statement_id TEXT PRIMARY KEY,
                    logical_statement_id TEXT NOT NULL,
                    run_id TEXT NOT NULL UNIQUE,
                    document_id TEXT NOT NULL,
                    company TEXT NOT NULL,
                    reporting_year INTEGER NOT NULL,
                    document_type TEXT NOT NULL,
                    source_filename TEXT NOT NULL,
                    statement_type TEXT NOT NULL,
                    statement_title TEXT NOT NULL,
                    reporting_entity TEXT NOT NULL,
                    accounting_basis TEXT NOT NULL,
                    consolidation_scope TEXT NOT NULL,
                    default_currency TEXT,
                    default_scale TEXT,
                    page_start INTEGER NOT NULL,
                    page_end INTEGER NOT NULL,
                    source_sha256 TEXT NOT NULL,
                    validation_status TEXT NOT NULL,
                    validation_issues_json TEXT NOT NULL,
                    FOREIGN KEY(run_id) REFERENCES extraction_runs(run_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS financial_statements_lookup_idx
                    ON financial_statements(company, reporting_year, statement_type);
                CREATE TABLE IF NOT EXISTS source_evidence_spans (
                    evidence_span_id TEXT PRIMARY KEY,
                    statement_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    chunk_id TEXT,
                    page_start INTEGER NOT NULL,
                    page_end INTEGER NOT NULL,
                    line_start INTEGER NOT NULL,
                    line_end INTEGER NOT NULL,
                    exact_text TEXT NOT NULL,
                    exact_text_sha256 TEXT NOT NULL,
                    FOREIGN KEY(statement_id) REFERENCES financial_statements(statement_id)
                        ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS reported_measures (
                    reported_measure_id TEXT PRIMARY KEY,
                    statement_id TEXT NOT NULL,
                    extractor_local_id TEXT NOT NULL,
                    original_label TEXT NOT NULL,
                    row_order INTEGER NOT NULL,
                    presentation TEXT NOT NULL,
                    attribution TEXT NOT NULL,
                    unit_kind TEXT NOT NULL,
                    unit_label TEXT,
                    currency TEXT,
                    scale TEXT,
                    characteristics_json TEXT NOT NULL,
                    validation_status TEXT NOT NULL,
                    validation_issues_json TEXT NOT NULL,
                    ambiguity_reason TEXT,
                    evidence_span_ids_json TEXT NOT NULL,
                    FOREIGN KEY(statement_id) REFERENCES financial_statements(statement_id)
                        ON DELETE CASCADE,
                    UNIQUE(statement_id, extractor_local_id),
                    UNIQUE(statement_id, row_order, original_label)
                );
                CREATE TABLE IF NOT EXISTS reported_values (
                    reported_value_id TEXT PRIMARY KEY,
                    reported_measure_id TEXT NOT NULL,
                    fiscal_year INTEGER NOT NULL,
                    column_index INTEGER NOT NULL,
                    original_column_header TEXT NOT NULL,
                    raw_value_text TEXT NOT NULL,
                    parsed_decimal TEXT,
                    period_start TEXT NOT NULL,
                    period_end TEXT NOT NULL,
                    period_type TEXT NOT NULL,
                    currency TEXT,
                    scale TEXT,
                    validation_status TEXT NOT NULL,
                    validation_issues_json TEXT NOT NULL,
                    evidence_span_id TEXT NOT NULL,
                    FOREIGN KEY(reported_measure_id) REFERENCES reported_measures(reported_measure_id)
                        ON DELETE CASCADE,
                    FOREIGN KEY(evidence_span_id) REFERENCES source_evidence_spans(evidence_span_id),
                    UNIQUE(reported_measure_id, fiscal_year, column_index)
                );
                CREATE TABLE IF NOT EXISTS measure_relationships (
                    relationship_id TEXT PRIMARY KEY,
                    statement_id TEXT NOT NULL,
                    source_measure_id TEXT NOT NULL,
                    target_measure_id TEXT NOT NULL,
                    relationship_type TEXT NOT NULL,
                    explanation TEXT NOT NULL,
                    validation_status TEXT NOT NULL,
                    validation_issues_json TEXT NOT NULL,
                    evidence_span_ids_json TEXT NOT NULL,
                    FOREIGN KEY(statement_id) REFERENCES financial_statements(statement_id)
                        ON DELETE CASCADE,
                    FOREIGN KEY(source_measure_id) REFERENCES reported_measures(reported_measure_id),
                    FOREIGN KEY(target_measure_id) REFERENCES reported_measures(reported_measure_id)
                );
                CREATE TABLE IF NOT EXISTS concept_catalogs (
                    catalog_version TEXT PRIMARY KEY,
                    catalog_sha256 TEXT NOT NULL UNIQUE,
                    catalog_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS concept_definitions (
                    catalog_version TEXT NOT NULL,
                    concept_id TEXT NOT NULL,
                    definition_json TEXT NOT NULL,
                    PRIMARY KEY(catalog_version, concept_id),
                    FOREIGN KEY(catalog_version) REFERENCES concept_catalogs(catalog_version)
                        ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS concept_mapping_runs (
                    mapping_run_id TEXT PRIMARY KEY,
                    cache_key TEXT NOT NULL UNIQUE,
                    statement_id TEXT NOT NULL,
                    statement_source_sha256 TEXT NOT NULL,
                    company TEXT NOT NULL,
                    reporting_year INTEGER NOT NULL,
                    catalog_version TEXT NOT NULL,
                    catalog_sha256 TEXT NOT NULL,
                    mapper_provider TEXT NOT NULL,
                    mapper_model TEXT NOT NULL,
                    mapping_schema_version TEXT NOT NULL,
                    mapping_prompt_version TEXT NOT NULL,
                    status TEXT NOT NULL,
                    validation_status TEXT,
                    usage_json TEXT NOT NULL DEFAULT '{}',
                    issues_json TEXT NOT NULL DEFAULT '[]',
                    result_json TEXT,
                    created_at TEXT NOT NULL,
                    completed_at TEXT,
                    FOREIGN KEY(statement_id) REFERENCES financial_statements(statement_id),
                    FOREIGN KEY(catalog_version) REFERENCES concept_catalogs(catalog_version)
                );
                CREATE INDEX IF NOT EXISTS concept_mapping_runs_statement_idx
                    ON concept_mapping_runs(statement_id, catalog_version, created_at);
                CREATE TABLE IF NOT EXISTS reported_measure_concept_mappings (
                    mapping_id TEXT PRIMARY KEY,
                    mapping_run_id TEXT NOT NULL,
                    reported_measure_id TEXT NOT NULL,
                    concept_id TEXT,
                    semantic_decision TEXT NOT NULL,
                    alternative_concept_ids_json TEXT NOT NULL,
                    confidence TEXT NOT NULL,
                    explanation TEXT NOT NULL,
                    evidence_span_ids_json TEXT NOT NULL,
                    validation_status TEXT NOT NULL,
                    validation_issues_json TEXT NOT NULL,
                    FOREIGN KEY(mapping_run_id) REFERENCES concept_mapping_runs(mapping_run_id)
                        ON DELETE CASCADE,
                    FOREIGN KEY(reported_measure_id) REFERENCES reported_measures(reported_measure_id),
                    UNIQUE(mapping_run_id, reported_measure_id)
                );
                CREATE TABLE IF NOT EXISTS accounting_basis_qualification_runs (
                    qualification_id TEXT PRIMARY KEY,
                    cache_key TEXT NOT NULL UNIQUE,
                    statement_id TEXT NOT NULL,
                    statement_source_sha256 TEXT NOT NULL,
                    company TEXT NOT NULL,
                    reporting_year INTEGER NOT NULL,
                    accounting_basis TEXT NOT NULL,
                    qualifier_version TEXT NOT NULL,
                    validation_status TEXT NOT NULL,
                    issues_json TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(statement_id) REFERENCES financial_statements(statement_id)
                );
                CREATE INDEX IF NOT EXISTS accounting_basis_qualification_statement_idx
                    ON accounting_basis_qualification_runs(
                        statement_id, validation_status, created_at
                    );
                """
            )
            existing = connection.execute(
                "SELECT value FROM knowledge_metadata WHERE key = 'schema_version'"
            ).fetchone()
            if existing is not None and existing["value"] not in _COMPATIBLE_SCHEMA_VERSIONS:
                raise RuntimeError("The financial knowledge database schema is incompatible")
            connection.execute(
                """
                INSERT INTO knowledge_metadata(key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                ("schema_version", KNOWLEDGE_DATABASE_SCHEMA_VERSION),
            )

    def find_cached(self, cache_key: str) -> StatementInventory | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT inventory_json FROM extraction_runs
                WHERE cache_key = ? AND status = 'completed'
                """,
                (cache_key,),
            ).fetchone()
        if row is None or not row["inventory_json"]:
            return None
        return StatementInventory.model_validate_json(row["inventory_json"])

    def save_inventory(self, inventory: StatementInventory) -> bool:
        """Persist a complete inventory atomically; return false for a cache hit."""

        self.initialize()
        now = _utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT status FROM extraction_runs WHERE cache_key = ?",
                (inventory.cache_key,),
            ).fetchone()
            if existing is not None:
                if existing["status"] == "completed":
                    return False
                connection.execute(
                    "DELETE FROM extraction_runs WHERE cache_key = ?",
                    (inventory.cache_key,),
                )

            connection.execute(
                """
                INSERT INTO extraction_runs(
                    run_id, cache_key, document_id, document_content_sha256,
                    artifact_sha256, company, reporting_year, statement_type,
                    extractor_provider, extractor_model, extraction_schema_version,
                    extraction_prompt_version, status, validation_status,
                    coverage_candidate_rows, coverage_extracted_rows, usage_json,
                    issues_json, inventory_json, created_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'completed', ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    inventory.run_id,
                    inventory.cache_key,
                    inventory.document_id,
                    inventory.document_content_sha256,
                    inventory.artifact_sha256,
                    inventory.company,
                    inventory.reporting_year,
                    inventory.statement_type.value,
                    inventory.extractor_provider,
                    inventory.extractor_model,
                    inventory.extraction_schema_version,
                    inventory.extraction_prompt_version,
                    inventory.validation_status.value,
                    inventory.coverage.candidate_numeric_rows,
                    inventory.coverage.extracted_numeric_rows,
                    json.dumps(inventory.usage, sort_keys=True),
                    json.dumps(list(inventory.validation_issues), ensure_ascii=False),
                    inventory.model_dump_json(),
                    now,
                    now,
                ),
            )
            connection.execute(
                """
                INSERT INTO financial_statements VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    inventory.statement_id,
                    inventory.logical_statement_id,
                    inventory.run_id,
                    inventory.document_id,
                    inventory.company,
                    inventory.reporting_year,
                    inventory.document_type,
                    inventory.source_filename,
                    inventory.statement_type.value,
                    inventory.statement_title,
                    inventory.reporting_entity,
                    inventory.accounting_basis.value,
                    inventory.consolidation_scope.value,
                    inventory.default_currency,
                    inventory.default_scale.value if inventory.default_scale else None,
                    inventory.page_start,
                    inventory.page_end,
                    inventory.source_sha256,
                    inventory.validation_status.value,
                    json.dumps(list(inventory.validation_issues), ensure_ascii=False),
                ),
            )
            connection.executemany(
                """
                INSERT INTO source_evidence_spans VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        span.evidence_span_id,
                        inventory.statement_id,
                        span.role.value,
                        span.chunk_id,
                        span.page_start,
                        span.page_end,
                        span.line_start,
                        span.line_end,
                        span.exact_text,
                        span.exact_text_sha256,
                    )
                    for span in inventory.evidence_spans
                ],
            )
            for measure in inventory.measures:
                connection.execute(
                    """
                    INSERT INTO reported_measures VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        measure.reported_measure_id,
                        inventory.statement_id,
                        measure.extractor_local_id,
                        measure.original_label,
                        measure.row_order,
                        measure.presentation.value,
                        measure.attribution.value,
                        measure.unit_kind.value,
                        measure.unit_label,
                        measure.currency,
                        measure.scale.value if measure.scale else None,
                        json.dumps(
                            [item.model_dump(mode="json") for item in measure.characteristics],
                            ensure_ascii=False,
                            sort_keys=True,
                        ),
                        measure.validation_status.value,
                        json.dumps(list(measure.validation_issues), ensure_ascii=False),
                        measure.ambiguity_reason,
                        json.dumps(list(measure.evidence_span_ids)),
                    ),
                )
                connection.executemany(
                    """
                    INSERT INTO reported_values VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    [
                        (
                            value.reported_value_id,
                            measure.reported_measure_id,
                            value.fiscal_year,
                            value.column_index,
                            value.original_column_header,
                            value.raw_value_text,
                            value.parsed_decimal,
                            value.period_start.isoformat(),
                            value.period_end.isoformat(),
                            value.period_type.value,
                            value.currency,
                            value.scale.value if value.scale else None,
                            value.validation_status.value,
                            json.dumps(list(value.validation_issues), ensure_ascii=False),
                            value.evidence_span_id,
                        )
                        for value in measure.values
                    ],
                )
            connection.executemany(
                """
                INSERT INTO measure_relationships VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        relationship.relationship_id,
                        inventory.statement_id,
                        relationship.source_measure_id,
                        relationship.target_measure_id,
                        relationship.relationship_type,
                        relationship.explanation,
                        relationship.validation_status.value,
                        json.dumps(list(relationship.validation_issues), ensure_ascii=False),
                        json.dumps(list(relationship.evidence_span_ids)),
                    )
                    for relationship in inventory.relationships
                ],
            )
        return True

    def record_failure(
        self,
        *,
        run_id: str,
        cache_key: str,
        document_id: str,
        document_content_sha256: str,
        artifact_sha256: str,
        company: str,
        reporting_year: int,
        statement_type: str,
        extractor_provider: str,
        extractor_model: str,
        extraction_schema_version: str,
        extraction_prompt_version: str,
        issue: str,
    ) -> None:
        """Record a safe failure without exposing source text or provider data."""

        self.initialize()
        now = _utc_now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO extraction_runs(
                    run_id, cache_key, document_id, document_content_sha256,
                    artifact_sha256, company, reporting_year, statement_type,
                    extractor_provider, extractor_model, extraction_schema_version,
                    extraction_prompt_version, status, issues_json, created_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'failed', ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    status = 'failed', issues_json = excluded.issues_json,
                    completed_at = excluded.completed_at
                """,
                (
                    run_id,
                    cache_key,
                    document_id,
                    document_content_sha256,
                    artifact_sha256,
                    company,
                    reporting_year,
                    statement_type,
                    extractor_provider,
                    extractor_model,
                    extraction_schema_version,
                    extraction_prompt_version,
                    json.dumps([issue]),
                    now,
                    now,
                ),
            )

    def list_inventories(
        self, *, company: str | None = None, reporting_year: int | None = None
    ) -> list[StatementInventory]:
        conditions = ["status = 'completed'", "inventory_json IS NOT NULL"]
        values: list[object] = []
        if company is not None:
            conditions.append("lower(company) = lower(?)")
            values.append(company)
        if reporting_year is not None:
            conditions.append("reporting_year = ?")
            values.append(reporting_year)
        query = (
            "SELECT inventory_json FROM extraction_runs WHERE "
            + " AND ".join(conditions)
            + " ORDER BY company, reporting_year, created_at"
        )
        with self._connect() as connection:
            rows = connection.execute(query, values).fetchall()
        return [
            StatementInventory.model_validate_json(row["inventory_json"])
            for row in rows
        ]

    def latest_inventory(
        self, *, company: str, reporting_year: int,
        statement_type: StatementType | None = None,
    ) -> StatementInventory | None:
        """Return the newest completed inventory, optionally scoped to a statement."""

        self.initialize()
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT inventory_json FROM extraction_runs
                WHERE status = 'completed' AND inventory_json IS NOT NULL
                  AND lower(company) = lower(?) AND reporting_year = ?
                  AND (? IS NULL OR statement_type = ?)
                ORDER BY completed_at DESC, created_at DESC
                LIMIT 1
                """,
                (company, reporting_year,
                 statement_type.value if statement_type else None,
                 statement_type.value if statement_type else None),
            ).fetchone()
        if row is None:
            return None
        return StatementInventory.model_validate_json(row["inventory_json"])

    def inventory_by_statement_id(self, statement_id: str) -> StatementInventory | None:
        """Return the exact versioned inventory referenced by a downstream run."""

        self.initialize()
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT extraction_runs.inventory_json
                FROM financial_statements
                JOIN extraction_runs USING(run_id)
                WHERE financial_statements.statement_id = ?
                  AND extraction_runs.status = 'completed'
                """,
                (statement_id,),
            ).fetchone()
        if row is None or not row["inventory_json"]:
            return None
        return StatementInventory.model_validate_json(row["inventory_json"])

    def find_cached_accounting_basis_qualification(
        self, cache_key: str
    ) -> AccountingBasisQualification | None:
        self.initialize()
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT result_json FROM accounting_basis_qualification_runs
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        return AccountingBasisQualification.model_validate_json(row["result_json"])

    def save_accounting_basis_qualification(
        self, qualification: AccountingBasisQualification
    ) -> bool:
        """Append one qualification atomically; return false for a cache hit."""

        self.initialize()
        now = _utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                """
                SELECT qualification_id FROM accounting_basis_qualification_runs
                WHERE cache_key = ?
                """,
                (qualification.cache_key,),
            ).fetchone()
            if existing is not None:
                return False
            connection.execute(
                """
                INSERT INTO accounting_basis_qualification_runs(
                    qualification_id, cache_key, statement_id,
                    statement_source_sha256, company, reporting_year,
                    accounting_basis, qualifier_version, validation_status,
                    issues_json, result_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    qualification.qualification_id,
                    qualification.cache_key,
                    qualification.statement_id,
                    qualification.statement_source_sha256,
                    qualification.company,
                    qualification.reporting_year,
                    qualification.accounting_basis.value,
                    qualification.qualifier_version,
                    qualification.validation_status.value,
                    json.dumps(list(qualification.validation_issues)),
                    qualification.model_dump_json(),
                    now,
                ),
            )
        return True

    def latest_validated_accounting_basis_qualification(
        self, statement_id: str
    ) -> AccountingBasisQualification | None:
        """Return the newest validated qualification for an exact statement."""

        self.initialize()
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT result_json FROM accounting_basis_qualification_runs
                WHERE statement_id = ? AND validation_status = 'validated'
                ORDER BY created_at DESC, qualification_id DESC
                LIMIT 1
                """,
                (statement_id,),
            ).fetchone()
        if row is None:
            return None
        return AccountingBasisQualification.model_validate_json(row["result_json"])

    def find_cached_concept_mapping(self, cache_key: str) -> ConceptMappingRun | None:
        self.initialize()
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT result_json FROM concept_mapping_runs
                WHERE cache_key = ? AND status = 'completed'
                """,
                (cache_key,),
            ).fetchone()
        if row is None or not row["result_json"]:
            return None
        return ConceptMappingRun.model_validate_json(row["result_json"])

    def save_concept_mapping(
        self,
        catalog: FinancialConceptCatalog,
        catalog_hash: str,
        result: ConceptMappingRun,
    ) -> bool:
        """Atomically persist a catalog and mapping run; return false on cache hit."""

        self.initialize()
        now = _utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing_catalog = connection.execute(
                "SELECT catalog_sha256 FROM concept_catalogs WHERE catalog_version = ?",
                (catalog.version,),
            ).fetchone()
            if existing_catalog is not None and existing_catalog["catalog_sha256"] != catalog_hash:
                raise RuntimeError("concept catalog version already exists with different content")
            connection.execute(
                """
                INSERT OR IGNORE INTO concept_catalogs(
                    catalog_version, catalog_sha256, catalog_json, created_at
                ) VALUES (?, ?, ?, ?)
                """,
                (catalog.version, catalog_hash, catalog.model_dump_json(), now),
            )
            connection.executemany(
                """
                INSERT OR IGNORE INTO concept_definitions(
                    catalog_version, concept_id, definition_json
                ) VALUES (?, ?, ?)
                """,
                [
                    (catalog.version, definition.concept_id, definition.model_dump_json())
                    for definition in catalog.definitions
                ],
            )
            existing = connection.execute(
                "SELECT status FROM concept_mapping_runs WHERE cache_key = ?",
                (result.cache_key,),
            ).fetchone()
            if existing is not None and existing["status"] == "completed":
                return False
            if existing is not None:
                connection.execute(
                    "DELETE FROM concept_mapping_runs WHERE cache_key = ?",
                    (result.cache_key,),
                )
            connection.execute(
                """
                INSERT INTO concept_mapping_runs VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'completed', ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    result.run_id,
                    result.cache_key,
                    result.statement_id,
                    result.statement_source_sha256,
                    result.company,
                    result.reporting_year,
                    result.catalog_version,
                    result.catalog_sha256,
                    result.mapper_provider,
                    result.mapper_model,
                    result.mapping_schema_version,
                    result.mapping_prompt_version,
                    result.validation_status.value,
                    json.dumps(result.usage, sort_keys=True),
                    json.dumps(list(result.validation_issues), ensure_ascii=False),
                    result.model_dump_json(),
                    now,
                    now,
                ),
            )
            connection.executemany(
                """
                INSERT INTO reported_measure_concept_mappings VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                [
                    (
                        mapping.mapping_id,
                        result.run_id,
                        mapping.reported_measure_id,
                        mapping.concept_id,
                        mapping.decision.value,
                        json.dumps(list(mapping.alternative_concept_ids)),
                        mapping.confidence.value,
                        mapping.explanation,
                        json.dumps(list(mapping.evidence_span_ids)),
                        mapping.validation_status.value,
                        json.dumps(list(mapping.validation_issues), ensure_ascii=False),
                    )
                    for mapping in result.mappings
                ],
            )
        return True

    def list_concept_mappings(
        self, *, company: str | None = None, reporting_year: int | None = None
    ) -> list[ConceptMappingRun]:
        self.initialize()
        conditions = ["status = 'completed'", "result_json IS NOT NULL"]
        values: list[object] = []
        if company is not None:
            conditions.append("lower(company) = lower(?)")
            values.append(company)
        if reporting_year is not None:
            conditions.append("reporting_year = ?")
            values.append(reporting_year)
        query = (
            "SELECT result_json FROM concept_mapping_runs WHERE "
            + " AND ".join(conditions)
            + " ORDER BY company, reporting_year, created_at"
        )
        with self._connect() as connection:
            rows = connection.execute(query, values).fetchall()
        return [ConceptMappingRun.model_validate_json(row["result_json"]) for row in rows]

    def table_counts(self) -> dict[str, int]:
        tables = (
            "extraction_runs",
            "financial_statements",
            "source_evidence_spans",
            "reported_measures",
            "reported_values",
            "measure_relationships",
            "concept_catalogs",
            "concept_definitions",
            "concept_mapping_runs",
            "reported_measure_concept_mappings",
        )
        with self._connect() as connection:
            return {
                table: int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
                for table in tables
            }
