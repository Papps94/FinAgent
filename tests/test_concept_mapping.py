from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.concept_definitions import INCOME_STATEMENT_CONCEPTS, catalog_for_statement_type, catalog_sha256
from app.concept_mapping import (
    MAPPING_INSTRUCTIONS,
    OpenAIConceptMapper,
    map_statement_concepts,
    validate_concept_mappings,
)
from app.concept_models import (
    ConceptMappingBatch,
    ConceptMappingCandidate,
    MappingConfidence,
    SemanticDecision,
)
from app.financial_facts import FinancialScale, PeriodType
from app.financial_knowledge_store import (
    KNOWLEDGE_DATABASE_SCHEMA_VERSION,
    FinancialKnowledgeStore,
)
from app.statement_models import (
    EvidenceRole,
    EvidenceSpanRecord,
    ExtractionCoverage,
    MeasurePresentation,
    ReportedAccountingBasis,
    ReportedAttribution,
    ReportedConsolidationScope,
    ReportedMeasureRecord,
    ReportedValueRecord,
    StatementInventory,
    StatementType,
    UnitKind,
    ValidationStatus,
)


def test_statement_catalogs_are_distinct_versioned_and_issuer_neutral() -> None:
    income = catalog_for_statement_type(StatementType.CONSOLIDATED_INCOME_STATEMENT)
    balance = catalog_for_statement_type(StatementType.CONSOLIDATED_BALANCE_SHEET)
    cash = catalog_for_statement_type(StatementType.CONSOLIDATED_CASH_FLOW_STATEMENT)
    assert income is INCOME_STATEMENT_CONCEPTS
    assert len({catalog.version for catalog in (income, balance, cash)}) == 3
    assert len({catalog_sha256(catalog) for catalog in (income, balance, cash)}) == 3
    assert {"total_assets", "current_assets", "current_liabilities"} <= {
        item.concept_id for item in balance.definitions
    }
    assert {"operating_cash_flow", "investing_cash_flow", "financing_cash_flow"} <= {
        item.concept_id for item in cash.definitions
    }
    assert all(statement_type in definition.statement_types
               for statement_type, catalog in (
                   (StatementType.CONSOLIDATED_BALANCE_SHEET, balance),
                   (StatementType.CONSOLIDATED_CASH_FLOW_STATEMENT, cash),
               ) for definition in catalog.definitions)


def reported_measure(
    identifier: str,
    label: str,
    row: int,
    *,
    presentation: MeasurePresentation = MeasurePresentation.PRIMARY_REPORTED,
    attribution: ReportedAttribution = ReportedAttribution.TOTAL,
    unit_kind: UnitKind = UnitKind.MONETARY,
    status: ValidationStatus = ValidationStatus.VALIDATED,
) -> tuple[ReportedMeasureRecord, EvidenceSpanRecord]:
    span_id = f"span-{identifier}"
    span = EvidenceSpanRecord(
        evidence_span_id=span_id,
        role=EvidenceRole.VALUE_ROW,
        chunk_id="chunk-1",
        page_start=1,
        page_end=1,
        line_start=row,
        line_end=row,
        exact_text=f"{label} 100 90",
        exact_text_sha256=(str(row) * 64)[:64],
    )
    measure = ReportedMeasureRecord(
        reported_measure_id=identifier,
        extractor_local_id=identifier,
        original_label=label,
        row_order=row,
        presentation=presentation,
        attribution=attribution,
        unit_kind=unit_kind,
        unit_label=None,
        currency="EUR",
        scale=(FinancialScale.UNIT if unit_kind == UnitKind.PER_SHARE else FinancialScale.MILLION),
        validation_status=status,
        evidence_span_ids=(span_id,),
        values=(
            ReportedValueRecord(
                reported_value_id=f"value-{identifier}",
                fiscal_year=2025,
                column_index=0,
                original_column_header="2025",
                raw_value_text="100",
                parsed_decimal="100",
                period_start=date(2025, 1, 1),
                period_end=date(2025, 12, 31),
                period_type=PeriodType.DURATION,
                currency="EUR",
                scale=FinancialScale.MILLION,
                validation_status=ValidationStatus.VALIDATED,
                evidence_span_id=span_id,
            ),
        ),
    )
    return measure, span


def inventory(*measures: ReportedMeasureRecord, spans: tuple[EvidenceSpanRecord, ...]) -> StatementInventory:
    return StatementInventory(
        run_id="extraction-run",
        cache_key="a" * 64,
        logical_statement_id="logical-statement",
        statement_id="statement-v2",
        document_id="document-1",
        document_content_sha256="b" * 64,
        artifact_sha256="c" * 64,
        company="Example",
        reporting_year=2025,
        document_type="FY financial report",
        source_filename="example.pdf",
        statement_type=StatementType.CONSOLIDATED_INCOME_STATEMENT,
        statement_title="Consolidated income statement",
        reporting_entity="Example Group",
        accounting_basis=ReportedAccountingBasis.IFRS,
        consolidation_scope=ReportedConsolidationScope.CONSOLIDATED,
        default_currency="EUR",
        default_scale=FinancialScale.MILLION,
        page_start=1,
        page_end=1,
        source_sha256="d" * 64,
        extractor_provider="fake",
        extractor_model="fake-extractor",
        extraction_schema_version="financial-statement-knowledge-v2",
        extraction_prompt_version="document-driven-income-statement-v1",
        validation_status=ValidationStatus.VALIDATED,
        evidence_spans=spans,
        measures=measures,
        coverage=ExtractionCoverage(
            candidate_numeric_rows=len(measures),
            extracted_numeric_rows=len(measures),
            coverage_ratio=1,
        ),
    )


def decision(
    measure_id: str,
    concept_id: str | None,
    span_id: str,
    *,
    semantic_decision: SemanticDecision = SemanticDecision.EQUIVALENT,
    alternatives: tuple[str, ...] = (),
) -> ConceptMappingCandidate:
    return ConceptMappingCandidate(
        reported_measure_id=measure_id,
        decision=semantic_decision,
        concept_id=concept_id,
        alternative_concept_ids=alternatives,
        confidence=MappingConfidence.HIGH,
        explanation="The accounting meaning and statement context match.",
        evidence_span_ids=(span_id,),
    )


def test_catalog_preserves_required_semantic_distinctions_without_issuer_rules() -> None:
    definitions = {item.concept_id: item for item in INCOME_STATEMENT_CONCEPTS.definitions}
    assert definitions["revenue"].distinctions == ("total_revenue", "other_income")
    assert "net_income_attributable_owners" in definitions["net_income_total"].distinctions
    assert "operating_profit" in definitions["recurring_operating_profit"].distinctions
    serialized = INCOME_STATEMENT_CONCEPTS.model_dump_json().casefold()
    assert all(issuer not in serialized for issuer in ("airbus", "safran", "vinci"))
    assert len(catalog_sha256()) == 64


def test_unfamiliar_label_can_map_by_meaning_without_a_label_rule() -> None:
    measure, span = reported_measure("m1", "Result from core activities", 1)
    source = inventory(measure, spans=(span,))
    result = validate_concept_mappings(
        ConceptMappingBatch(
            statement_id=source.statement_id,
            mappings=(decision("m1", "operating_profit", span.evidence_span_id),),
        ),
        source,
        INCOME_STATEMENT_CONCEPTS,
        mapper_provider="fake",
        mapper_model="fake-model",
    )
    assert result.mappings[0].validation_status == ValidationStatus.VALIDATED
    assert result.mappings[0].concept_id == "operating_profit"


@pytest.mark.parametrize(
    ("presentation", "attribution", "claimed_concept", "expected_issue"),
    [
        (
            MeasurePresentation.PRIMARY_REPORTED,
            ReportedAttribution.OWNERS_OF_PARENT,
            "net_income_total",
            "attribution_incompatible_with_concept",
        ),
        (
            MeasurePresentation.RECURRING,
            ReportedAttribution.TOTAL,
            "operating_profit",
            "presentation_incompatible_with_concept",
        ),
        (
            MeasurePresentation.OTHER,
            ReportedAttribution.NOT_APPLICABLE,
            "revenue",
            "presentation_incompatible_with_concept",
        ),
    ],
)
def test_python_preserves_net_income_operating_and_revenue_distinctions(
    presentation: MeasurePresentation,
    attribution: ReportedAttribution,
    claimed_concept: str,
    expected_issue: str,
) -> None:
    measure, span = reported_measure(
        "m1", "Issuer wording", 1, presentation=presentation, attribution=attribution
    )
    source = inventory(measure, spans=(span,))
    result = validate_concept_mappings(
        ConceptMappingBatch(
            statement_id=source.statement_id,
            mappings=(decision("m1", claimed_concept, span.evidence_span_id),),
        ),
        source,
        INCOME_STATEMENT_CONCEPTS,
        mapper_provider="fake",
        mapper_model="fake-model",
    )
    mapping = result.mappings[0]
    assert mapping.validation_status == ValidationStatus.REVIEW_REQUIRED
    assert expected_issue in mapping.validation_issues


def test_ambiguity_is_preserved_and_fabricated_evidence_is_rejected() -> None:
    first, first_span = reported_measure("m1", "Operating result", 1)
    second, second_span = reported_measure("m2", "Profit", 2)
    source = inventory(first, second, spans=(first_span, second_span))
    batch = ConceptMappingBatch(
        statement_id=source.statement_id,
        mappings=(
            decision(
                "m1",
                None,
                first_span.evidence_span_id,
                semantic_decision=SemanticDecision.AMBIGUOUS,
                alternatives=("operating_profit", "recurring_operating_profit"),
            ),
            decision("m2", "profit_before_tax", "fabricated-span"),
        ),
    )
    result = validate_concept_mappings(
        batch,
        source,
        INCOME_STATEMENT_CONCEPTS,
        mapper_provider="fake",
        mapper_model="fake-model",
    )
    assert result.mappings[0].validation_status == ValidationStatus.REVIEW_REQUIRED
    assert result.mappings[1].validation_status == ValidationStatus.REJECTED
    assert "evidence_span_not_found" in result.mappings[1].validation_issues


class FakeMapper:
    provider_name = "fake"
    model_name = "semantic-test-model"
    last_usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}

    def __init__(self, batch: ConceptMappingBatch) -> None:
        self.batch = batch
        self.calls = 0

    def map(self, source: StatementInventory, catalog: object) -> ConceptMappingBatch:
        self.calls += 1
        return self.batch


def test_sqlite_migration_persistence_and_cache_are_idempotent(tmp_path: Path) -> None:
    measure, span = reported_measure("m1", "Result from core activities", 1)
    source = inventory(measure, spans=(span,))
    store = FinancialKnowledgeStore(tmp_path / "knowledge.sqlite3")
    assert store.save_inventory(source)
    assert store.latest_inventory(company="Example", reporting_year=2025,
                                  statement_type=StatementType.CONSOLIDATED_INCOME_STATEMENT) is not None
    assert store.latest_inventory(company="Example", reporting_year=2025,
                                  statement_type=StatementType.CONSOLIDATED_BALANCE_SHEET) is None
    with sqlite3.connect(store.database_path) as connection:
        connection.execute(
            "UPDATE knowledge_metadata SET value = 'financial-knowledge-sqlite-v1' WHERE key = 'schema_version'"
        )
    store.initialize()
    with sqlite3.connect(store.database_path) as connection:
        version = connection.execute(
            "SELECT value FROM knowledge_metadata WHERE key = 'schema_version'"
        ).fetchone()[0]
    assert version == KNOWLEDGE_DATABASE_SCHEMA_VERSION

    batch = ConceptMappingBatch(
        statement_id=source.statement_id,
        mappings=(decision("m1", "operating_profit", span.evidence_span_id),),
    )
    mapper = FakeMapper(batch)
    first = map_statement_concepts(source, mapper, store)
    second = map_statement_concepts(source, mapper, store)
    assert first.persisted and not first.cache_hit
    assert second.cache_hit and not second.persisted
    assert mapper.calls == 1
    counts = store.table_counts()
    assert counts["concept_catalogs"] == 1
    assert counts["concept_definitions"] == len(INCOME_STATEMENT_CONCEPTS.definitions)
    assert counts["concept_mapping_runs"] == 1
    assert counts["reported_measure_concept_mappings"] == 1


def test_openai_mapper_uses_structured_output_and_accounting_prompt() -> None:
    measure, span = reported_measure("m1", "Result from core activities", 1)
    source = inventory(measure, spans=(span,))
    batch = ConceptMappingBatch(
        statement_id=source.statement_id,
        mappings=(decision("m1", "operating_profit", span.evidence_span_id),),
    )
    client = Mock()
    client.responses.parse.return_value = SimpleNamespace(
        output_parsed=batch,
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
            input_tokens_details=SimpleNamespace(cached_tokens=0, cache_write_tokens=0),
        ),
    )
    mapper = OpenAIConceptMapper(client=client, model_name="test-model")
    assert mapper.map(source, INCOME_STATEMENT_CONCEPTS) == batch
    request = client.responses.parse.call_args.kwargs
    assert request["text_format"] is ConceptMappingBatch
    assert request["store"] is False
    normalized_prompt = " ".join(MAPPING_INSTRUCTIONS.split())
    assert "not from a simple label" in normalized_prompt
    assert "total net income" in MAPPING_INSTRUCTIONS
