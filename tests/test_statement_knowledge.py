from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import pytest

from app.financial_facts import FinancialScale, PeriodType
from app.financial_knowledge_store import FinancialKnowledgeStore
from app.retrieval import RetrievalResult
from app.statement_context import (
    StatementDocument,
    reconstruct_income_statement_context,
)
from app.statement_extraction import extract_statement_knowledge, inventory_payload
from app.statement_models import (
    MeasurePresentation,
    MeasureRelationshipCandidate,
    ReportedAccountingBasis,
    ReportedAttribution,
    ReportedConsolidationScope,
    ReportedMeasureCandidate,
    ReportedValueCandidate,
    SourceLine,
    StatementContext,
    StatementExtractionBatch,
    StatementType,
    UnitKind,
    ValidationStatus,
)
from app.statement_validation import validate_statement_extraction


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("company", "filename", "pages", "chunks", "statement_type", "expected_page", "expected_row"),
    [
        ("Airbus", "airbus_fy_2025_financial_statements.pdf", "data/processed/airbus/2025/pages.jsonl", "data/processed/airbus/2025/chunks.jsonl", StatementType.CONSOLIDATED_BALANCE_SHEET, 6, "Total assets"),
        ("Airbus", "airbus_fy_2025_financial_statements.pdf", "data/processed/airbus/2025/pages.jsonl", "data/processed/airbus/2025/chunks.jsonl", StatementType.CONSOLIDATED_CASH_FLOW_STATEMENT, 8, "Cash"),
        ("Safran", "safran_2025_universal_registration_document.pdf", "data/processed/safran/2025/pages.jsonl", "data/processed/safran/2025/chunks.jsonl", StatementType.CONSOLIDATED_BALANCE_SHEET, 202, "assets"),
        ("Safran", "safran_2025_universal_registration_document.pdf", "data/processed/safran/2025/pages.jsonl", "data/processed/safran/2025/chunks.jsonl", StatementType.CONSOLIDATED_CASH_FLOW_STATEMENT, 205, "cash"),
        ("Vinci", "2025-vinci-consolidated-financial-statements-1edba4387b3a.pdf", "data/processed/vinci/2025/documents/cce31944-6341-5555-a33f-79a64b1b0e28/pages.jsonl", "data/processed/vinci/2025/documents/cce31944-6341-5555-a33f-79a64b1b0e28/chunks.jsonl", StatementType.CONSOLIDATED_BALANCE_SHEET, 3, "assets"),
        ("Vinci", "2025-vinci-consolidated-financial-statements-1edba4387b3a.pdf", "data/processed/vinci/2025/documents/cce31944-6341-5555-a33f-79a64b1b0e28/pages.jsonl", "data/processed/vinci/2025/documents/cce31944-6341-5555-a33f-79a64b1b0e28/chunks.jsonl", StatementType.CONSOLIDATED_CASH_FLOW_STATEMENT, 5, "cash"),
    ],
)
def test_reconstructs_real_additional_statements_without_external_services(
    company, filename, pages, chunks, statement_type, expected_page, expected_row
) -> None:
    document = StatementDocument(
        document_id=f"{company.lower()}-2025", company=company, reporting_year=2025,
        document_type="FY financial report", source_filename=filename,
        pages_path=ROOT / pages, chunks_path=ROOT / chunks,
        document_content_sha256="a" * 64,
    )
    context = reconstruct_income_statement_context(
        document,
        [retrieval_result(company=company, year=2025, filename=filename,
                          chunk_id="locator", pages=[expected_page])],
        statement_type=statement_type,
    )
    assert context.statement_type == statement_type
    assert context.page_start == expected_page
    assert any(expected_row.casefold() in line.text.casefold() for line in context.source_lines)
    assert all(line.page_number <= context.page_end for line in context.source_lines)


@pytest.mark.parametrize("statement_type,page", [
    (StatementType.CONSOLIDATED_BALANCE_SHEET, 8),
    (StatementType.CONSOLIDATED_CASH_FLOW_STATEMENT, 10),
])
def test_existing_airbus_2024_report_remains_locatable(statement_type, page) -> None:
    filename = "airbus_fy_2024_financial_statements.pdf"
    document = StatementDocument(
        document_id="airbus-2024", company="Airbus", reporting_year=2024,
        document_type="FY financial report", source_filename=filename,
        pages_path=ROOT / "data/processed/airbus/2024/pages.jsonl",
        chunks_path=ROOT / "data/processed/airbus/2024/chunks.jsonl",
        document_content_sha256="a" * 64,
    )
    context = reconstruct_income_statement_context(
        document,
        [retrieval_result(company="Airbus", year=2024, filename=filename,
                          chunk_id="locator", pages=[page])],
        statement_type=statement_type,
    )
    assert context.page_start == page
    assert len(context.source_lines) > 10


def retrieval_result(
    *, company: str, year: int, filename: str, chunk_id: str, pages: list[int]
) -> RetrievalResult:
    return RetrievalResult(
        score=0.9,
        chunk_id=chunk_id,
        company=company,
        reporting_year=year,
        document_type="FY financial report",
        page_start=min(pages),
        page_end=max(pages),
        page_numbers=pages,
        section_path=["Consolidated financial statements"],
        content_type="table",
        source_filename=filename,
        source_spans=[],
        text="Consolidated income statement",
    )


@pytest.mark.parametrize(
    ("company", "year", "filename", "pages", "chunks", "chunk_id", "label", "first_year"),
    [
        (
            "Airbus",
            2025,
            "airbus_fy_2025_financial_statements.pdf",
            "data/processed/airbus/2025/pages.jsonl",
            "data/processed/airbus/2025/chunks.jsonl",
            "airbus-2025-airbus-fy-2025-financial-statements-0004",
            "Revenue 12 73,420 69,230",
            "2025",
        ),
        (
            "Safran",
            2025,
            "safran_2025_universal_registration_document.pdf",
            "data/processed/safran/2025/pages.jsonl",
            "data/processed/safran/2025/chunks.jsonl",
            "safran-2025-safran-2025-universal-registration-document-0328",
            "Revenue 5.1 27,716 31,189",
            "2024",
        ),
        (
            "Vinci",
            2025,
            "2025-vinci-consolidated-financial-statements-1edba4387b3a.pdf",
            "data/processed/vinci/2025/documents/cce31944-6341-5555-a33f-79a64b1b0e28/pages.jsonl",
            "data/processed/vinci/2025/documents/cce31944-6341-5555-a33f-79a64b1b0e28/chunks.jsonl",
            "vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0001",
            "Revenue (*) 74,599 71,623",
            "2025",
        ),
    ],
)
def test_reconstructs_real_income_statement_from_qdrant_locator_and_canonical_pages(
    company: str,
    year: int,
    filename: str,
    pages: str,
    chunks: str,
    chunk_id: str,
    label: str,
    first_year: str,
) -> None:
    document = StatementDocument(
        document_id=f"{company.lower()}-{year}",
        company=company,
        reporting_year=year,
        document_type="FY financial report",
        source_filename=filename,
        pages_path=ROOT / pages,
        chunks_path=ROOT / chunks,
        document_content_sha256="a" * 64,
    )
    context = reconstruct_income_statement_context(
        document,
        [
            retrieval_result(
                company=company,
                year=year,
                filename=filename,
                chunk_id=chunk_id,
                pages=[4] if company == "Airbus" else [199] if company == "Safran" else [1],
            )
        ],
    )
    text = "\n".join(line.text for line in context.source_lines)
    assert label in text
    unit_line = next(line.text for line in context.source_lines if "million" in line.text)
    years = [part for part in unit_line.split() if part.isdigit() and len(part) == 4]
    assert years[0] == first_year
    assert "comprehensive income" not in text.casefold()


def synthetic_context(rows: list[str]) -> StatementContext:
    texts = [
        "IFRS Consolidated Income Statement",
        "for the years ended 31 December 2024 and 2025",
        "(in EUR millions) Note 2024 2025",
        *rows,
    ]
    lines = tuple(
        SourceLine(
            line_id=f"p0001-l{index:04d}",
            page_number=1,
            page_line_number=index,
            chunk_id="chunk-1",
            text=text,
        )
        for index, text in enumerate(texts, 1)
    )
    source_hash = hashlib.sha256("\n".join(texts).encode()).hexdigest()
    return StatementContext(
        document_id="document-1",
        document_content_sha256="d" * 64,
        artifact_sha256="e" * 64,
        company="Example",
        reporting_year=2025,
        document_type="FY financial report",
        source_filename="example.pdf",
        statement_type=StatementType.CONSOLIDATED_INCOME_STATEMENT,
        page_start=1,
        page_end=1,
        source_sha256=source_hash,
        source_lines=lines,
    )


def value(year: int, column: int, raw: str) -> ReportedValueCandidate:
    return ReportedValueCandidate(
        fiscal_year=year,
        column_index=column,
        original_column_header=str(year),
        raw_value_text=raw,
        period_start=date(year, 1, 1),
        period_end=date(year, 12, 31),
        period_type=PeriodType.DURATION,
    )


def measure(
    local_id: str,
    label: str,
    row_order: int,
    line_number: int,
    values: tuple[ReportedValueCandidate, ...],
    *,
    presentation: MeasurePresentation = MeasurePresentation.PRIMARY_REPORTED,
    attribution: ReportedAttribution = ReportedAttribution.NOT_APPLICABLE,
) -> ReportedMeasureCandidate:
    return ReportedMeasureCandidate(
        local_id=local_id,
        original_label=label,
        row_order=row_order,
        presentation=presentation,
        attribution=attribution,
        unit_kind=UnitKind.MONETARY,
        value_row_line_ids=(f"p0001-l{line_number:04d}",),
        values=values,
    )


def batch_for(measures: tuple[ReportedMeasureCandidate, ...]) -> StatementExtractionBatch:
    return StatementExtractionBatch(
        statement_title="IFRS Consolidated Income Statement",
        statement_type=StatementType.CONSOLIDATED_INCOME_STATEMENT,
        reporting_entity="Example Group",
        accounting_basis=ReportedAccountingBasis.IFRS,
        consolidation_scope=ReportedConsolidationScope.CONSOLIDATED,
        default_currency="EUR",
        default_scale=FinancialScale.MILLION,
        heading_line_ids=("p0001-l0001",),
        year_header_line_ids=("p0001-l0003",),
        unit_header_line_ids=("p0001-l0003",),
        accounting_basis_line_ids=("p0001-l0001",),
        consolidation_scope_line_ids=("p0001-l0001",),
        measures=measures,
    )


def test_balance_sheet_comparatives_require_exact_date_column_and_row_evidence() -> None:
    context = synthetic_context(["Liquidity pool 120 150", "Other assets 25 30"])
    lines = list(context.source_lines)
    lines[0] = lines[0].model_copy(update={"text": "IFRS Consolidated Balance Sheet at 31 December 2024 and 2025"})
    lines[2] = lines[2].model_copy(update={"text": "(EUR millions) Dec. 31, 2024 Dec. 31, 2025"})
    context = context.model_copy(update={"statement_type": StatementType.CONSOLIDATED_BALANCE_SHEET,
                                         "source_lines": tuple(lines)})
    candidate = measure("liquidity", "Liquidity pool", 1, 4, (
        value(2024, 0, "120").model_copy(update={"original_column_header": "Dec. 31, 2024",
            "period_start": date(2024, 12, 31), "period_type": PeriodType.INSTANT}),
        value(2025, 1, "150").model_copy(update={"original_column_header": "Dec. 31, 2025",
            "period_start": date(2025, 12, 31), "period_type": PeriodType.INSTANT}),
    ))
    batch = batch_for((candidate,)).model_copy(update={
        "statement_title": "IFRS Consolidated Balance Sheet",
        "statement_type": StatementType.CONSOLIDATED_BALANCE_SHEET,
    })
    inventory = validate_statement_extraction(batch, context, extractor_provider="fake", extractor_model="fake")
    assert inventory.measures[0].validation_status == ValidationStatus.VALIDATED, inventory.measures[0].validation_issues
    assert [item.parsed_decimal for item in inventory.measures[0].values] == ["120", "150"]
    assert inventory.coverage.omitted_rows == ("Other assets 25 30",)
    wrong_column = candidate.model_copy(update={"values": (
        candidate.values[0].model_copy(update={"fiscal_year": 2025}), candidate.values[1]
    )})
    reviewed = validate_statement_extraction(batch.model_copy(update={"measures": (wrong_column,)}), context,
                                              extractor_provider="fake", extractor_model="fake")
    assert reviewed.measures[0].validation_status == ValidationStatus.REVIEW_REQUIRED
    assert "fiscal_year_does_not_match_column_order" in reviewed.measures[0].validation_issues
    bad = candidate.model_copy(update={"value_row_line_ids": ("p0001-l0009",)})
    rejected = validate_statement_extraction(batch.model_copy(update={"measures": (bad,)}), context,
                                              extractor_provider="fake", extractor_model="fake")
    assert rejected.measures[0].validation_status == ValidationStatus.REJECTED


def test_note_column_and_noncontiguous_header_ids_recover_only_exact_source_headers() -> None:
    context = synthetic_context(["Current assets 3 120 150"])
    lines = list(context.source_lines)
    lines[0] = lines[0].model_copy(update={"text": "IFRS Consolidated Balance Sheet"})
    lines[2] = lines[2].model_copy(update={"text": "(in EUR millions) Note 2024 2025"})
    context = context.model_copy(update={"statement_type": StatementType.CONSOLIDATED_BALANCE_SHEET,
                                         "source_lines": tuple(lines)})
    candidate = measure("assets", "Current assets", 1, 4, (
        value(2024, 1, "120").model_copy(update={"period_type": PeriodType.INSTANT,
                                            "period_start": date(2024, 12, 31)}),
        value(2025, 2, "150").model_copy(update={"period_type": PeriodType.INSTANT,
                                            "period_start": date(2025, 12, 31)}),
    ))
    batch = batch_for((candidate,)).model_copy(update={
        "statement_title": "IFRS Consolidated Balance Sheet",
        "statement_type": StatementType.CONSOLIDATED_BALANCE_SHEET,
        "year_header_line_ids": ("p0001-l0002", "p0001-l0004"),
        "unit_header_line_ids": ("p0001-l0002", "p0001-l0004"),
    })
    inventory = validate_statement_extraction(batch, context, extractor_provider="fake", extractor_model="fake")
    assert inventory.measures[0].validation_status == ValidationStatus.VALIDATED, inventory.measures[0].validation_issues
    assert all(item.validation_status == ValidationStatus.VALIDATED
               for item in inventory.measures[0].values)
    assert any(span.role.value == "year_header" and span.exact_text == lines[2].text
               for span in inventory.evidence_spans)
    no_note_lines = list(context.source_lines)
    no_note_lines[2] = no_note_lines[2].model_copy(update={"text": "(in EUR millions) 2024 2025"})
    no_note_context = context.model_copy(update={"source_lines": tuple(no_note_lines)})
    no_note = validate_statement_extraction(batch, no_note_context,
                                            extractor_provider="fake", extractor_model="fake")
    assert no_note.measures[0].validation_status == ValidationStatus.REVIEW_REQUIRED


def test_cash_flow_comparative_rows_keep_unfamiliar_labels_and_flow_periods() -> None:
    context = synthetic_context(["Cash from core activities (15) 25"])
    lines = list(context.source_lines)
    lines[0] = lines[0].model_copy(update={"text": "IFRS Consolidated Statement of Cash Flows"})
    context = context.model_copy(update={"statement_type": StatementType.CONSOLIDATED_CASH_FLOW_STATEMENT,
                                         "source_lines": tuple(lines)})
    candidate = measure("cash", "Cash from core activities", 1, 4,
                        (value(2024, 0, "(15)"), value(2025, 1, "25")))
    batch = batch_for((candidate,)).model_copy(update={
        "statement_title": "IFRS Consolidated Statement of Cash Flows",
        "statement_type": StatementType.CONSOLIDATED_CASH_FLOW_STATEMENT,
    })
    inventory = validate_statement_extraction(batch, context, extractor_provider="fake", extractor_model="fake")
    assert inventory.measures[0].validation_status == ValidationStatus.VALIDATED
    assert [item.parsed_decimal for item in inventory.measures[0].values] == ["-15", "25"]


def test_unfamiliar_label_is_preserved_without_concept_allowlist() -> None:
    context = synthetic_context(["Underlying flight economics result 190 210"])
    candidate = measure(
        "m1",
        "Underlying flight economics result",
        1,
        4,
        (value(2024, 0, "190"), value(2025, 1, "210")),
        presentation=MeasurePresentation.OTHER,
    ).model_copy(update={"currency": "€"})
    inventory = validate_statement_extraction(
        batch_for((candidate,)),
        context,
        extractor_provider="fake",
        extractor_model="fake-model",
    )
    stored = inventory.measures[0]
    assert stored.original_label == "Underlying flight economics result"
    assert stored.validation_status == ValidationStatus.VALIDATED
    assert stored.currency == "EUR"
    assert [item.parsed_decimal for item in stored.values] == ["190", "210"]
    assert inventory.coverage.coverage_ratio == 1


def test_reversed_comparative_columns_are_validated_in_source_order() -> None:
    context = synthetic_context(["Revenue 5.1 27,716 31,189"])
    correct = measure(
        "revenue",
        "Revenue",
        1,
        4,
        (value(2024, 0, "27,716"), value(2025, 1, "31,189")),
    )
    inventory = validate_statement_extraction(
        batch_for((correct,)),
        context,
        extractor_provider="fake",
        extractor_model="fake-model",
    )
    assert inventory.measures[0].validation_status == ValidationStatus.VALIDATED

    wrong = measure(
        "revenue",
        "Revenue",
        1,
        4,
        (value(2025, 0, "27,716"), value(2024, 1, "31,189")),
    )
    wrong_inventory = validate_statement_extraction(
        batch_for((wrong,)),
        context,
        extractor_provider="fake",
        extractor_model="fake-model",
    )
    assert wrong_inventory.measures[0].validation_status == ValidationStatus.REVIEW_REQUIRED
    assert "fiscal_year_does_not_match_column_order" in wrong_inventory.measures[0].validation_issues


def test_competing_vinci_style_measures_are_all_preserved() -> None:
    context = synthetic_context(
        [
            "Revenue 71,623 74,599",
            "Total revenue 72,459 75,372",
            "Net income 5,274 5,275",
            "Net income attributable to owners of the parent 4,863 4,903",
        ]
    )
    candidates = (
        measure("revenue", "Revenue", 1, 4, (value(2024, 0, "71,623"), value(2025, 1, "74,599"))),
        measure("total-revenue", "Total revenue", 2, 5, (value(2024, 0, "72,459"), value(2025, 1, "75,372"))),
        measure("net-income", "Net income", 3, 6, (value(2024, 0, "5,274"), value(2025, 1, "5,275")), attribution=ReportedAttribution.TOTAL),
        measure("owners", "Net income attributable to owners of the parent", 4, 7, (value(2024, 0, "4,863"), value(2025, 1, "4,903")), attribution=ReportedAttribution.OWNERS_OF_PARENT),
    )
    inventory = validate_statement_extraction(
        batch_for(candidates),
        context,
        extractor_provider="fake",
        extractor_model="fake-model",
    )
    assert [item.original_label for item in inventory.measures] == [
        "Revenue",
        "Total revenue",
        "Net income",
        "Net income attributable to owners of the parent",
    ]
    assert inventory.coverage.coverage_ratio == 1


def test_supported_measure_relationship_preserves_exact_evidence() -> None:
    context = synthetic_context(
        [
            "Net income 5,274 5,275",
            "Net income attributable to owners of the parent 4,863 4,903",
        ]
    )
    candidates = (
        measure("total", "Net income", 1, 4, (value(2024, 0, "5,274"), value(2025, 1, "5,275")), attribution=ReportedAttribution.TOTAL),
        measure("owners", "Net income attributable to owners of the parent", 2, 5, (value(2024, 0, "4,863"), value(2025, 1, "4,903")), attribution=ReportedAttribution.OWNERS_OF_PARENT),
    )
    base = batch_for(candidates)
    extraction = base.model_copy(
        update={
            "relationships": (
                MeasureRelationshipCandidate(
                    source_local_id="owners",
                    target_local_id="total",
                    relationship_type="attributable_component_of",
                    explanation="The statement presents owners-attributable income beneath total net income.",
                    evidence_line_ids=("p0001-l0004", "p0001-l0005"),
                ),
            )
        }
    )
    inventory = validate_statement_extraction(
        extraction,
        context,
        extractor_provider="fake",
        extractor_model="fake-model",
    )
    assert len(inventory.relationships) == 1
    assert inventory.relationships[0].validation_status == ValidationStatus.VALIDATED
    span_id = inventory.relationships[0].evidence_span_ids[0]
    span = next(item for item in inventory.evidence_spans if item.evidence_span_id == span_id)
    assert span.exact_text.endswith("4,863 4,903")


def test_fabricated_source_reference_is_rejected_and_omission_is_reported() -> None:
    context = synthetic_context(["Revenue 100 120", "Other result 10 12"])
    candidate = measure(
        "revenue",
        "Revenue",
        1,
        99,
        (value(2024, 0, "100"), value(2025, 1, "120")),
    )
    inventory = validate_statement_extraction(
        batch_for((candidate,)),
        context,
        extractor_provider="fake",
        extractor_model="fake-model",
    )
    assert inventory.measures[0].validation_status == ValidationStatus.REJECTED
    assert inventory.measures[0].values == ()
    assert inventory.coverage.candidate_numeric_rows == 2
    assert inventory.coverage.extracted_numeric_rows == 0
    assert set(inventory.coverage.omitted_line_ids) == {"p0001-l0004", "p0001-l0005"}


def test_coverage_ignores_numeric_document_footers() -> None:
    context = synthetic_context(
        ["Revenue 100 120", "COMPANY - FINANCIAL STATEMENTS 2025 - 1"]
    )
    candidate = measure(
        "revenue",
        "Revenue",
        1,
        4,
        (value(2024, 0, "100"), value(2025, 1, "120")),
    )

    inventory = validate_statement_extraction(
        batch_for((candidate,)),
        context,
        extractor_provider="fake",
        extractor_model="fake-model",
    )

    assert inventory.coverage.candidate_numeric_rows == 1
    assert inventory.coverage.omitted_rows == ()
    payload = inventory_payload(inventory)
    assert payload["extraction_schema_version"]
    assert payload["extraction_prompt_version"]
    assert payload["evidence_span_count"] == len(inventory.evidence_spans)
    assert payload["statement_type"] == "consolidated_income_statement"
    assert payload["accounting_basis"] == "ifrs"
    assert payload["consolidation_scope"] == "consolidated"


def write_synthetic_artifacts(root: Path) -> tuple[Path, Path]:
    pages = root / "pages.jsonl"
    chunks = root / "chunks.jsonl"
    text = (
        "IFRS Consolidated Income Statement\n"
        "for the years ended 31 December 2024 and 2025\n"
        "(in EUR millions) Note 2024 2025\n"
        "Revenue 100 120"
    )
    pages.write_text(
        json.dumps(
            {
                "company": "Example",
                "reporting_year": 2025,
                "document_type": "FY financial report",
                "source_filename": "example.pdf",
                "page_number": 1,
                "text": text,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    chunks.write_text(
        json.dumps(
            {
                "chunk_id": "example-0001",
                "company": "Example",
                "reporting_year": 2025,
                "document_type": "FY financial report",
                "source_filename": "example.pdf",
                "chunk_index": 1,
                "page_start": 1,
                "page_end": 1,
                "page_numbers": [1],
                "section_path": ["IFRS Consolidated Income Statement"],
                "content_type": "table",
                "token_count": 30,
                "source_spans": [{"page_number": 1, "line_start": 1, "line_end": 4}],
                "text": text,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return pages, chunks


class FakeExtractor:
    provider_name = "fake"
    model_name = "fake-model"
    last_usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}

    def __init__(self) -> None:
        self.calls = 0

    def extract(self, context: StatementContext) -> StatementExtractionBatch:
        self.calls += 1
        revenue_line = next(line for line in context.source_lines if line.text.startswith("Revenue"))
        heading = next(line for line in context.source_lines if "Income Statement" in line.text)
        header = next(line for line in context.source_lines if "millions" in line.text)
        candidate = ReportedMeasureCandidate(
            local_id="revenue",
            original_label="Revenue",
            row_order=1,
            presentation=MeasurePresentation.PRIMARY_REPORTED,
            attribution=ReportedAttribution.NOT_APPLICABLE,
            unit_kind=UnitKind.MONETARY,
            value_row_line_ids=(revenue_line.line_id,),
            values=(value(2024, 0, "100"), value(2025, 1, "120")),
        )
        return StatementExtractionBatch(
            statement_title=heading.text,
            statement_type=StatementType.CONSOLIDATED_INCOME_STATEMENT,
            reporting_entity="Example Group",
            accounting_basis=ReportedAccountingBasis.IFRS,
            consolidation_scope=ReportedConsolidationScope.CONSOLIDATED,
            default_currency="EUR",
            default_scale=FinancialScale.MILLION,
            heading_line_ids=(heading.line_id,),
            year_header_line_ids=(header.line_id,),
            unit_header_line_ids=(header.line_id,),
            accounting_basis_line_ids=(heading.line_id,),
            consolidation_scope_line_ids=(heading.line_id,),
            measures=(candidate,),
        )


def test_sqlite_persistence_is_transactional_idempotent_and_cache_prevents_calls(
    tmp_path: Path,
) -> None:
    pages, chunks = write_synthetic_artifacts(tmp_path)
    original_pages = pages.read_bytes()
    original_chunks = chunks.read_bytes()
    document = StatementDocument(
        document_id="document-1",
        company="Example",
        reporting_year=2025,
        document_type="FY financial report",
        source_filename="example.pdf",
        pages_path=pages,
        chunks_path=chunks,
        document_content_sha256="d" * 64,
    )
    locator = retrieval_result(
        company="Example",
        year=2025,
        filename="example.pdf",
        chunk_id="example-0001",
        pages=[1],
    )
    retrieval_calls = 0

    def fake_retriever(*args, **kwargs):
        nonlocal retrieval_calls
        retrieval_calls += 1
        return [locator]

    extractor = FakeExtractor()
    store = FinancialKnowledgeStore(tmp_path / "knowledge.sqlite3")
    first = extract_statement_knowledge(
        document,
        object(),
        object(),
        extractor,
        store,
        retriever=fake_retriever,
    )
    second = extract_statement_knowledge(
        document,
        object(),
        object(),
        extractor,
        store,
        retriever=fake_retriever,
    )
    assert first.persisted is True and first.cache_hit is False
    assert second.persisted is False and second.cache_hit is True
    assert extractor.calls == 1
    assert retrieval_calls == 1
    assert store.table_counts()["reported_measures"] == 1
    assert store.table_counts()["reported_values"] == 2
    assert pages.read_bytes() == original_pages
    assert chunks.read_bytes() == original_chunks
