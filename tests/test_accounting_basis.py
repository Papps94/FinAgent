from __future__ import annotations

import hashlib
import json
from pathlib import Path

from app.accounting_basis import (
    ACCOUNTING_BASIS_QUALIFIER_VERSION,
    build_accounting_basis_qualification,
    qualify_statement_accounting_basis,
)
from app.financial_facts import FinancialScale
from app.financial_knowledge_store import FinancialKnowledgeStore
from app.statement_context import StatementDocument, file_sha256
from app.statement_models import (
    ExtractionCoverage,
    ReportedAccountingBasis,
    ReportedConsolidationScope,
    StatementInventory,
    StatementType,
    ValidationStatus,
)


def _inventory() -> StatementInventory:
    return StatementInventory(
        run_id="run-1",
        cache_key="a" * 64,
        logical_statement_id="logical-1",
        statement_id="statement-1",
        document_id="statement-document",
        document_content_sha256="b" * 64,
        artifact_sha256="c" * 64,
        company="Example Group",
        reporting_year=2025,
        document_type="FY financial report",
        source_filename="summary.pdf",
        statement_type=StatementType.CONSOLIDATED_INCOME_STATEMENT,
        statement_title="Consolidated income statement",
        reporting_entity="Example Group",
        accounting_basis=ReportedAccountingBasis.UNKNOWN,
        consolidation_scope=ReportedConsolidationScope.CONSOLIDATED,
        default_currency="EUR",
        default_scale=FinancialScale.MILLION,
        page_start=1,
        page_end=1,
        source_sha256="d" * 64,
        extractor_provider="fake",
        extractor_model="fake",
        extraction_schema_version="v2",
        extraction_prompt_version="v1",
        validation_status=ValidationStatus.VALIDATED,
        coverage=ExtractionCoverage(
            candidate_numeric_rows=0,
            extracted_numeric_rows=0,
            coverage_ratio=1,
        ),
    )


def _document(
    tmp_path: Path,
    text: str,
    *,
    company: str = "Example Group",
    reporting_year: int = 2025,
) -> StatementDocument:
    pdf = tmp_path / "policies.pdf"
    pdf.write_bytes(b"synthetic-pdf-identity")
    pages = tmp_path / "pages.jsonl"
    page = {
        "company": company,
        "reporting_year": reporting_year,
        "document_type": "FY financial report",
        "source_filename": pdf.name,
        "page_number": 7,
        "text": text,
    }
    pages.write_text(json.dumps(page) + "\n", encoding="utf-8")
    line_count = len(text.splitlines())
    chunks = tmp_path / "chunks.jsonl"
    chunk = {
        "chunk_id": "policy-chunk-1",
        "company": company,
        "reporting_year": reporting_year,
        "document_type": "FY financial report",
        "source_filename": pdf.name,
        "chunk_index": 1,
        "page_start": 7,
        "page_end": 7,
        "page_numbers": [7],
        "section_path": ["Accounting policies"],
        "content_type": "narrative",
        "token_count": 30,
        "source_spans": [
            {"page_number": 7, "line_start": 1, "line_end": line_count}
        ],
        "text": text,
    }
    chunks.write_text(json.dumps(chunk) + "\n", encoding="utf-8")
    return StatementDocument(
        document_id="policy-document",
        company=company,
        reporting_year=reporting_year,
        document_type="FY financial report",
        source_filename=pdf.name,
        pages_path=pages,
        chunks_path=chunks,
        document_content_sha256=file_sha256(pdf),
    )


def test_explicit_statement_policy_is_qualified_and_persisted_idempotently(
    tmp_path: Path,
) -> None:
    inventory = _inventory()
    document = _document(
        tmp_path,
        "2.1 Basis for preparing the financial statements\n"
        "The consolidated financial statements for the year ended 31 December 2025\n"
        "have been prepared in accordance with International Financial Reporting Standards\n"
        "(IFRS) as adopted by the European Union.",
    )
    store = FinancialKnowledgeStore(tmp_path / "knowledge.sqlite3")
    assert store.save_inventory(inventory)

    first = qualify_statement_accounting_basis(inventory, document, store)
    second = qualify_statement_accounting_basis(inventory, document, store)

    assert first.persisted and not first.cache_hit
    assert second.cache_hit and not second.persisted
    assert first.qualification.accounting_basis == ReportedAccountingBasis.IFRS
    assert first.qualification.validation_status == ValidationStatus.VALIDATED
    assert first.qualification.qualifier_version == ACCOUNTING_BASIS_QUALIFIER_VERSION
    evidence = first.qualification.evidence[0]
    assert evidence.page_number == 7
    assert evidence.chunk_ids == ("policy-chunk-1",)
    assert evidence.exact_text_sha256 == hashlib.sha256(
        evidence.exact_text.encode("utf-8")
    ).hexdigest()
    latest = store.latest_validated_accounting_basis_qualification(
        inventory.statement_id
    )
    assert latest == first.qualification


def test_individual_ifrs_standard_reference_does_not_qualify_statement(
    tmp_path: Path,
) -> None:
    result = build_accounting_basis_qualification(
        _inventory(),
        _document(
            tmp_path,
            "Consolidated income statement\n"
            "Share-based payments (IFRS 2) (567) (462)\n"
            "2025 2024",
        ),
    )
    assert result.accounting_basis == ReportedAccountingBasis.UNKNOWN
    assert result.validation_status == ValidationStatus.REVIEW_REQUIRED
    assert result.evidence == ()
    assert result.validation_issues == (
        "explicit_accounting_basis_declaration_not_found",
    )


def test_wrong_company_or_period_evidence_is_rejected(tmp_path: Path) -> None:
    text = (
        "The consolidated financial statements for the year ended 31 December 2024 "
        "have been prepared in accordance with International Financial Reporting "
        "Standards (IFRS)."
    )
    wrong_year = build_accounting_basis_qualification(
        _inventory(), _document(tmp_path, text, reporting_year=2024)
    )
    assert wrong_year.validation_issues == (
        "evidence_year_does_not_match_statement",
    )

    other_dir = tmp_path / "other"
    other_dir.mkdir()
    wrong_company = build_accounting_basis_qualification(
        _inventory(),
        _document(
            other_dir,
            text.replace("2024", "2025"),
            company="Other Group",
        ),
    )
    assert wrong_company.validation_issues == (
        "evidence_company_does_not_match_statement",
    )


def test_negated_basis_declaration_is_not_accepted(tmp_path: Path) -> None:
    result = build_accounting_basis_qualification(
        _inventory(),
        _document(
            tmp_path,
            "The consolidated financial statements for 2025 were not prepared in "
            "accordance with International Financial Reporting Standards.",
        ),
    )
    assert result.validation_status == ValidationStatus.REVIEW_REQUIRED
    assert result.accounting_basis == ReportedAccountingBasis.UNKNOWN

