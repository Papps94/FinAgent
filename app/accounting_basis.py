"""Deterministic accounting-basis qualification from canonical report text.

The qualifier accepts only an explicit whole-statement accounting-policy
declaration. References to individual standards, issuer identity, or listing
jurisdiction are never treated as proof of the statement's accounting basis.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from app.accounting_basis_models import (
    AccountingBasisEvidence,
    AccountingBasisQualification,
)
from app.chunking import load_page_records
from app.financial_knowledge_store import FinancialKnowledgeStore
from app.indexing import load_chunks
from app.statement_context import StatementDocument, artifact_sha256, file_sha256
from app.statement_extraction import DEFAULT_KNOWLEDGE_DATABASE
from app.statement_models import ReportedAccountingBasis, StatementInventory, StatementType, ValidationStatus


ACCOUNTING_BASIS_QUALIFIER_VERSION = "explicit-statement-basis-v2"
_MAX_EVIDENCE_LINES = 16


@dataclass(frozen=True)
class AccountingBasisQualificationOutcome:
    qualification: AccountingBasisQualification
    cache_hit: bool
    persisted: bool


def _stable_id(namespace: str, *parts: object) -> str:
    identity = "|".join(str(part) for part in parts)
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"finagent://{namespace}/{identity}"))


def _normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def _cache_key(inventory: StatementInventory, document: StatementDocument) -> str:
    payload = "|".join(
        (
            inventory.statement_id,
            inventory.source_sha256,
            document.document_id,
            document.document_content_sha256,
            artifact_sha256(document),
            ACCOUNTING_BASIS_QUALIFIER_VERSION,
        )
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _line_chunk_ids(
    chunks: Sequence[dict], page_number: int, line_start: int, line_end: int
) -> tuple[str, ...]:
    matched: list[tuple[int, str]] = []
    for chunk in chunks:
        for span in chunk.get("source_spans", []):
            if int(span.get("page_number", -1)) != page_number:
                continue
            span_start = int(span.get("line_start", -1))
            span_end = int(span.get("line_end", -1))
            if span_start <= line_end and span_end >= line_start:
                matched.append((int(chunk["chunk_index"]), str(chunk["chunk_id"])))
                break
    return tuple(dict.fromkeys(chunk_id for _, chunk_id in sorted(matched)))


def _is_explicit_ifrs_declaration(text: str, reporting_year: int) -> bool:
    normalized = _normalized(text)
    if str(reporting_year) not in normalized:
        return False
    if "consolidated financial statements" not in normalized:
        return False
    if "prepared in accordance with" not in normalized:
        return False
    if "international financial reporting standards" not in normalized:
        return False
    if re.search(r"(?:not|were not|are not)\s+prepared in accordance with", normalized):
        return False
    return True


def _evidence_candidates(
    inventory: StatementInventory, document: StatementDocument
) -> tuple[AccountingBasisEvidence, ...]:
    pages = load_page_records(document.pages_path)
    chunks = load_chunks(document.chunks_path)
    if not pages or not chunks:
        return ()
    if any(
        str(page["company"]).casefold() != inventory.company.casefold()
        or int(page["reporting_year"]) != inventory.reporting_year
        or str(page["source_filename"]) != document.source_filename
        for page in pages
    ):
        return ()

    candidates: list[AccountingBasisEvidence] = []
    artifact_hash = artifact_sha256(document)
    for page in pages:
        page_number = int(page["page_number"])
        lines = [line.rstrip() for line in str(page.get("text") or "").splitlines()]
        for start in range(len(lines)):
            if not lines[start].strip():
                continue
            for end in range(start, min(len(lines), start + _MAX_EVIDENCE_LINES)):
                exact_text = "\n".join(lines[start : end + 1]).strip()
                if not _is_explicit_ifrs_declaration(
                    exact_text, inventory.reporting_year
                ):
                    continue
                chunks_for_span = _line_chunk_ids(
                    chunks, page_number, start + 1, end + 1
                )
                if not chunks_for_span:
                    continue
                text_hash = hashlib.sha256(exact_text.encode("utf-8")).hexdigest()
                candidates.append(
                    AccountingBasisEvidence(
                        evidence_id=_stable_id(
                            "accounting-basis-evidence",
                            document.document_id,
                            page_number,
                            start + 1,
                            end + 1,
                            text_hash,
                        ),
                        document_id=document.document_id,
                        document_content_sha256=document.document_content_sha256,
                        artifact_sha256=artifact_hash,
                        source_filename=document.source_filename,
                        page_number=page_number,
                        line_start=start + 1,
                        line_end=end + 1,
                        chunk_ids=chunks_for_span,
                        exact_text=exact_text,
                        exact_text_sha256=text_hash,
                    )
                )

    if not candidates:
        return ()
    # Many nested windows can express the same declaration. Prefer a complete
    # adoption-qualified sentence where the source provides one, then minimize
    # the exact span for stable and reviewable evidence.
    def evidence_rank(item: AccountingBasisEvidence) -> tuple[object, ...]:
        normalized = _normalized(item.exact_text)
        adoption_qualified = (
            "adopted by the european union" in normalized
            or "as adopted by the european union" in normalized
        )
        sentence_complete = bool(re.search(r"[.!?](?:\s*\[?\d+\]?)?$", item.exact_text))
        return (
            -int(adoption_qualified),
            -int(sentence_complete),
            item.line_end - item.line_start,
            len(item.exact_text),
            item.page_number,
            item.line_start,
        )

    selected = min(
        candidates,
        key=evidence_rank,
    )
    return (selected,)


def build_accounting_basis_qualification(
    inventory: StatementInventory, document: StatementDocument
) -> AccountingBasisQualification:
    """Build a qualification without changing the historical inventory."""

    cache_key = _cache_key(inventory, document)
    evidence = _evidence_candidates(inventory, document)
    issues: tuple[str, ...] = ()
    basis = ReportedAccountingBasis.IFRS
    status = ValidationStatus.VALIDATED
    if document.company.casefold() != inventory.company.casefold():
        issues = ("evidence_company_does_not_match_statement",)
    elif document.reporting_year != inventory.reporting_year:
        issues = ("evidence_year_does_not_match_statement",)
    elif not evidence:
        issues = ("explicit_accounting_basis_declaration_not_found",)
    if issues:
        basis = ReportedAccountingBasis.UNKNOWN
        status = ValidationStatus.REVIEW_REQUIRED
        evidence = ()
    return AccountingBasisQualification(
        qualification_id=_stable_id("accounting-basis-qualification", cache_key),
        cache_key=cache_key,
        statement_id=inventory.statement_id,
        statement_source_sha256=inventory.source_sha256,
        company=inventory.company,
        reporting_year=inventory.reporting_year,
        accounting_basis=basis,
        validation_status=status,
        qualifier_version=ACCOUNTING_BASIS_QUALIFIER_VERSION,
        evidence=evidence,
        validation_issues=issues,
    )


def qualify_statement_accounting_basis(
    inventory: StatementInventory,
    document: StatementDocument,
    store: FinancialKnowledgeStore,
) -> AccountingBasisQualificationOutcome:
    """Qualify and append one cached evidence-backed decision."""

    store.initialize()
    cache_key = _cache_key(inventory, document)
    cached = store.find_cached_accounting_basis_qualification(cache_key)
    if cached is not None:
        return AccountingBasisQualificationOutcome(cached, True, False)
    result = build_accounting_basis_qualification(inventory, document)
    persisted = store.save_accounting_basis_qualification(result)
    return AccountingBasisQualificationOutcome(result, False, persisted)


def _document_from_args(args: argparse.Namespace) -> StatementDocument:
    pdf_hash = file_sha256(args.pdf)
    return StatementDocument(
        document_id=args.document_id
        or _stable_id("accounting-basis-document", pdf_hash),
        company=args.company,
        reporting_year=args.year,
        document_type=args.document_type,
        source_filename=args.source_filename or args.pdf.name,
        pages_path=args.pages,
        chunks_path=args.chunks,
        document_content_sha256=pdf_hash,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Qualify a statement accounting basis from canonical evidence."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    qualify = subparsers.add_parser("qualify")
    qualify.add_argument("--company", required=True)
    qualify.add_argument("--year", required=True, type=int)
    qualify.add_argument("--pdf", required=True, type=Path)
    qualify.add_argument("--pages", required=True, type=Path)
    qualify.add_argument("--chunks", required=True, type=Path)
    qualify.add_argument("--document-type", default="FY financial report")
    qualify.add_argument("--source-filename")
    qualify.add_argument("--document-id")
    qualify.add_argument("--database", type=Path, default=DEFAULT_KNOWLEDGE_DATABASE)
    qualify.add_argument("--statement-type", choices=[item.value for item in StatementType],
                         default=StatementType.CONSOLIDATED_INCOME_STATEMENT.value)
    args = parser.parse_args()

    store = FinancialKnowledgeStore(args.database)
    inventory = store.latest_inventory(company=args.company, reporting_year=args.year,
                                       statement_type=StatementType(args.statement_type))
    if inventory is None:
        raise SystemExit("No completed statement inventory is available")
    outcome = qualify_statement_accounting_basis(
        inventory, _document_from_args(args), store
    )
    print(
        json.dumps(
            {
                "qualification_id": outcome.qualification.qualification_id,
                "company": outcome.qualification.company,
                "reporting_year": outcome.qualification.reporting_year,
                "accounting_basis": outcome.qualification.accounting_basis.value,
                "validation_status": outcome.qualification.validation_status.value,
                "validation_issues": list(outcome.qualification.validation_issues),
                "evidence": [
                    {
                        "source_filename": item.source_filename,
                        "page_number": item.page_number,
                        "line_start": item.line_start,
                        "line_end": item.line_end,
                        "chunk_ids": list(item.chunk_ids),
                        "exact_text": item.exact_text,
                    }
                    for item in outcome.qualification.evidence
                ],
                "cache_hit": outcome.cache_hit,
                "persisted": outcome.persisted,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
