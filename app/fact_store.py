"""Versioned JSONL persistence for extracted financial facts."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
import uuid

from pydantic import BaseModel, ConfigDict

from app.financial_facts import (
    AccountingBasis,
    ConsolidationScope,
    DataStatus,
    FinancialConcept,
    FinancialFact,
)


FACT_SCHEMA_VERSION = "financial-facts-v1"


class FactVerificationStatus(str, Enum):
    """Whether a persisted fact passed deterministic source validation."""

    VERIFIED = "verified"
    REVIEW_REQUIRED = "review_required"
    REJECTED = "rejected"
    MISSING = "missing"


class ExtractionCandidateAudit(BaseModel):
    """The model-returned candidate retained for human review."""

    model_config = ConfigDict(frozen=True)

    source_chunk_id: str
    concept: str
    value_text: str
    normalized_value: str
    evidence_quote: str
    uncertainty_reason: str | None = None
    semantic_decision: str | None = None
    semantic_explanation: str | None = None
    reported_label: str | None = None
    accounting_characteristics: dict[str, str] | None = None
    competing_measures: tuple[dict[str, str], ...] = ()
    evidence_spans: tuple[dict[str, object], ...] = ()


class PersistedFactRecord(BaseModel):
    """One reusable fact plus the cache and verification metadata behind it."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = FACT_SCHEMA_VERSION
    extraction_rules_version: str
    extractor_provider: str
    extractor_model: str
    source_content_sha256: str
    company: str
    reporting_year: int
    verification_status: FactVerificationStatus
    validation_issues: tuple[str, ...] = ()
    candidate_audit: tuple[ExtractionCandidateAudit, ...] = ()
    fact: FinancialFact


def default_facts_path(company: str, reporting_year: int) -> Path:
    company_key = "".join(
        character.lower() if character.isalnum() else "-" for character in company
    ).strip("-")
    while "--" in company_key:
        company_key = company_key.replace("--", "-")
    return Path("data") / "processed" / company_key / str(reporting_year) / "facts.jsonl"


def load_fact_records(path: Path) -> list[PersistedFactRecord]:
    if not path.exists():
        return []
    records: list[PersistedFactRecord] = []
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                records.append(PersistedFactRecord.model_validate_json(line))
            except Exception as exc:
                raise ValueError(
                    f"Invalid fact record at line {line_number} in {path}"
                ) from exc
    return records


def write_fact_records(path: Path, records: list[PersistedFactRecord]) -> None:
    """Atomically replace a UTF-8 JSONL fact cache."""
    if not records:
        raise ValueError("At least one fact record is required")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as output_file:
            for record in records:
                output_file.write(record.model_dump_json())
                output_file.write("\n")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


FactMergeIdentity = tuple[
    str, int, FinancialConcept, AccountingBasis, ConsolidationScope
]


def fact_merge_identity(record: PersistedFactRecord) -> FactMergeIdentity:
    return (
        record.company.casefold(),
        record.fact.fiscal_period.fiscal_year,
        record.fact.concept,
        record.fact.accounting_basis,
        record.fact.consolidation_scope,
    )


def merge_extracted_fact_records(
    existing: list[PersistedFactRecord],
    extracted: list[PersistedFactRecord],
    identities: set[FactMergeIdentity],
) -> list[PersistedFactRecord]:
    """Replace only requested missing identities, preserving verified facts."""

    protected = {
        fact_merge_identity(record)
        for record in existing
        if record.verification_status == FactVerificationStatus.VERIFIED
        and record.fact.status == DataStatus.AVAILABLE
    }
    replaceable = identities - protected
    selected = [
        record
        for record in extracted
        if fact_merge_identity(record) in replaceable
    ]
    merged = [
        record
        for record in existing
        if fact_merge_identity(record) not in replaceable
    ]
    merged.extend(selected)
    return sorted(
        merged,
        key=lambda record: (
            record.company.casefold(),
            record.reporting_year,
            record.fact.concept.value,
            record.fact.accounting_basis.value,
            record.fact.consolidation_scope.value,
            record.verification_status.value,
        ),
    )


def cache_matches(
    records: list[PersistedFactRecord],
    *,
    rules_version: str,
    extractor_provider: str,
    extractor_model: str,
    source_content_sha256: str,
    company: str,
    reporting_year: int,
) -> bool:
    """Return true only when every cache-defining field still matches."""
    if not records:
        return False
    return all(
        record.schema_version == FACT_SCHEMA_VERSION
        and record.extraction_rules_version == rules_version
        and record.extractor_provider == extractor_provider
        and record.extractor_model == extractor_model
        and record.source_content_sha256 == source_content_sha256
        and record.company.casefold() == company.casefold()
        and record.reporting_year == reporting_year
        for record in records
    )
