"""Versioned evidence records for statement accounting-basis qualification."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.statement_models import ReportedAccountingBasis, ValidationStatus


class AccountingBasisEvidence(BaseModel):
    """Exact canonical source span supporting an accounting-basis decision."""

    model_config = ConfigDict(frozen=True)

    evidence_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    document_content_sha256: str = Field(min_length=64, max_length=64)
    artifact_sha256: str = Field(min_length=64, max_length=64)
    source_filename: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    chunk_ids: tuple[str, ...] = Field(min_length=1)
    exact_text: str = Field(min_length=1)
    exact_text_sha256: str = Field(min_length=64, max_length=64)

    @model_validator(mode="after")
    def validate_line_range(self) -> "AccountingBasisEvidence":
        if self.line_end < self.line_start:
            raise ValueError("line_end must not precede line_start")
        return self


class AccountingBasisQualification(BaseModel):
    """Append-only qualification of one exact statement version."""

    model_config = ConfigDict(frozen=True)

    qualification_id: str = Field(min_length=1)
    cache_key: str = Field(min_length=64, max_length=64)
    statement_id: str = Field(min_length=1)
    statement_source_sha256: str = Field(min_length=64, max_length=64)
    company: str = Field(min_length=1)
    reporting_year: int = Field(ge=1900, le=2200)
    accounting_basis: ReportedAccountingBasis
    validation_status: ValidationStatus
    qualifier_version: str = Field(min_length=1)
    evidence: tuple[AccountingBasisEvidence, ...] = ()
    validation_issues: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_decision(self) -> "AccountingBasisQualification":
        if self.validation_status == ValidationStatus.VALIDATED:
            if self.accounting_basis == ReportedAccountingBasis.UNKNOWN:
                raise ValueError("validated qualification requires a known basis")
            if not self.evidence:
                raise ValueError("validated qualification requires exact evidence")
            if self.validation_issues:
                raise ValueError("validated qualification cannot contain issues")
        elif not self.validation_issues:
            raise ValueError("unvalidated qualification requires validation issues")
        return self

