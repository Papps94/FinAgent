"""Typed models for document-driven financial statement extraction.

These models deliberately describe issuer-reported rows.  They do not map a
row to :class:`app.financial_facts.FinancialConcept`; concept mapping belongs to
a later milestone.
"""

from __future__ import annotations

from datetime import date
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.financial_facts import FinancialScale, PeriodType


class StatementType(str, Enum):
    CONSOLIDATED_INCOME_STATEMENT = "consolidated_income_statement"
    CONSOLIDATED_BALANCE_SHEET = "consolidated_balance_sheet"
    CONSOLIDATED_CASH_FLOW_STATEMENT = "consolidated_cash_flow_statement"


class ValidationStatus(str, Enum):
    VALIDATED = "validated"
    REVIEW_REQUIRED = "review_required"
    REJECTED = "rejected"


class EvidenceRole(str, Enum):
    STATEMENT_HEADING = "statement_heading"
    YEAR_HEADER = "year_header"
    UNIT_HEADER = "unit_header"
    VALUE_ROW = "value_row"
    ACCOUNTING_BASIS = "accounting_basis"
    CONSOLIDATION_SCOPE = "consolidation_scope"
    RELATIONSHIP = "relationship"


class ReportedAccountingBasis(str, Enum):
    IFRS = "ifrs"
    ADJUSTED = "adjusted"
    LOCAL_GAAP = "local_gaap"
    OTHER = "other"
    UNKNOWN = "unknown"


class ReportedConsolidationScope(str, Enum):
    CONSOLIDATED = "consolidated"
    PARENT_COMPANY = "parent_company"
    SEGMENT = "segment"
    OTHER = "other"
    UNKNOWN = "unknown"


class ReportedAttribution(str, Enum):
    NOT_APPLICABLE = "not_applicable"
    TOTAL = "total"
    OWNERS_OF_PARENT = "owners_of_parent"
    NON_CONTROLLING_INTERESTS = "non_controlling_interests"
    OTHER = "other"
    UNKNOWN = "unknown"


class MeasurePresentation(str, Enum):
    PRIMARY_REPORTED = "primary_reported"
    ADJUSTED = "adjusted"
    RECURRING = "recurring"
    ORDINARY_ACTIVITIES = "ordinary_activities"
    SEGMENT = "segment"
    OTHER = "other"
    UNKNOWN = "unknown"


class UnitKind(str, Enum):
    MONETARY = "monetary"
    PER_SHARE = "per_share"
    PERCENTAGE = "percentage"
    COUNT = "count"
    OTHER = "other"
    UNKNOWN = "unknown"


class SourceLine(BaseModel):
    """One immutable line from canonical ``pages.jsonl``."""

    model_config = ConfigDict(frozen=True)

    line_id: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    page_line_number: int = Field(ge=1)
    chunk_id: str | None = None
    text: str


class StatementContext(BaseModel):
    """Complete canonical context for one located financial statement."""

    model_config = ConfigDict(frozen=True)

    document_id: str = Field(min_length=1)
    document_content_sha256: str = Field(min_length=64, max_length=64)
    artifact_sha256: str = Field(min_length=64, max_length=64)
    company: str = Field(min_length=1)
    reporting_year: int = Field(ge=1900, le=2200)
    document_type: str = Field(min_length=1)
    source_filename: str = Field(min_length=1)
    statement_type: StatementType
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    source_sha256: str = Field(min_length=64, max_length=64)
    source_lines: tuple[SourceLine, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_pages(self) -> "StatementContext":
        if self.page_end < self.page_start:
            raise ValueError("page_end must not precede page_start")
        return self


class StatementCharacteristic(BaseModel):
    """Open-ended characteristic so new dimensions need no schema change."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    value: str = Field(min_length=1)
    evidence_line_ids: tuple[str, ...] = ()


class ReportedValueCandidate(BaseModel):
    model_config = ConfigDict(frozen=True)

    fiscal_year: int = Field(ge=1900, le=2200)
    column_index: int = Field(ge=0)
    original_column_header: str = Field(min_length=1)
    raw_value_text: str = Field(min_length=1)
    period_start: date
    period_end: date
    period_type: PeriodType = PeriodType.DURATION

    @model_validator(mode="after")
    def validate_period(self) -> "ReportedValueCandidate":
        if self.period_type == PeriodType.DURATION and self.period_start >= self.period_end:
            raise ValueError("duration values require period_start before period_end")
        if self.period_type == PeriodType.INSTANT and self.period_start != self.period_end:
            raise ValueError("instant values require identical period dates")
        return self


class ReportedMeasureCandidate(BaseModel):
    model_config = ConfigDict(frozen=True)

    local_id: str = Field(min_length=1)
    original_label: str = Field(min_length=1)
    row_order: int = Field(ge=1)
    presentation: MeasurePresentation = MeasurePresentation.UNKNOWN
    attribution: ReportedAttribution = ReportedAttribution.UNKNOWN
    unit_kind: UnitKind = UnitKind.UNKNOWN
    unit_label: str | None = None
    currency: str | None = None
    scale: FinancialScale | None = None
    value_row_line_ids: tuple[str, ...] = Field(min_length=1)
    values: tuple[ReportedValueCandidate, ...] = Field(min_length=1)
    characteristics: tuple[StatementCharacteristic, ...] = ()
    ambiguity_reason: str | None = None

    @model_validator(mode="after")
    def validate_columns(self) -> "ReportedMeasureCandidate":
        columns = [value.column_index for value in self.values]
        years = [value.fiscal_year for value in self.values]
        if len(columns) != len(set(columns)):
            raise ValueError("reported value column indexes must be unique")
        if len(years) != len(set(years)):
            raise ValueError("reported value fiscal years must be unique")
        return self


class MeasureRelationshipCandidate(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_local_id: str = Field(min_length=1)
    target_local_id: str = Field(min_length=1)
    relationship_type: str = Field(min_length=1)
    explanation: str = Field(min_length=1)
    evidence_line_ids: tuple[str, ...] = Field(min_length=1)


class StatementExtractionBatch(BaseModel):
    """Structured GPT proposal. Python validates every referenced source line."""

    model_config = ConfigDict(frozen=True)

    statement_title: str = Field(min_length=1)
    statement_type: StatementType
    reporting_entity: str = Field(min_length=1)
    accounting_basis: ReportedAccountingBasis = ReportedAccountingBasis.UNKNOWN
    consolidation_scope: ReportedConsolidationScope = (
        ReportedConsolidationScope.UNKNOWN
    )
    default_currency: str | None = None
    default_scale: FinancialScale | None = None
    heading_line_ids: tuple[str, ...] = Field(min_length=1)
    year_header_line_ids: tuple[str, ...] = Field(min_length=1)
    unit_header_line_ids: tuple[str, ...] = Field(min_length=1)
    accounting_basis_line_ids: tuple[str, ...] = Field(min_length=1)
    consolidation_scope_line_ids: tuple[str, ...] = Field(min_length=1)
    measures: tuple[ReportedMeasureCandidate, ...] = ()
    relationships: tuple[MeasureRelationshipCandidate, ...] = ()

    @model_validator(mode="after")
    def validate_local_ids(self) -> "StatementExtractionBatch":
        identifiers = [measure.local_id for measure in self.measures]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("measure local IDs must be unique")
        known = set(identifiers)
        for relationship in self.relationships:
            if relationship.source_local_id not in known or relationship.target_local_id not in known:
                raise ValueError("relationships must reference returned measures")
        return self


class EvidenceSpanRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    evidence_span_id: str
    role: EvidenceRole
    chunk_id: str | None
    page_start: int
    page_end: int
    line_start: int
    line_end: int
    exact_text: str
    exact_text_sha256: str


class ReportedValueRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    reported_value_id: str
    fiscal_year: int
    column_index: int
    original_column_header: str
    raw_value_text: str
    parsed_decimal: str | None
    period_start: date
    period_end: date
    period_type: PeriodType
    currency: str | None
    scale: FinancialScale | None
    validation_status: ValidationStatus
    validation_issues: tuple[str, ...] = ()
    evidence_span_id: str


class ReportedMeasureRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    reported_measure_id: str
    extractor_local_id: str
    original_label: str
    row_order: int
    presentation: MeasurePresentation
    attribution: ReportedAttribution
    unit_kind: UnitKind
    unit_label: str | None
    currency: str | None
    scale: FinancialScale | None
    characteristics: tuple[StatementCharacteristic, ...] = ()
    validation_status: ValidationStatus
    validation_issues: tuple[str, ...] = ()
    ambiguity_reason: str | None = None
    evidence_span_ids: tuple[str, ...] = ()
    values: tuple[ReportedValueRecord, ...] = ()


class MeasureRelationshipRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    relationship_id: str
    source_measure_id: str
    target_measure_id: str
    relationship_type: str
    explanation: str
    validation_status: ValidationStatus
    validation_issues: tuple[str, ...] = ()
    evidence_span_ids: tuple[str, ...] = ()


class ExtractionCoverage(BaseModel):
    model_config = ConfigDict(frozen=True)

    candidate_numeric_rows: int
    extracted_numeric_rows: int
    coverage_ratio: float = Field(ge=0, le=1)
    omitted_line_ids: tuple[str, ...] = ()
    omitted_rows: tuple[str, ...] = ()


class StatementInventory(BaseModel):
    """Validated, persistable inventory for one statement extraction run."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    cache_key: str
    logical_statement_id: str
    statement_id: str
    document_id: str
    document_content_sha256: str
    artifact_sha256: str
    company: str
    reporting_year: int
    document_type: str
    source_filename: str
    statement_type: StatementType
    statement_title: str
    reporting_entity: str
    accounting_basis: ReportedAccountingBasis
    consolidation_scope: ReportedConsolidationScope
    default_currency: str | None
    default_scale: FinancialScale | None
    page_start: int
    page_end: int
    source_sha256: str
    extractor_provider: str
    extractor_model: str
    extraction_schema_version: str
    extraction_prompt_version: str
    validation_status: ValidationStatus
    validation_issues: tuple[str, ...] = ()
    evidence_spans: tuple[EvidenceSpanRecord, ...] = ()
    measures: tuple[ReportedMeasureRecord, ...] = ()
    relationships: tuple[MeasureRelationshipRecord, ...] = ()
    coverage: ExtractionCoverage
    usage: dict[str, int] = Field(default_factory=dict)
