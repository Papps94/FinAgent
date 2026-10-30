"""Typed request and response contracts for deterministic financial analysis."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.fact_store import FactVerificationStatus
from app.financial_facts import (
    AccountingBasis,
    AttributionScope,
    ConsolidationScope,
    DataStatus,
    FinancialConcept,
    FinancialScale,
    FiscalPeriod,
)
from app.financial_metrics import MetricName


class AnalysisMeasure(str, Enum):
    REVENUE = "revenue"
    OPERATING_PROFIT = "operating_profit"
    NET_INCOME = "net_income"
    TOTAL_ASSETS = "total_assets"
    TOTAL_EQUITY = "total_equity"
    EQUITY_ATTRIBUTABLE_TO_OWNERS = "equity_attributable_to_owners"
    REVENUE_GROWTH = "revenue_growth"
    OPERATING_MARGIN = "operating_margin"
    NET_MARGIN = "net_margin"
    CURRENT_ASSETS = "current_assets"
    CURRENT_LIABILITIES = "current_liabilities"
    OPERATING_CASH_FLOW = "operating_cash_flow"
    CURRENT_RATIO = "current_ratio"
    OPERATING_CASH_FLOW_MARGIN = "operating_cash_flow_margin"


class AnalysisResultStatus(str, Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"


class MetricKind(str, Enum):
    FACT = "fact"
    CALCULATED = "calculated"


class ComparisonType(str, Enum):
    CROSS_COMPANY = "cross_company"


class AnalysisRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    company_ids: list[str] = Field(min_length=1, max_length=10)
    fiscal_years: list[int] = Field(min_length=1, max_length=20)
    metrics: list[AnalysisMeasure] | None = None
    accounting_basis: AccountingBasis = AccountingBasis.IFRS
    consolidation_scope: ConsolidationScope = ConsolidationScope.CONSOLIDATED

    @field_validator("company_ids")
    @classmethod
    def normalize_companies(cls, value: list[str]) -> list[str]:
        normalized = [item.strip().lower() for item in value]
        if any(not item for item in normalized):
            raise ValueError("company_ids must not contain blank values")
        return list(dict.fromkeys(normalized))

    @field_validator("fiscal_years")
    @classmethod
    def normalize_years(cls, value: list[int]) -> list[int]:
        if any(isinstance(year, bool) or year < 1900 or year > 2200 for year in value):
            raise ValueError("fiscal_years must be between 1900 and 2200")
        return sorted(set(value))

    @field_validator("metrics")
    @classmethod
    def normalize_metrics(
        cls, value: list[AnalysisMeasure] | None
    ) -> list[AnalysisMeasure] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("metrics must not be empty when provided")
        return list(dict.fromkeys(value))


class AnalysisMetricOption(BaseModel):
    model_config = ConfigDict(frozen=True)

    key: AnalysisMeasure
    label: str
    kind: MetricKind
    unit: str


class AnalysisCompanyOption(BaseModel):
    model_config = ConfigDict(frozen=True)

    company_id: str
    name: str
    fiscal_years: list[int]


class AnalysisOptionsResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    companies: list[AnalysisCompanyOption]
    metrics: list[AnalysisMetricOption]
    accounting_bases: list[AccountingBasis]
    consolidation_scopes: list[ConsolidationScope]


class AnalysisSelection(BaseModel):
    model_config = ConfigDict(frozen=True)

    company_ids: list[str]
    fiscal_years: list[int]
    metrics: list[AnalysisMeasure]
    accounting_basis: AccountingBasis
    consolidation_scope: ConsolidationScope


class AnalysisSource(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_id: str
    chunk_id: str
    source_filename: str
    page_numbers: list[int]
    section_path: list[str]
    evidence_text: str | None = None


class FinancialObservation(BaseModel):
    model_config = ConfigDict(frozen=True)

    observation_id: str
    company_id: str
    company: str
    fiscal_year: int
    concept: FinancialConcept
    label: str
    status: DataStatus
    value: Decimal | None
    normalized_value: Decimal | None
    currency: str | None
    scale: FinancialScale | None
    accounting_basis: AccountingBasis
    consolidation_scope: ConsolidationScope
    attribution_scope: AttributionScope
    fiscal_period: FiscalPeriod | None
    fact_id: str | None
    verification_status: FactVerificationStatus | None
    source_ids: list[str]
    issues: list[str]


class CalculatedMetric(BaseModel):
    model_config = ConfigDict(frozen=True)

    metric_id: str
    company_id: str
    company: str
    fiscal_year: int
    metric_name: MetricName
    label: str
    accounting_basis: AccountingBasis
    consolidation_scope: ConsolidationScope
    status: DataStatus
    value: Decimal | None
    unit: str
    formula: str
    formula_version: str
    input_fact_ids: list[str]
    source_ids: list[str]
    issues: list[str]


class AnalysisComparison(BaseModel):
    model_config = ConfigDict(frozen=True)

    comparison_id: str
    comparison_type: ComparisonType
    measure: AnalysisMeasure
    fiscal_year: int
    status: DataStatus
    member_ids: list[str]
    issues: list[str]


class AnalysisWarning(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: str
    message: str
    company_id: str | None = None
    fiscal_year: int | None = None
    measure: AnalysisMeasure | None = None


class AnalysisResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: AnalysisResultStatus
    selection: AnalysisSelection
    observations: list[FinancialObservation]
    calculated_metrics: list[CalculatedMetric]
    comparisons: list[AnalysisComparison]
    sources: list[AnalysisSource]
    warnings: list[AnalysisWarning]


class AnalysisResolutionAttemptResponse(BaseModel):
    """Safe status returned for one company/year resolution attempt."""

    model_config = ConfigDict(frozen=True)

    company_id: str
    fiscal_year: int
    concepts: list[str]
    outcome: str
    issues: list[str]
    candidates_requiring_review: list[dict[str, Any]]
    missing_concepts: list[str]
    review_required_concepts: list[str]


class AnalysisResolutionResponse(BaseModel):
    """Updated analysis plus observable on-demand resolution outcomes."""

    model_config = ConfigDict(frozen=True)

    analysis: AnalysisResponse
    extraction_triggered: bool
    attempts: list[AnalysisResolutionAttemptResponse]


class AnalysisRunStatus(str, Enum):
    QUEUED = "queued"
    EXTRACTING = "extracting"
    MAPPING = "mapping"
    CALCULATING = "calculating"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"


class AnalysisRun(BaseModel):
    """Credential-safe state for one asynchronous knowledge analysis."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    status: AnalysisRunStatus
    request: AnalysisRequest
    attempt_count: int
    max_attempts: int
    cache_hit: bool = False
    created_at: datetime
    updated_at: datetime
    result: AnalysisResponse | None = None
    error_code: str | None = None
    error_message: str | None = None
