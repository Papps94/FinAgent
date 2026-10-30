"""Public contracts for asynchronous financial PDF reports."""

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.analysis_models import AnalysisRequest


class ReportType(str, Enum):
    SINGLE_COMPANY = "single_company"
    COMPANY_COMPARISON = "company_comparison"


class ReportRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    report_type: ReportType
    company_ids: list[str] = Field(min_length=1, max_length=5)
    fiscal_years: list[int] = Field(min_length=1, max_length=10)
    focus_areas: list[Literal["profitability", "cash_flow", "liquidity", "growth"]] = Field(default_factory=list, max_length=4)
    analytical_brief: str = Field(default="", max_length=2000)
    model: str | None = Field(default=None, max_length=100)
    reasoning_effort: str | None = Field(default=None, max_length=20)

    @model_validator(mode="after")
    def valid_selection(self) -> "ReportRequest":
        companies = list(dict.fromkeys(item.strip().lower() for item in self.company_ids))
        if any(not company for company in companies):
            raise ValueError("Company IDs cannot be blank")
        years = sorted(set(self.fiscal_years))
        if any(isinstance(year, bool) or not 1900 <= year <= 2200 for year in years):
            raise ValueError("Fiscal years must be between 1900 and 2200")
        if self.report_type == ReportType.SINGLE_COMPANY and len(companies) != 1:
            raise ValueError("Single-company reports require exactly one company")
        if self.report_type == ReportType.COMPANY_COMPARISON and len(companies) < 2:
            raise ValueError("Comparison reports require at least two companies")
        object.__setattr__(self, "company_ids", companies)
        object.__setattr__(self, "fiscal_years", years)
        object.__setattr__(self, "focus_areas", list(dict.fromkeys(self.focus_areas)))
        object.__setattr__(self, "analytical_brief", self.analytical_brief.strip())
        return self

    def analysis_request(self) -> AnalysisRequest:
        """Include prior-year evidence for any displayed revenue-growth result.

        The report renderer still presents only selected years. This read-only
        Analysis request supplies the underlying comparison observations and
        distinct source IDs needed to substantiate a growth statement.
        """
        from app.analysis_models import AnalysisMeasure

        return AnalysisRequest(
            company_ids=self.company_ids,
            fiscal_years=sorted(set(self.fiscal_years) |
                                {year - 1 for year in self.fiscal_years if year > 1900}),
            metrics=list(AnalysisMeasure),
        )


class ReportStatus(str, Enum):
    QUEUED = "queued"
    PREPARING = "preparing"
    COMMENTARY = "commentary"
    RENDERING = "rendering"
    COMPLETED = "completed"
    FAILED = "failed"


class ReportJob(BaseModel):
    model_config = ConfigDict(frozen=True)

    report_id: str
    request: ReportRequest
    status: ReportStatus
    attempt_count: int
    max_attempts: int
    created_at: datetime
    updated_at: datetime
    commentary_source: str | None = None
    commentary_attempted: bool | None = None
    commentary_accepted: bool | None = None
    commentary_fallback_reason: str | None = None
    report_mode: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    download_url: str | None = None
    model_requested: str | None = None
    model_used: str | None = None
    reasoning_effort_requested: str | None = None
    reasoning_effort_used: str | None = None
