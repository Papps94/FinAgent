"""Typed financial facts and normalization rules.

This module models facts that have already been identified. It deliberately does
not extract facts from documents; extraction belongs to a later V10 phase.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class DataStatus(str, Enum):
    """Whether a fact or calculation is safe to use."""

    AVAILABLE = "available"
    MISSING = "missing"
    AMBIGUOUS = "ambiguous"
    INVALID = "invalid"
    NOT_COMPARABLE = "not_comparable"


class PeriodType(str, Enum):
    DURATION = "duration"
    INSTANT = "instant"


class FinancialConcept(str, Enum):
    REVENUE = "revenue"
    OPERATING_PROFIT = "operating_profit"
    NET_INCOME = "net_income"
    NET_INCOME_TOTAL = "net_income_total"
    TOTAL_ASSETS = "total_assets"
    CURRENT_ASSETS = "current_assets"
    TOTAL_EQUITY = "total_equity"
    EQUITY_ATTRIBUTABLE_TO_OWNERS = "equity_attributable_to_owners"
    TOTAL_LIABILITIES = "total_liabilities"
    CURRENT_LIABILITIES = "current_liabilities"
    TOTAL_DEBT = "total_debt"
    CASH_AND_CASH_EQUIVALENTS = "cash_and_cash_equivalents"
    OPERATING_CASH_FLOW = "operating_cash_flow"
    INVESTING_CASH_FLOW = "investing_cash_flow"
    FINANCING_CASH_FLOW = "financing_cash_flow"


class FinancialScale(str, Enum):
    UNIT = "unit"
    THOUSAND = "thousand"
    MILLION = "million"
    BILLION = "billion"

    @property
    def multiplier(self) -> Decimal:
        return {
            FinancialScale.UNIT: Decimal("1"),
            FinancialScale.THOUSAND: Decimal("1000"),
            FinancialScale.MILLION: Decimal("1000000"),
            FinancialScale.BILLION: Decimal("1000000000"),
        }[self]


class AccountingBasis(str, Enum):
    IFRS = "ifrs"
    ADJUSTED = "adjusted"
    LOCAL_GAAP = "local_gaap"
    OTHER = "other"


class ConsolidationScope(str, Enum):
    CONSOLIDATED = "consolidated"
    PARENT_COMPANY = "parent_company"
    SEGMENT = "segment"
    OTHER = "other"


class AttributionScope(str, Enum):
    """Whose income or equity is represented by a fact."""

    NOT_APPLICABLE = "not_applicable"
    TOTAL = "total"
    OWNERS_OF_PARENT = "owners_of_parent"


EXPECTED_ATTRIBUTION = {
    FinancialConcept.REVENUE: AttributionScope.NOT_APPLICABLE,
    FinancialConcept.OPERATING_PROFIT: AttributionScope.NOT_APPLICABLE,
    FinancialConcept.NET_INCOME: AttributionScope.OWNERS_OF_PARENT,
    FinancialConcept.NET_INCOME_TOTAL: AttributionScope.TOTAL,
    FinancialConcept.TOTAL_ASSETS: AttributionScope.TOTAL,
    FinancialConcept.CURRENT_ASSETS: AttributionScope.TOTAL,
    FinancialConcept.TOTAL_EQUITY: AttributionScope.TOTAL,
    FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS: AttributionScope.OWNERS_OF_PARENT,
    FinancialConcept.TOTAL_LIABILITIES: AttributionScope.TOTAL,
    FinancialConcept.CURRENT_LIABILITIES: AttributionScope.TOTAL,
    FinancialConcept.TOTAL_DEBT: AttributionScope.TOTAL,
    FinancialConcept.CASH_AND_CASH_EQUIVALENTS: AttributionScope.TOTAL,
    FinancialConcept.OPERATING_CASH_FLOW: AttributionScope.TOTAL,
    FinancialConcept.INVESTING_CASH_FLOW: AttributionScope.TOTAL,
    FinancialConcept.FINANCING_CASH_FLOW: AttributionScope.TOTAL,
}


class FiscalPeriod(BaseModel):
    model_config = ConfigDict(frozen=True)

    fiscal_year: int = Field(ge=1900, le=2200)
    start_date: date
    end_date: date
    period_type: PeriodType

    @model_validator(mode="after")
    def validate_dates(self) -> "FiscalPeriod":
        if self.period_type == PeriodType.DURATION and self.start_date >= self.end_date:
            raise ValueError("a duration period requires start_date before end_date")
        if self.period_type == PeriodType.INSTANT and self.start_date != self.end_date:
            raise ValueError("an instant period requires identical start_date and end_date")
        return self


class SourceProvenance(BaseModel):
    """Document evidence supporting a financial fact."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(min_length=1)
    source_filename: str = Field(min_length=1)
    page_numbers: tuple[int, ...] = Field(min_length=1)
    section_path: tuple[str, ...] = ()
    evidence_text: str | None = None

    @field_validator("chunk_id", "source_filename")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("value must not be blank")
        return stripped

    @field_validator("page_numbers", mode="before")
    @classmethod
    def normalize_pages(cls, value: object) -> tuple[int, ...]:
        if not isinstance(value, (list, tuple, set)):
            raise ValueError("page_numbers must be a sequence")
        pages = tuple(sorted(set(value)))
        if not pages or any(not isinstance(page, int) or page < 1 for page in pages):
            raise ValueError("page_numbers must contain positive integers")
        return pages

    @field_validator("section_path", mode="before")
    @classmethod
    def normalize_section_path(cls, value: object) -> tuple[str, ...]:
        if value is None:
            return ()
        if not isinstance(value, (list, tuple)):
            raise ValueError("section_path must be a sequence")
        return tuple(str(part).strip() for part in value if str(part).strip())


class FinancialFact(BaseModel):
    """A single financial value together with its meaning and evidence."""

    model_config = ConfigDict(frozen=True)

    fact_id: str = Field(min_length=1)
    concept: FinancialConcept
    company: str = Field(min_length=1)
    fiscal_period: FiscalPeriod
    value: Decimal | None
    currency: str | None
    scale: FinancialScale | None
    accounting_basis: AccountingBasis
    consolidation_scope: ConsolidationScope
    attribution_scope: AttributionScope = AttributionScope.NOT_APPLICABLE
    segment_name: str | None = None
    source_document_year: int = Field(ge=1900, le=2200)
    status: DataStatus = DataStatus.AVAILABLE
    provenance: tuple[SourceProvenance, ...] = ()
    issues: tuple[str, ...] = ()
    restated: bool = False

    @field_validator("fact_id", "company")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("value must not be blank")
        return stripped

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str | None) -> str | None:
        if value is None:
            return None
        currency = value.strip().upper()
        if len(currency) != 3 or not currency.isalpha():
            raise ValueError("currency must be a three-letter alphabetic code")
        return currency

    @field_validator("value", mode="before")
    @classmethod
    def normalize_decimal(cls, value: object) -> object:
        # Decimal(str(...)) prevents binary float artifacts from entering metrics.
        if isinstance(value, float):
            return Decimal(str(value))
        return value

    @field_validator("segment_name")
    @classmethod
    def normalize_segment_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @model_validator(mode="after")
    def validate_fact(self) -> "FinancialFact":
        if self.consolidation_scope == ConsolidationScope.SEGMENT:
            if self.segment_name is None:
                raise ValueError("segment scope requires segment_name")
        elif self.segment_name is not None:
            raise ValueError("segment_name is only valid for segment scope")

        if self.status == DataStatus.AVAILABLE:
            if self.value is None or self.currency is None or self.scale is None:
                raise ValueError("available facts require value, currency, and scale")
            if not self.value.is_finite():
                raise ValueError("fact value must be finite")
            if not self.provenance:
                raise ValueError("available facts require provenance")
        else:
            if self.value is not None:
                raise ValueError("unavailable facts must not contain a numeric value")
            if not self.issues:
                raise ValueError("unavailable facts require at least one issue")
        return self

    def normalized_value(self) -> Decimal | None:
        """Return the value in currency units, without changing the stored fact."""
        if self.status != DataStatus.AVAILABLE or self.value is None or self.scale is None:
            return None
        return self.value * self.scale.multiplier
