"""Read-only access and conservative resolution for persisted financial facts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from app.fact_store import FactVerificationStatus, PersistedFactRecord, load_fact_records
from app.financial_facts import (
    AccountingBasis,
    ConsolidationScope,
    DataStatus,
    FinancialConcept,
    FinancialFact,
)


def company_id_for_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")


@dataclass(frozen=True)
class FactResolution:
    status: DataStatus
    fact: FinancialFact | None
    verification_status: FactVerificationStatus | None
    issues: tuple[str, ...] = ()


class FactRepository:
    """Load the small JSONL fact corpus and resolve facts without guessing."""

    def __init__(self, data_root: Path = Path("data/processed")) -> None:
        self.data_root = data_root
        paths = sorted(self.data_root.glob("*/*/facts.jsonl"))
        self._records = tuple(
            record for path in paths for record in load_fact_records(path)
        )

    def records(self) -> list[PersistedFactRecord]:
        return list(self._records)

    def coverage(self) -> dict[str, tuple[str, list[int]]]:
        result: dict[str, tuple[str, list[int]]] = {}
        years_by_company: dict[str, set[int]] = {}
        names: dict[str, str] = {}
        for record in self.records():
            if (
                record.verification_status != FactVerificationStatus.VERIFIED
                or record.fact.status != DataStatus.AVAILABLE
            ):
                continue
            company_id = company_id_for_name(record.company)
            names[company_id] = record.company
            years_by_company.setdefault(company_id, set()).add(record.reporting_year)
        for company_id in sorted(years_by_company):
            result[company_id] = (
                names[company_id],
                sorted(years_by_company[company_id]),
            )
        return result

    def resolve(
        self,
        company_id: str,
        fiscal_year: int,
        concept: FinancialConcept,
        *,
        accounting_basis: AccountingBasis,
        consolidation_scope: ConsolidationScope,
    ) -> FactResolution:
        candidates = [
            record
            for record in self.records()
            if company_id_for_name(record.company) == company_id
            and record.fact.fiscal_period.fiscal_year == fiscal_year
            and record.fact.concept == concept
            and record.fact.accounting_basis == accounting_basis
            and record.fact.consolidation_scope == consolidation_scope
        ]
        if not candidates:
            return FactResolution(
                status=DataStatus.MISSING,
                fact=None,
                verification_status=None,
                issues=("no matching persisted fact",),
            )

        usable = [
            record
            for record in candidates
            if record.verification_status == FactVerificationStatus.VERIFIED
            and record.fact.status == DataStatus.AVAILABLE
        ]
        if len(usable) == 1 and len(candidates) == 1:
            record = usable[0]
            return FactResolution(
                status=DataStatus.AVAILABLE,
                fact=record.fact,
                verification_status=record.verification_status,
            )

        if len(usable) > 1:
            values = {record.fact.normalized_value() for record in usable}
            issue = (
                "multiple verified facts have conflicting values"
                if len(values) > 1
                else "multiple verified facts match the requested identity"
            )
            return FactResolution(
                status=DataStatus.AMBIGUOUS,
                fact=None,
                verification_status=None,
                issues=(issue,),
            )

        if len(candidates) == 1:
            record = candidates[0]
            return FactResolution(
                status=record.fact.status,
                fact=record.fact,
                verification_status=record.verification_status,
                issues=tuple(
                    dict.fromkeys((*record.validation_issues, *record.fact.issues))
                ) or ("persisted fact is not verified and available",),
            )

        status = max(
            (record.fact.status for record in candidates),
            key={
                DataStatus.INVALID: 4,
                DataStatus.AMBIGUOUS: 3,
                DataStatus.MISSING: 2,
                DataStatus.NOT_COMPARABLE: 1,
                DataStatus.AVAILABLE: 0,
            }.__getitem__,
        )
        issues = tuple(
            dict.fromkeys(
                issue
                for record in candidates
                for issue in (*record.validation_issues, *record.fact.issues)
            )
        ) or ("no verified available fact",)
        return FactResolution(
            status=status,
            fact=None,
            verification_status=None,
            issues=issues,
        )
