"""Shared, read-only availability policy for SQLite knowledge and verified v4 facts."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from app.fact_repository import FactRepository, FactResolution, company_id_for_name
from app.fact_store import FactVerificationStatus
from app.financial_facts import (
    AccountingBasis, ConsolidationScope, DataStatus, FinancialConcept, FinancialFact,
    EXPECTED_ATTRIBUTION,
)


FactKey = tuple[str, int, FinancialConcept]


class CompatibleFinancialRepository:
    """Resolve an exact fact identity, never substituting an uncertain mapping.

    A verified SQLite fact wins when it agrees with verified v4. A verified v4
    fact is used only when no compatible SQLite fact or unresolved exact-key
    knowledge issue exists. Conflicts stay unavailable. Formula comparability
    remains the responsibility of the existing deterministic metric engine.
    """

    def __init__(
        self,
        production: FactRepository,
        knowledge: Iterable[FinancialFact],
        document_coverage: dict[str, tuple[str, list[int]]] | None = None,
        knowledge_issues: dict[FactKey, Iterable[str]] | None = None,
    ) -> None:
        self.production = production
        self.facts = list(knowledge)
        self.document_coverage = document_coverage or {}
        self.issues = {key: tuple(values) for key, values in (knowledge_issues or {}).items()}
        grouped: dict[FactKey, list[FinancialFact]] = defaultdict(list)
        for fact in self.facts:
            grouped[(company_id_for_name(fact.company), fact.fiscal_period.fiscal_year,
                     fact.concept)].append(fact)
        self.knowledge = grouped
        self.knowledge_companies = set(self.document_coverage) | {
            key[0] for key in grouped
        } | {key[0] for key in self.issues}
        self.used_fallbacks: set[FactKey] = set()
        self.blocked_fallbacks: set[FactKey] = set()
        self.conflicts: set[FactKey] = set()
        self.selected_origins: dict[FactKey, str] = {}

    def coverage(self) -> dict[str, tuple[str, list[int]]]:
        merged = dict(self.production.coverage())
        for company_id, (name, years) in self.document_coverage.items():
            if company_id in merged:
                old_name, old_years = merged[company_id]
                merged[company_id] = (old_name, sorted(set(old_years) | set(years)))
            else:
                merged[company_id] = (name, sorted(set(years)))
        return merged

    def resolve(
        self,
        company_id: str,
        fiscal_year: int,
        concept: FinancialConcept,
        *,
        accounting_basis: AccountingBasis,
        consolidation_scope: ConsolidationScope,
    ) -> FactResolution:
        key = (company_id, fiscal_year, concept)
        production = self.production.resolve(
            company_id, fiscal_year, concept,
            accounting_basis=accounting_basis,
            consolidation_scope=consolidation_scope,
        )
        candidates = [
            fact for fact in self.knowledge.get(key, ())
            if fact.accounting_basis == accounting_basis
            and fact.consolidation_scope == consolidation_scope
            and fact.status == DataStatus.AVAILABLE
        ]
        expected_attribution = EXPECTED_ATTRIBUTION.get(concept)
        if expected_attribution is not None:
            mismatched = [fact for fact in candidates
                          if fact.attribution_scope != expected_attribution]
            if mismatched:
                return FactResolution(DataStatus.NOT_COMPARABLE, None, None,
                                      ("knowledge attribution does not match the requested concept",))
            if (production.status == DataStatus.AVAILABLE and production.fact is not None
                    and production.fact.attribution_scope != expected_attribution):
                return FactResolution(DataStatus.NOT_COMPARABLE, None, None,
                                      ("v4 attribution does not match the requested concept",))
        identities = {
            (fact.normalized_value(), fact.currency, fact.accounting_basis,
             fact.consolidation_scope, fact.attribution_scope, fact.fiscal_period)
            for fact in candidates
        }
        if key in self.issues:
            reasons = self.issues[key] or ("knowledge candidate is not verified",)
            if (production.status == DataStatus.AVAILABLE
                    and production.verification_status == FactVerificationStatus.VERIFIED):
                self.blocked_fallbacks.add(key)
            status = (DataStatus.AMBIGUOUS if any(
                "ambiguous" in item or "conflict" in item for item in reasons
            ) else DataStatus.MISSING)
            return FactResolution(status, None, None, reasons)
        if len(identities) > 1:
            self.conflicts.add(key)
            return FactResolution(DataStatus.AMBIGUOUS, None, None,
                                  ("multiple compatible knowledge facts disagree",))
        if candidates:
            candidate = sorted(candidates, key=lambda fact: (
                fact.source_document_year == fiscal_year,
                fact.source_document_year, fact.fact_id,
            ), reverse=True)[0]
            if (production.status == DataStatus.AVAILABLE and production.fact is not None
                    and (production.fact.normalized_value(), production.fact.currency,
                         production.fact.accounting_basis,
                         production.fact.consolidation_scope,
                         production.fact.attribution_scope,
                         production.fact.fiscal_period) not in identities):
                self.conflicts.add(key)
                return FactResolution(DataStatus.AMBIGUOUS, None, None,
                                      ("knowledge and v4 verified facts conflict; neither was selected",))
            self.selected_origins[key] = "sqlite_knowledge"
            return FactResolution(DataStatus.AVAILABLE, candidate,
                                  FactVerificationStatus.VERIFIED)
        if (production.status == DataStatus.AVAILABLE and production.fact is not None
                and production.verification_status == FactVerificationStatus.VERIFIED):
            self.used_fallbacks.add(key)
            self.selected_origins[key] = "v4_fallback"
        return production

    def origin_for(self, company_id: str, fiscal_year: int,
                   concept: FinancialConcept) -> str:
        return self.selected_origins.get((company_id, fiscal_year, concept), "unavailable")

    def origin(self, company_id: str) -> str:
        """Summary only; individual facts must use origin_for()."""
        used = {value for key, value in self.selected_origins.items()
                if key[0] == company_id}
        if len(used) > 1:
            return "mixed"
        if used:
            return next(iter(used))
        return "unavailable"
