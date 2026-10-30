"""Chat-only resolution of missing inputs for deterministic financial analysis."""

from __future__ import annotations

import os
import tempfile
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.analysis_models import AnalysisRequest, AnalysisResponse
from app.analysis_service import (
    AnalysisFactRequirement,
    analyze_financials,
    required_analysis_facts,
)
from app.document_store import DocumentJobStore
from app.embeddings import OpenAIEmbeddingProvider
from app.fact_extraction import OpenAIFactExtractor, extract_financial_facts
from app.fact_repository import FactRepository
from app.fact_store import (
    FactMergeIdentity,
    FactVerificationStatus,
    fact_merge_identity,
    load_fact_records,
    merge_extracted_fact_records,
    write_fact_records,
)
from app.financial_facts import DataStatus
from app.vector_store import QdrantVectorStore


ExtractionRunner = Callable[..., Any]


@dataclass(frozen=True)
class FactResolutionAttempt:
    company_id: str
    fiscal_year: int
    concepts: tuple[str, ...]
    outcome: str
    issues: tuple[str, ...] = ()
    candidates: tuple[dict[str, Any], ...] = ()
    extraction_invoked: bool = False
    missing_concepts: tuple[str, ...] = ()
    review_required_concepts: tuple[str, ...] = ()

    def as_payload(self) -> dict[str, Any]:
        return {
            "company_id": self.company_id,
            "fiscal_year": self.fiscal_year,
            "concepts": list(self.concepts),
            "outcome": self.outcome,
            "issues": list(self.issues),
            "candidates_requiring_review": list(self.candidates),
            "missing_concepts": list(self.missing_concepts),
            "review_required_concepts": list(self.review_required_concepts),
        }


@dataclass(frozen=True)
class OnDemandAnalysisResult:
    response: AnalysisResponse
    repository: FactRepository
    attempts: tuple[FactResolutionAttempt, ...]

    @property
    def extraction_triggered(self) -> bool:
        """Whether at least one resolution attempt invoked the extraction pipeline."""

        return any(attempt.extraction_invoked for attempt in self.attempts)


def _default_job_store() -> DocumentJobStore:
    path = Path(os.getenv("FINAGENT_JOB_DB", "data/state/document_jobs.sqlite3"))
    store = DocumentJobStore(path)
    store.initialize()
    return store


def _requirements_to_resolve(
    request: AnalysisRequest, repository: FactRepository
) -> list[tuple[AnalysisFactRequirement, str]]:
    pending: list[tuple[AnalysisFactRequirement, str]] = []
    for requirement in required_analysis_facts(request):
        resolution = repository.resolve(
            requirement.company_id,
            requirement.fiscal_year,
            requirement.concept,
            accounting_basis=request.accounting_basis,
            consolidation_scope=request.consolidation_scope,
        )
        if resolution.status == DataStatus.MISSING:
            pending.append((requirement, "missing"))
        elif resolution.verification_status == FactVerificationStatus.REVIEW_REQUIRED:
            pending.append((requirement, "review_required"))
    return pending


def _review_candidates(records: list[Any]) -> tuple[dict[str, Any], ...]:
    candidates: list[dict[str, Any]] = []
    for record in records:
        if record.verification_status == FactVerificationStatus.VERIFIED:
            continue
        for candidate in record.candidate_audit:
            candidates.append(
                {
                    "concept": candidate.concept,
                    "value_text": candidate.value_text,
                    "source_chunk_id": candidate.source_chunk_id,
                    "evidence_quote": candidate.evidence_quote,
                    "verification_status": record.verification_status.value,
                    "issues": list(record.validation_issues),
                }
            )
    return tuple(candidates)


def resolve_and_analyze_financials(
    request: AnalysisRequest,
    *,
    embedding_provider: Any | None = None,
    vector_store: Any | None = None,
    repository_factory: Callable[[], FactRepository] | None = None,
    job_store: DocumentJobStore | None = None,
    extractor: Any | None = None,
    extraction_runner: ExtractionRunner = extract_financial_facts,
) -> OnDemandAnalysisResult:
    """Resolve missing or explicitly review-required facts, then analyze.

    Non-verified records are never calculation inputs. The explicit resolution path may
    retry review-required identities, while verified available facts remain protected.
    """

    make_repository = repository_factory or FactRepository
    repository = make_repository()
    pending = _requirements_to_resolve(request, repository)
    if not pending:
        return OnDemandAnalysisResult(
            analyze_financials(request, repository), repository, ()
        )

    configured_job_store = job_store or _default_job_store()
    groups: dict[
        tuple[str, int], list[tuple[AnalysisFactRequirement, str]]
    ] = defaultdict(list)
    for requirement, resolution_state in pending:
        groups[(requirement.company_id, requirement.fiscal_year)].append(
            (requirement, resolution_state)
        )

    attempts: list[FactResolutionAttempt] = []
    provider = embedding_provider
    store = vector_store
    configured_extractor = extractor

    for (company_id, year), pending_requirements in sorted(groups.items()):
        concepts = tuple(
            sorted(item.concept.value for item, _ in pending_requirements)
        )
        missing_concepts = tuple(
            sorted(
                item.concept.value
                for item, state in pending_requirements
                if state == "missing"
            )
        )
        review_required_concepts = tuple(
            sorted(
                item.concept.value
                for item, state in pending_requirements
                if state == "review_required"
            )
        )
        attempt_states = {
            "missing_concepts": missing_concepts,
            "review_required_concepts": review_required_concepts,
        }
        extraction_invoked = False
        job = configured_job_store.find_completed(company_id, year)
        if job is None:
            attempts.append(
                FactResolutionAttempt(
                    company_id,
                    year,
                    concepts,
                    "unavailable",
                    ("no completed registered report is available",),
                    **attempt_states,
                )
            )
            continue
        if not configured_job_store.acquire_fact_lock(job.document.document_id):
            attempts.append(
                FactResolutionAttempt(
                    company_id,
                    year,
                    concepts,
                    "busy",
                    ("fact extraction is already running for this company and year",),
                    **attempt_states,
                )
            )
            continue

        try:
            repository = make_repository()
            still_unresolved: list[AnalysisFactRequirement] = []
            for item, _ in pending_requirements:
                resolution = repository.resolve(
                    item.company_id,
                    item.fiscal_year,
                    item.concept,
                    accounting_basis=request.accounting_basis,
                    consolidation_scope=request.consolidation_scope,
                )
                if (
                    resolution.status == DataStatus.MISSING
                    or resolution.verification_status
                    == FactVerificationStatus.REVIEW_REQUIRED
                ):
                    still_unresolved.append(item)
            if not still_unresolved:
                attempts.append(
                    FactResolutionAttempt(
                        company_id,
                        year,
                        concepts,
                        "already_resolved",
                        **attempt_states,
                    )
                )
                continue

            provider = provider or OpenAIEmbeddingProvider()
            store = store or QdrantVectorStore.from_environment()
            configured_extractor = configured_extractor or OpenAIFactExtractor()
            job.facts_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                prefix=".on-demand-facts-", dir=job.facts_path.parent
            ) as temporary_directory:
                temporary_path = Path(temporary_directory) / "facts.jsonl"
                extraction_invoked = True
                run = extraction_runner(
                    job.document.company,
                    year,
                    provider,
                    store,
                    configured_extractor,
                    output_path=temporary_path,
                )
                extracted = list(run.records)

            identities: set[FactMergeIdentity] = {
                (
                    job.document.company.casefold(),
                    year,
                    requirement.concept,
                    request.accounting_basis,
                    request.consolidation_scope,
                )
                for requirement in still_unresolved
            }
            selected = [
                record
                for record in extracted
                if fact_merge_identity(record) in identities
            ]
            if not selected:
                attempts.append(
                    FactResolutionAttempt(
                        company_id,
                        year,
                        concepts,
                        "failed",
                        ("extraction returned no records for the required facts",),
                        **attempt_states,
                    )
                )
                continue
            existing = load_fact_records(job.facts_path)
            merged = merge_extracted_fact_records(existing, selected, identities)
            write_fact_records(job.facts_path, merged)

            repository = make_repository()
            unresolved = [
                requirement
                for requirement in still_unresolved
                if repository.resolve(
                    requirement.company_id,
                    requirement.fiscal_year,
                    requirement.concept,
                    accounting_basis=request.accounting_basis,
                    consolidation_scope=request.consolidation_scope,
                ).status
                != DataStatus.AVAILABLE
            ]
            attempts.append(
                FactResolutionAttempt(
                    company_id,
                    year,
                    concepts,
                    "review_required" if unresolved else "verified",
                    tuple(
                        issue
                        for record in selected
                        if record.verification_status != FactVerificationStatus.VERIFIED
                        for issue in record.validation_issues
                    ),
                    _review_candidates(selected),
                    extraction_invoked=True,
                    **attempt_states,
                )
            )
        except Exception:
            attempts.append(
                FactResolutionAttempt(
                    company_id,
                    year,
                    concepts,
                    "failed",
                    ("financial fact extraction failed",),
                    extraction_invoked=extraction_invoked,
                    **attempt_states,
                )
            )
        finally:
            configured_job_store.release_fact_lock(job.document.document_id)

    repository = make_repository()
    return OnDemandAnalysisResult(
        analyze_financials(request, repository), repository, tuple(attempts)
    )
