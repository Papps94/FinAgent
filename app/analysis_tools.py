"""Chat-tool adapter for the existing deterministic analysis service."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.analysis_models import AnalysisRequest, AnalysisResponse
from app.agent_financial_tools import KnowledgeSnapshot, compare_financials, load_snapshot
from app.fact_repository import FactRepository
from app.models import AnswerSource


@dataclass(frozen=True)
class FinancialAnalysisToolResult:
    payload: dict[str, Any]
    sources: list[AnswerSource]


def _provenance_key(source: Any) -> tuple[object, ...]:
    return (
        source.chunk_id,
        source.source_filename,
        tuple(source.page_numbers),
        tuple(source.section_path),
        source.evidence_text,
    )


def _source_contexts(repository: FactRepository) -> dict[tuple[object, ...], tuple[str, int]]:
    """Map persisted provenance to its company and fiscal year."""

    contexts: dict[tuple[object, ...], tuple[str, int]] = {}
    for record in repository.production.records():
        context = (record.company, record.fact.source_document_year)
        for source in record.fact.provenance:
            key = _provenance_key(source)
            existing = contexts.get(key)
            if existing is not None and existing != context:
                raise ValueError("Financial source provenance has conflicting contexts")
            contexts[key] = context
    for fact in getattr(repository, "facts", ()):
        context = (fact.company, fact.source_document_year)
        for source in fact.provenance:
            key = _provenance_key(source)
            existing = contexts.get(key)
            if existing is not None and existing != context:
                raise ValueError("Financial source provenance has conflicting contexts")
            contexts[key] = context
    return contexts


def _remap_source_ids(values: list[str], mapping: dict[str, str]) -> list[str]:
    return [mapping[source_id] for source_id in values]


def run_financial_analysis(
    request: AnalysisRequest,
    *,
    source_id_start: int = 1,
    repository: FactRepository | None = None,
    provider: Any | None = None,
    store: Any | None = None,
) -> FinancialAnalysisToolResult:
    """Adapt cached knowledge/v4 analysis without triggering extraction."""

    if source_id_start < 1:
        raise ValueError("source_id_start must be positive")
    snapshot = (repository if isinstance(repository, KnowledgeSnapshot)
                else load_snapshot(production=repository))
    response, configured_repository = compare_financials(request, snapshot=snapshot)
    source_id_mapping = {
        source.source_id: f"S{source_id_start + index}"
        for index, source in enumerate(response.sources)
    }
    contexts = _source_contexts(configured_repository)

    api_sources: list[AnswerSource] = []
    tool_sources: list[dict[str, Any]] = []
    for source in response.sources:
        source_id = source_id_mapping[source.source_id]
        context = contexts.get(_provenance_key(source))
        if context is None:
            raise ValueError("Financial analysis source is not backed by a persisted fact")
        company, reporting_year = context
        tool_sources.append(
            {
                "source_id": source_id,
                "chunk_id": source.chunk_id,
                "source_filename": source.source_filename,
                "page_numbers": source.page_numbers,
                "section_path": source.section_path,
                "evidence_text": source.evidence_text,
                "company": company,
                "reporting_year": reporting_year,
            }
        )
        api_sources.append(
            AnswerSource(
                source_id=source_id,
                chunk_id=source.chunk_id,
                company=company,
                reporting_year=reporting_year,
                document_type="Financial report",
                source_filename=source.source_filename,
                page_numbers=source.page_numbers,
                section_path=source.section_path,
                content_type="verified_financial_fact",
                similarity_score=1.0,
                evidence_text=source.evidence_text,
            )
        )

    observations = []
    unavailable = []
    for item in response.observations:
        value = item.model_dump(mode="json")
        value["source_ids"] = _remap_source_ids(item.source_ids, source_id_mapping)
        value["origin"] = configured_repository.origin_for(
            item.company_id, item.fiscal_year, item.concept
        )
        observations.append(value)
        if item.status.value != "available":
            unavailable.append(
                {
                    "item_id": item.observation_id,
                    "status": item.status.value,
                    "issues": item.issues,
                }
            )

    calculated_metrics = []
    for item in response.calculated_metrics:
        value = item.model_dump(mode="json")
        value["source_ids"] = _remap_source_ids(item.source_ids, source_id_mapping)
        calculated_metrics.append(value)
        if item.status.value != "available":
            unavailable.append(
                {
                    "item_id": item.metric_id,
                    "status": item.status.value,
                    "issues": item.issues,
                }
            )

    data_origins = {company_id: configured_repository.origin(company_id)
                    for company_id in request.company_ids}
    warnings = [item.model_dump(mode="json") for item in response.warnings]
    for company_id, year, concept in sorted(
        configured_repository.used_fallbacks,
        key=lambda item: (item[0], item[1], item[2].value),
    ):
        warnings.append({
            "code": "v4_fallback", "company_id": company_id, "fiscal_year": year,
            "measure": concept.value,
            "message": "This measure uses an existing verified v4 fact because no compatible validated SQLite measure was available.",
        })
    for company_id, year, concept in sorted(
        configured_repository.conflicts,
        key=lambda item: (item[0], item[1], item[2].value),
    ):
        warnings.append({
            "code": "knowledge_v4_conflict", "company_id": company_id,
            "fiscal_year": year, "measure": concept.value,
            "message": "Validated SQLite and v4 facts conflict; neither value was used.",
        })
    for company_id, year, concept in sorted(
        configured_repository.blocked_fallbacks,
        key=lambda item: (item[0], item[1], item[2].value),
    ):
        warnings.append({
            "code": "knowledge_fallback_blocked", "company_id": company_id,
            "fiscal_year": year, "measure": concept.value,
            "message": "An unresolved SQLite candidate requires review; a v4 value was not substituted.",
        })
    if len(set(data_origins.values())) > 1 or "mixed" in data_origins.values():
        warnings.append({
            "code": "mixed_data_origins",
            "message": "Comparison includes SQLite knowledge and explicitly labeled v4 fallback data; inspect provenance and comparability.",
            "company_id": None, "fiscal_year": None, "measure": None,
        })
    payload = {
        "ok": True,
        "status": response.status.value,
        "selection": response.selection.model_dump(mode="json"),
        "financial_facts": observations,
        "calculated_metrics": calculated_metrics,
        "comparisons": [item.model_dump(mode="json") for item in response.comparisons],
        "unavailable_or_non_comparable": unavailable,
        "warnings": warnings,
        "sources": tool_sources,
        "fact_resolution": {
            "extraction_triggered": False,
            "attempts": [],
        },
        "data_origins": data_origins,
    }
    return FinancialAnalysisToolResult(payload=payload, sources=api_sources)
