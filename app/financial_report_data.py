"""Read cached validated financial knowledge for reports; never extract or map."""

from collections import Counter, defaultdict
import os
from pathlib import Path

from app.analysis_models import AnalysisRequest, AnalysisResponse, AnalysisWarning
from app.document_store import DocumentJobStore
from app.analysis_service import analyze_financials
from app.fact_repository import FactRepository, company_id_for_name
from app.financial_facts import FinancialConcept
from app.financial_knowledge_store import FinancialKnowledgeStore
from app.knowledge_analysis import _CompatibleRepository
from app.knowledge_compatibility import (
    compatibility_issues_by_key, convert_mapping_run_to_financial_facts,
)
from app.statement_extraction import DEFAULT_KNOWLEDGE_DATABASE


def prepare_report_analysis(
    request: AnalysisRequest,
    *,
    knowledge_store: FinancialKnowledgeStore | None = None,
    production_repository: FactRepository | None = None,
) -> AnalysisResponse:
    """Apply the existing compatibility bridge and Analysis formulas to cached runs.

    Only mappings for the latest completed inventory of each statement are used.
    Missing knowledge may use the existing verified v4 fallback, explicitly warned.
    """
    knowledge = knowledge_store or FinancialKnowledgeStore(DEFAULT_KNOWLEDGE_DATABASE)
    production = production_repository or FactRepository()
    requested = set(request.company_ids)
    latest = {}
    coverage: dict[str, tuple[str, list[int]]] = {}
    jobs_path = Path(os.getenv("FINAGENT_JOB_DB", "data/state/document_jobs.sqlite3"))
    if jobs_path.is_file():
        for stored in DocumentJobStore(jobs_path).list():
            document = stored.document
            if document.status.value != "completed":
                continue
            company_id = company_id_for_name(document.company)
            if company_id not in requested:
                continue
            name, years = coverage.get(company_id, (document.company, []))
            coverage[company_id] = (name, sorted(set(years) | {document.reporting_year}))
    for run in knowledge.list_concept_mappings():
        company_id = company_id_for_name(run.company)
        if company_id not in requested:
            continue
        inventory = knowledge.inventory_by_statement_id(run.statement_id)
        if inventory is None:
            continue
        current = knowledge.latest_inventory(
            company=inventory.company,
            reporting_year=inventory.reporting_year,
            statement_type=inventory.statement_type,
        )
        if current is None or current.statement_id != inventory.statement_id:
            continue
        key = (company_id, inventory.reporting_year, inventory.statement_type)
        latest[key] = (inventory, run)
        name, years = coverage.get(company_id, (inventory.company, []))
        coverage[company_id] = (name, sorted(set(years) | {inventory.reporting_year}))

    facts = []
    issues = []
    knowledge_issues: dict[tuple[str, int, FinancialConcept], list[str]] = defaultdict(list)
    for (company_id, year, statement_type), (inventory, run) in sorted(
        latest.items(), key=lambda item: (item[0][0], item[0][1], item[0][2].value)
    ):
        qualification = knowledge.latest_validated_accounting_basis_qualification(
            inventory.statement_id
        )
        converted = convert_mapping_run_to_financial_facts(
            inventory, run, accounting_basis_qualification=qualification,
        )
        facts.extend(converted.facts)
        for key, values in compatibility_issues_by_key(
            converted, inventory, run
        ).items():
            knowledge_issues[key].extend(values)
        for code, count in Counter(issue.code for issue in converted.issues).items():
            issues.append(AnalysisWarning(
                code="knowledge_report_exclusion",
                message=f"{statement_type.value}: {count} {code} exclusion(s); review cached knowledge.",
                company_id=company_id, fiscal_year=year,
            ))

    repository = _CompatibleRepository(production, tuple(facts), coverage,
                                       knowledge_issues)
    response = analyze_financials(request, repository=repository)
    warnings = [*response.warnings, *issues]
    for company_id, year, concept in sorted(
        repository.used_fallbacks, key=lambda item: (item[0], item[1], item[2].value)
    ):
        warnings.append(AnalysisWarning(
            code="v4_fallback", company_id=company_id, fiscal_year=year,
            message=f"{concept.value.replace('_', ' ').title()} uses an existing verified v4 fact because no compatible cached knowledge fact was available.",
        ))
    for company_id, year, concept in sorted(
        repository.conflicts, key=lambda item: (item[0], item[1], item[2].value)
    ):
        warnings.append(AnalysisWarning(
            code="knowledge_v4_conflict", company_id=company_id, fiscal_year=year,
            message=f"{concept.value.replace('_', ' ').title()} is unavailable because knowledge and v4 verified facts conflict.",
        ))
    for company_id, year, concept in sorted(
        repository.blocked_fallbacks, key=lambda item: (item[0], item[1], item[2].value)
    ):
        warnings.append(AnalysisWarning(
            code="knowledge_fallback_blocked", company_id=company_id, fiscal_year=year,
            message=f"{concept.value.replace('_', ' ').title()} is unavailable: an unresolved SQLite candidate requires review; a v4 value was not substituted.",
        ))
    for company_id in request.company_ids:
        if repository.origin(company_id) == "mixed":
            warnings.append(AnalysisWarning(
                code="mixed_data_origins", company_id=company_id,
                message="This report uses validated SQLite and verified v4 facts; inspect source and comparability warnings.",
            ))
    return response.model_copy(update={"warnings": warnings})
