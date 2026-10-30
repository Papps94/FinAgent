"""Run the document-driven knowledge pipeline for deterministic analysis."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app.accounting_basis import qualify_statement_accounting_basis
from app.analysis_models import AnalysisRequest, AnalysisResponse, AnalysisResultStatus, AnalysisWarning
from app.analysis_service import analyze_financials, required_analysis_facts
from app.concept_mapping import ConceptMapper, OpenAIConceptMapper, map_statement_concepts
from app.document_store import DocumentJobStore
from app.embeddings import EmbeddingProvider, OpenAIEmbeddingProvider
from app.fact_repository import FactRepository, FactResolution, company_id_for_name
from app.fact_store import FactVerificationStatus
from app.financial_facts import AccountingBasis, ConsolidationScope, DataStatus, FinancialConcept, FinancialFact
from app.financial_knowledge_store import FinancialKnowledgeStore
from app.knowledge_compatibility import convert_mapping_run_to_financial_facts
from app.statement_context import StatementDocument
from app.statement_models import StatementType
from app.statement_extraction import (
    DEFAULT_KNOWLEDGE_DATABASE,
    OpenAIStatementExtractor,
    StatementExtractor,
    extract_statement_knowledge,
)
from app.vector_store import QdrantVectorStore


@dataclass(frozen=True)
class KnowledgeAnalysisProgress:
    stage: str


ProgressCallback = Callable[[KnowledgeAnalysisProgress], None]


class _CompatibleRepository:
    """Prefer compatible knowledge facts, with explicit conservative v4 fallback."""

    def __init__(
        self,
        production: FactRepository,
        knowledge: tuple[FinancialFact, ...],
        document_coverage: dict[str, tuple[str, list[int]]],
    ):
        self.production = production
        self.document_coverage = document_coverage
        grouped: dict[tuple[str, int, FinancialConcept], list[FinancialFact]] = defaultdict(list)
        for fact in knowledge:
            grouped[(company_id_for_name(fact.company), fact.fiscal_period.fiscal_year, fact.concept)].append(fact)
        self.knowledge = grouped
        self.used_fallbacks: set[tuple[str, int, FinancialConcept]] = set()
        self.conflicts: set[tuple[str, int, FinancialConcept]] = set()

    def coverage(self):
        merged = dict(self.production.coverage())
        for company_id, (name, years) in self.document_coverage.items():
            if company_id in merged:
                current_name, current_years = merged[company_id]
                merged[company_id] = (current_name, sorted(set(current_years) | set(years)))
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
            company_id,
            fiscal_year,
            concept,
            accounting_basis=accounting_basis,
            consolidation_scope=consolidation_scope,
        )
        candidates = [
            fact for fact in self.knowledge.get(key, ())
            if fact.accounting_basis == accounting_basis
            and fact.consolidation_scope == consolidation_scope
            and fact.status == DataStatus.AVAILABLE
        ]
        if len(candidates) > 1:
            identities = {
                (
                    fact.normalized_value(), fact.currency, fact.accounting_basis,
                    fact.consolidation_scope, fact.attribution_scope,
                    fact.fiscal_period,
                )
                for fact in candidates
            }
            if len(identities) != 1:
                self.conflicts.add(key)
                return FactResolution(DataStatus.AMBIGUOUS, None, None, ("multiple compatible knowledge facts disagree",))
            candidates = sorted(
                candidates,
                key=lambda fact: (
                    fact.source_document_year == fiscal_year,
                    fact.source_document_year,
                    fact.fact_id,
                ),
                reverse=True,
            )[:1]
        if candidates:
            candidate = candidates[0]
            if production.status == DataStatus.AVAILABLE and production.fact is not None:
                if (
                    production.fact.normalized_value() != candidate.normalized_value()
                    or production.fact.currency != candidate.currency
                    or production.fact.attribution_scope != candidate.attribution_scope
                    or production.fact.fiscal_period != candidate.fiscal_period
                ):
                    self.conflicts.add(key)
                    return FactResolution(
                        DataStatus.AMBIGUOUS,
                        None,
                        None,
                        ("knowledge and v4 verified facts conflict; neither was selected",),
                    )
            return FactResolution(
                DataStatus.AVAILABLE,
                candidate,
                FactVerificationStatus.VERIFIED,
            )
        if production.status == DataStatus.AVAILABLE:
            self.used_fallbacks.add(key)
        return production


class KnowledgeAnalysisService:
    """Coordinate cached statement extraction, mapping, and unchanged formulas."""

    def __init__(
        self,
        document_store: DocumentJobStore,
        *,
        knowledge_store: FinancialKnowledgeStore | None = None,
        production_repository_factory: Callable[[], FactRepository] = FactRepository,
        embedding_factory: Callable[[], EmbeddingProvider] = OpenAIEmbeddingProvider,
        vector_store_factory: Callable[[], QdrantVectorStore] = QdrantVectorStore.from_environment,
        extractor_factory: Callable[[], StatementExtractor] = OpenAIStatementExtractor,
        mapper_factory: Callable[[], ConceptMapper] = OpenAIConceptMapper,
    ) -> None:
        self.document_store = document_store
        self.knowledge_store = knowledge_store or FinancialKnowledgeStore(DEFAULT_KNOWLEDGE_DATABASE)
        self.production_repository_factory = production_repository_factory
        self.embedding_factory = embedding_factory
        self.vector_store_factory = vector_store_factory
        self.extractor_factory = extractor_factory
        self.mapper_factory = mapper_factory

    def run(self, request: AnalysisRequest, progress: ProgressCallback | None = None) -> AnalysisResponse:
        report = progress or (lambda _event: None)
        production = self.production_repository_factory()
        requested_pairs = {(item.company_id, item.fiscal_year) for item in required_analysis_facts(request)}
        all_documents = self.document_store.list()
        document_coverage: dict[str, tuple[str, list[int]]] = {}
        for item in all_documents:
            if item.document.status.value != "completed":
                continue
            key = company_id_for_name(item.document.company)
            name, years = document_coverage.get(key, (item.document.company, []))
            document_coverage[key] = (name, sorted(set(years) | {item.document.reporting_year}))
        documents = []
        for company_id, year in sorted(requested_pairs):
            job = self.document_store.find_completed(company_id, year)
            if job is not None:
                documents.append(job)

        knowledge_facts: list[FinancialFact] = []
        pipeline_issues: list[tuple[str, int, str, str]] = []
        stage_failed = False
        for job in documents:
            document = job.document
            statement_document = StatementDocument(
                document_id=document.document_id,
                company=document.company,
                reporting_year=document.reporting_year,
                document_type=document.document_type,
                source_filename=job.stored_filename,
                pages_path=job.pages_path,
                chunks_path=job.chunks_path,
                document_content_sha256=job.content_sha256,
            )
            for statement_type in StatementType:
                stage = "extraction"
                try:
                    report(KnowledgeAnalysisProgress("extracting"))
                    extraction = extract_statement_knowledge(
                        statement_document,
                        self.embedding_factory(),
                        self.vector_store_factory(),
                        self.extractor_factory(),
                        self.knowledge_store,
                        statement_type=statement_type,
                    )
                    stage = "mapping"
                    report(KnowledgeAnalysisProgress("mapping"))
                    mapping = map_statement_concepts(
                        extraction.inventory,
                        self.mapper_factory(),
                        self.knowledge_store,
                    )
                    stage = "accounting-basis qualification"
                    qualification = qualify_statement_accounting_basis(
                        extraction.inventory, statement_document, self.knowledge_store
                    ).qualification
                    stage = "fact validation"
                    compatible = convert_mapping_run_to_financial_facts(
                        extraction.inventory,
                        mapping.result,
                        accounting_basis_qualification=qualification,
                    )
                    knowledge_facts.extend(compatible.facts)
                    for issue_code, count in sorted(Counter(issue.code for issue in compatible.issues).items()):
                        pipeline_issues.append((
                            company_id_for_name(document.company), document.reporting_year,
                            "knowledge_pipeline_issue",
                            f"{statement_type.value}: {count} {issue_code} exclusion(s); review the knowledge inventory.",
                        ))
                    coverage = getattr(extraction.inventory, "coverage", None)
                    if coverage is not None and coverage.omitted_rows:
                        pipeline_issues.append((
                            company_id_for_name(document.company), document.reporting_year,
                            "knowledge_pipeline_issue",
                            f"{statement_type.value}: {len(coverage.omitted_rows)} potentially omitted numeric rows require review.",
                        ))
                except Exception:
                    stage_failed = True
                    pipeline_issues.append((
                        company_id_for_name(document.company), document.reporting_year,
                        "knowledge_statement_stage_failed",
                        f"{statement_type.value}: {stage} did not complete; this statement's knowledge is incomplete. Existing verified v4 facts remain available where applicable.",
                    ))

        report(KnowledgeAnalysisProgress("calculating"))
        repository = _CompatibleRepository(production, tuple(knowledge_facts), document_coverage)
        response = analyze_financials(request, repository=repository)
        warnings = list(response.warnings)
        for company_id, year, code, message in pipeline_issues:
            warnings.append(AnalysisWarning(code=code, message=message, company_id=company_id, fiscal_year=year))
        for company_id, year, concept in sorted(repository.used_fallbacks, key=lambda item: (item[0], item[1], item[2].value)):
            warnings.append(AnalysisWarning(
                code="v4_fallback",
                message=f"{concept.value.replace('_', ' ').title()} uses an existing verified v4 fact because no compatible knowledge fact was available.",
                company_id=company_id,
                fiscal_year=year,
            ))
        for company_id, year, concept in sorted(repository.conflicts, key=lambda item: (item[0], item[1], item[2].value)):
            warnings.append(AnalysisWarning(
                code="knowledge_v4_conflict",
                message=f"{concept.value.replace('_', ' ').title()} is unavailable because verified knowledge and v4 values conflict.",
                company_id=company_id,
                fiscal_year=year,
            ))
        missing_documents = requested_pairs - {
            (company_id_for_name(job.document.company), job.document.reporting_year) for job in documents
        }
        for company_id, year in sorted(missing_documents):
            warnings.append(AnalysisWarning(
                code="knowledge_document_unavailable",
                message="No completed indexed report is available; existing verified v4 facts were used where possible.",
                company_id=company_id,
                fiscal_year=year,
            ))
        return response.model_copy(update={
            "warnings": warnings,
            "status": AnalysisResultStatus.PARTIAL
            if stage_failed and response.status == AnalysisResultStatus.COMPLETE
            else response.status,
        })
