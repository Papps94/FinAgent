from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

from app.accounting_basis_models import (
    AccountingBasisEvidence,
    AccountingBasisQualification,
)
from app.concept_models import (
    ConceptMappingRecord,
    ConceptMappingRun,
    MappingConfidence,
    SemanticDecision,
)
from app.fact_repository import FactResolution
from app.fact_store import FactVerificationStatus
from app.financial_facts import (
    AccountingBasis,
    AttributionScope,
    ConsolidationScope,
    DataStatus,
    FinancialConcept,
    FinancialScale,
    PeriodType,
)
from app.financial_metrics import MetricName
from app.knowledge_compatibility import convert_mapping_run_to_financial_facts
from app.knowledge_shadow import run_shadow_comparison
from app.statement_models import (
    EvidenceRole,
    EvidenceSpanRecord,
    ExtractionCoverage,
    MeasurePresentation,
    ReportedAccountingBasis,
    ReportedAttribution,
    ReportedConsolidationScope,
    ReportedMeasureRecord,
    ReportedValueRecord,
    StatementInventory,
    StatementType,
    UnitKind,
    ValidationStatus,
)


def measure(
    identifier: str,
    label: str,
    concept_id: str,
    current: str,
    prior: str,
    attribution: ReportedAttribution,
    *,
    status: ValidationStatus = ValidationStatus.VALIDATED,
) -> tuple[ReportedMeasureRecord, EvidenceSpanRecord, ConceptMappingRecord]:
    span_id = f"span-{identifier}"
    span = EvidenceSpanRecord(
        evidence_span_id=span_id,
        role=EvidenceRole.VALUE_ROW,
        chunk_id="chunk-1",
        page_start=4,
        page_end=4,
        line_start=identifier.count("x") + 1,
        line_end=identifier.count("x") + 1,
        exact_text=f"{label} {current} {prior}",
        exact_text_sha256=(identifier * 64)[:64],
    )
    values = tuple(
        ReportedValueRecord(
            reported_value_id=f"{identifier}-{year}",
            fiscal_year=year,
            column_index=index,
            original_column_header=str(year),
            raw_value_text=raw,
            parsed_decimal=raw,
            period_start=date(year, 1, 1),
            period_end=date(year, 12, 31),
            period_type=PeriodType.DURATION,
            currency="EUR",
            scale=FinancialScale.MILLION,
            validation_status=ValidationStatus.VALIDATED,
            evidence_span_id=span_id,
        )
        for index, (year, raw) in enumerate(((2025, current), (2024, prior)))
    )
    reported = ReportedMeasureRecord(
        reported_measure_id=identifier,
        extractor_local_id=identifier,
        original_label=label,
        row_order=len(identifier),
        presentation=MeasurePresentation.PRIMARY_REPORTED,
        attribution=attribution,
        unit_kind=UnitKind.MONETARY,
        unit_label="EUR millions",
        currency="EUR",
        scale=FinancialScale.MILLION,
        validation_status=status,
        evidence_span_ids=(span_id,),
        values=values,
    )
    mapping = ConceptMappingRecord(
        mapping_id=f"mapping-{identifier}",
        reported_measure_id=identifier,
        original_label=label,
        decision=SemanticDecision.EQUIVALENT,
        concept_id=concept_id,
        confidence=MappingConfidence.HIGH,
        explanation="Accounting meaning matches the standardized concept.",
        evidence_span_ids=(span_id,),
        validation_status=ValidationStatus.VALIDATED,
    )
    return reported, span, mapping


def source_bundle(
    *,
    basis: ReportedAccountingBasis = ReportedAccountingBasis.IFRS,
    review_operating_profit: bool = False,
) -> tuple[StatementInventory, ConceptMappingRun]:
    revenue = measure(
        "revenue",
        "Issuer sales wording",
        "revenue",
        "120",
        "100",
        ReportedAttribution.TOTAL,
    )
    operating = measure(
        "operating",
        "Issuer activity result",
        "operating_profit",
        "24",
        "18",
        ReportedAttribution.TOTAL,
    )
    net_income = measure(
        "owners",
        "Allocated to parent holders",
        "net_income_attributable_owners",
        "12",
        "9",
        ReportedAttribution.OWNERS_OF_PARENT,
    )
    measures = (revenue[0], operating[0], net_income[0])
    spans = (revenue[1], operating[1], net_income[1])
    mappings = [revenue[2], operating[2], net_income[2]]
    if review_operating_profit:
        mappings[1] = mappings[1].model_copy(
            update={"validation_status": ValidationStatus.REVIEW_REQUIRED}
        )
    inventory = StatementInventory(
        run_id="extract-run",
        cache_key="a" * 64,
        logical_statement_id="logical",
        statement_id="statement-1",
        document_id="document-1",
        document_content_sha256="b" * 64,
        artifact_sha256="c" * 64,
        company="Example",
        reporting_year=2025,
        document_type="FY financial report",
        source_filename="example.pdf",
        statement_type=StatementType.CONSOLIDATED_INCOME_STATEMENT,
        statement_title="Consolidated income statement",
        reporting_entity="Example Group",
        accounting_basis=basis,
        consolidation_scope=ReportedConsolidationScope.CONSOLIDATED,
        default_currency="EUR",
        default_scale=FinancialScale.MILLION,
        page_start=4,
        page_end=4,
        source_sha256="d" * 64,
        extractor_provider="fake",
        extractor_model="fake",
        extraction_schema_version="v2",
        extraction_prompt_version="v1",
        validation_status=ValidationStatus.VALIDATED,
        evidence_spans=spans,
        measures=measures,
        coverage=ExtractionCoverage(
            candidate_numeric_rows=3,
            extracted_numeric_rows=3,
            coverage_ratio=1,
        ),
    )
    run = ConceptMappingRun(
        run_id="mapping-run",
        cache_key="e" * 64,
        statement_id=inventory.statement_id,
        statement_source_sha256=inventory.source_sha256,
        company=inventory.company,
        reporting_year=2025,
        catalog_version="concepts-v1",
        catalog_sha256="f" * 64,
        mapper_provider="fake",
        mapper_model="fake",
        mapping_schema_version="mapping-v1",
        mapping_prompt_version="prompt-v1",
        validation_status=ValidationStatus.VALIDATED,
        mappings=tuple(mappings),
    )
    return inventory, run


def test_verified_mappings_convert_to_financial_facts_with_full_context() -> None:
    inventory, run = source_bundle()
    result = convert_mapping_run_to_financial_facts(inventory, run)
    assert len(result.facts) == 6
    assert len(result.candidates) == 6
    assert all(candidate.eligible for candidate in result.candidates)
    assert result.issues == ()
    revenue = next(
        fact
        for fact in result.facts
        if fact.concept == FinancialConcept.REVENUE
        and fact.fiscal_period.fiscal_year == 2025
    )
    assert revenue.value == Decimal("120")
    assert revenue.normalized_value() == Decimal("120000000")
    assert revenue.accounting_basis == AccountingBasis.IFRS
    assert revenue.consolidation_scope == ConsolidationScope.CONSOLIDATED
    assert revenue.attribution_scope == AttributionScope.NOT_APPLICABLE
    assert revenue.fiscal_period.period_type == PeriodType.DURATION
    assert revenue.provenance[0].chunk_id == "chunk-1"
    assert revenue.provenance[0].page_numbers == (4,)
    owners = next(
        fact for fact in result.facts if fact.concept == FinancialConcept.NET_INCOME
    )
    assert owners.attribution_scope == AttributionScope.OWNERS_OF_PARENT


def test_unknown_basis_and_review_mapping_never_become_usable_facts() -> None:
    unknown_inventory, run = source_bundle(basis=ReportedAccountingBasis.UNKNOWN)
    unknown = convert_mapping_run_to_financial_facts(unknown_inventory, run)
    assert unknown.facts == ()
    assert len(unknown.candidates) == 6
    assert not any(candidate.eligible for candidate in unknown.candidates)
    assert all(candidate.normalized_value is not None for candidate in unknown.candidates)
    assert {issue.code for issue in unknown.issues} == {"accounting_basis_unverified"}

    inventory, review_run = source_bundle(review_operating_profit=True)
    review = convert_mapping_run_to_financial_facts(inventory, review_run)
    assert not any(
        fact.concept == FinancialConcept.OPERATING_PROFIT for fact in review.facts
    )
    assert "mapping_not_verified" in {issue.code for issue in review.issues}


def test_validated_basis_qualification_unlocks_unknown_inventory_with_provenance() -> None:
    inventory, run = source_bundle(basis=ReportedAccountingBasis.UNKNOWN)
    evidence_text = (
        "The consolidated financial statements for 2025 have been prepared in "
        "accordance with International Financial Reporting Standards (IFRS)."
    )
    qualification = AccountingBasisQualification(
        qualification_id="basis-qualification",
        cache_key="1" * 64,
        statement_id=inventory.statement_id,
        statement_source_sha256=inventory.source_sha256,
        company=inventory.company,
        reporting_year=inventory.reporting_year,
        accounting_basis=ReportedAccountingBasis.IFRS,
        validation_status=ValidationStatus.VALIDATED,
        qualifier_version="test-v1",
        evidence=(
            AccountingBasisEvidence(
                evidence_id="basis-evidence",
                document_id="policy-document",
                document_content_sha256="2" * 64,
                artifact_sha256="3" * 64,
                source_filename="policies.pdf",
                page_number=12,
                line_start=4,
                line_end=6,
                chunk_ids=("policy-chunk",),
                exact_text=evidence_text,
                exact_text_sha256=__import__("hashlib").sha256(
                    evidence_text.encode("utf-8")
                ).hexdigest(),
            ),
        ),
    )

    result = convert_mapping_run_to_financial_facts(
        inventory,
        run,
        accounting_basis_qualification=qualification,
    )

    assert len(result.facts) == 6
    assert result.accounting_basis_qualification_id == "basis-qualification"
    assert all(fact.accounting_basis == AccountingBasis.IFRS for fact in result.facts)
    assert all(
        any(source.chunk_id == "policy-chunk" for source in fact.provenance)
        for fact in result.facts
    )

    wrong_statement = qualification.model_copy(update={"statement_id": "other"})
    rejected = convert_mapping_run_to_financial_facts(
        inventory,
        run,
        accounting_basis_qualification=wrong_statement,
    )
    assert rejected.facts == ()
    assert "accounting_basis_qualification_incompatible" in {
        issue.code for issue in rejected.issues
    }


def test_ambiguous_mapping_is_audited_and_never_used() -> None:
    inventory, run = source_bundle()
    operating = run.mappings[1].model_copy(
        update={
            "decision": SemanticDecision.AMBIGUOUS,
            "concept_id": None,
            "alternative_concept_ids": (
                "operating_profit",
                "recurring_operating_profit",
            ),
            "validation_status": ValidationStatus.REVIEW_REQUIRED,
        }
    )
    ambiguous_run = run.model_copy(
        update={"mappings": (run.mappings[0], operating, run.mappings[2])}
    )

    result = convert_mapping_run_to_financial_facts(inventory, ambiguous_run)

    assert not any(
        fact.concept == FinancialConcept.OPERATING_PROFIT for fact in result.facts
    )
    assert "mapping_ambiguous" in {issue.code for issue in result.issues}


def test_statement_identity_and_source_hash_must_match() -> None:
    inventory, run = source_bundle()
    wrong_statement = run.model_copy(update={"statement_id": "other"})
    result = convert_mapping_run_to_financial_facts(inventory, wrong_statement)
    assert result.facts == ()
    assert result.issues[0].code == "statement_id_mismatch"
    wrong_hash = run.model_copy(update={"statement_source_sha256": "0" * 64})
    result = convert_mapping_run_to_financial_facts(inventory, wrong_hash)
    assert result.facts == ()
    assert result.issues[0].code == "statement_source_hash_mismatch"


class FakeKnowledgeStore:
    def __init__(self, inventory: StatementInventory, run: ConceptMappingRun) -> None:
        self.inventory = inventory
        self.run = run

    def list_concept_mappings(self) -> list[ConceptMappingRun]:
        return [self.run]

    def inventory_by_statement_id(self, statement_id: str) -> StatementInventory | None:
        return self.inventory if statement_id == self.inventory.statement_id else None


class FakeProductionRepository:
    def __init__(self, facts: tuple[object, ...]) -> None:
        self.facts = facts

    def resolve(
        self,
        company_id: str,
        year: int,
        concept: FinancialConcept,
        **_: object,
    ) -> FactResolution:
        matched = [
            fact
            for fact in self.facts
            if fact.fiscal_period.fiscal_year == year and fact.concept == concept
        ]
        if len(matched) == 1:
            return FactResolution(
                status=DataStatus.AVAILABLE,
                fact=matched[0],
                verification_status=FactVerificationStatus.VERIFIED,
            )
        return FactResolution(
            status=DataStatus.MISSING,
            fact=None,
            verification_status=None,
            issues=("missing",),
        )


def test_shadow_mode_reuses_formulas_and_reports_matching_results() -> None:
    inventory, run = source_bundle()
    converted = convert_mapping_run_to_financial_facts(inventory, run)
    report = run_shadow_comparison(
        FakeKnowledgeStore(inventory, run),  # type: ignore[arg-type]
        FakeProductionRepository(converted.facts),  # type: ignore[arg-type]
        companies=("Example",),
    )
    assert report.companies[0].converted_fact_count == 6
    assert all(row.outcome.value == "match" for row in report.facts)
    metrics = {row.metric: row for row in report.metrics}
    assert metrics[MetricName.REVENUE_GROWTH].shadow_value == Decimal("20.0")
    assert metrics[MetricName.OPERATING_MARGIN].shadow_value == Decimal("20.0")
    assert metrics[MetricName.NET_MARGIN].shadow_value == Decimal("10.0")
    assert all(row.outcome.value == "match" for row in report.metrics)


def test_shadow_mode_preserves_missing_data_behavior(tmp_path: Path) -> None:
    inventory, run = source_bundle(basis=ReportedAccountingBasis.UNKNOWN)
    empty_production = FakeProductionRepository(())
    report = run_shadow_comparison(
        FakeKnowledgeStore(inventory, run),  # type: ignore[arg-type]
        empty_production,  # type: ignore[arg-type]
        companies=("Example",),
    )
    assert report.companies[0].converted_fact_count == 0
    assert all(row.shadow_status == DataStatus.MISSING for row in report.facts)
    assert all(row.shadow_candidate_normalized_value is not None for row in report.facts)
    assert all(
        row.shadow_exclusion_issues == ("accounting_basis_unverified",)
        for row in report.facts
    )
    assert all(row.shadow_status == DataStatus.MISSING for row in report.metrics)
    assert all(row.outcome.value == "both_unavailable" for row in report.metrics)
    assert not list(tmp_path.iterdir())
