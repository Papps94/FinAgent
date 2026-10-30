"""Shadow-validator tests; no external services or persisted facts are changed."""

from __future__ import annotations

from datetime import date
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.fact_extraction import source_content_hash
from app.fact_store import FactVerificationStatus, PersistedFactRecord
from app.fact_validation_v5 import (
    AccountingCharacteristics,
    ColumnMapping,
    CompetingMeasure,
    EvidenceRole,
    MeasurePresentation,
    OpenAISemanticFactExtractor,
    SEMANTIC_EXTRACTION_INSTRUCTIONS,
    SEMANTIC_EXTRACTION_RULES_VERSION,
    SemanticDecision,
    SemanticFactBatch,
    SemanticFactCandidate,
    SourceEvidenceSpan,
    StatementType,
    compare_validation_paths,
    validate_and_build_records_v5,
)
from app.financial_facts import (
    AccountingBasis,
    AttributionScope,
    ConsolidationScope,
    DataStatus,
    FinancialConcept,
    FinancialScale,
    PeriodType,
)
from app.retrieval import RetrievalResult


FIXTURE_PATH = Path("tests/fixtures/financial_fact_validation_v5.json")


class FakeSemanticExtractor:
    provider_name = "fake"
    model_name = "reviewed-semantic-fixture-v1"

    def extract(self, chunks, *, company, reporting_year):
        raise AssertionError("tests pass reviewed batches directly")


def fixture_cases() -> list[dict[str, object]]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))["cases"]


def chunk_for(case: dict[str, object]) -> RetrievalResult:
    case_id = str(case["case_id"])
    return RetrievalResult(
        score=1.0,
        chunk_id=case_id,
        company=str(case["company"]),
        reporting_year=int(case["year"]),
        document_type="reviewed fixture",
        page_start=1,
        page_end=1,
        page_numbers=[1],
        section_path=["Consolidated financial statements"],
        content_type="table",
        source_filename=f"{case_id}.pdf",
        source_spans=[{"page_number": 1, "line_start": 1, "line_end": 20}],
        text=str(case["text"]),
    )


def semantic_candidate(case: dict[str, object]) -> SemanticFactCandidate:
    lines = str(case["text"]).splitlines()
    value_row = str(case.get("value_row_override") or lines[-1])
    competitors = tuple(
        CompetingMeasure(**item) for item in case.get("competing_measures", [])
    )
    chunk_id = str(case["case_id"])
    return SemanticFactCandidate(
        source_chunk_id=chunk_id,
        concept=FinancialConcept(str(case["concept"])),
        reported_label=str(case["reported_label"]),
        semantic_decision=SemanticDecision(str(case["semantic_decision"])),
        semantic_explanation=str(case["semantic_explanation"]),
        characteristics=AccountingCharacteristics(
            accounting_basis=AccountingBasis.IFRS,
            consolidation_scope=ConsolidationScope.CONSOLIDATED,
            attribution_scope=AttributionScope.NOT_APPLICABLE,
            presentation=MeasurePresentation.PRIMARY_REPORTED,
            statement_type=StatementType.INCOME_STATEMENT,
        ),
        competing_measures=competitors,
        evidence_spans=(
            SourceEvidenceSpan(role=EvidenceRole.STATEMENT_HEADING, source_chunk_id=chunk_id, exact_text=lines[0]),
            SourceEvidenceSpan(role=EvidenceRole.ACCOUNTING_BASIS, source_chunk_id=chunk_id, exact_text=lines[1]),
            SourceEvidenceSpan(role=EvidenceRole.CONSOLIDATION_SCOPE, source_chunk_id=chunk_id, exact_text=lines[1]),
            SourceEvidenceSpan(role=EvidenceRole.UNIT_HEADER, source_chunk_id=chunk_id, exact_text=lines[2]),
            SourceEvidenceSpan(role=EvidenceRole.YEAR_HEADER, source_chunk_id=chunk_id, exact_text=lines[3]),
            SourceEvidenceSpan(role=EvidenceRole.VALUE_ROW, source_chunk_id=chunk_id, exact_text=value_row),
        ),
        column_mapping=ColumnMapping(
            fiscal_years=tuple(case["years"]),
            values=tuple(case["values"]),
            selected_index=int(case["selected_index"]),
        ),
        value_text=str(case["value_text"]),
        normalized_value=str(case["normalized_value"]),
        currency="EUR",
        scale=FinancialScale.MILLION,
        fiscal_year=int(case["year"]),
        period_start=date(int(case["year"]), 1, 1),
        period_end=date(int(case["year"]), 12, 31),
        period_type=PeriodType.DURATION,
        accounting_basis=AccountingBasis.IFRS,
        consolidation_scope=ConsolidationScope.CONSOLIDATED,
        attribution_scope=AttributionScope.NOT_APPLICABLE,
    )


def primary_status(records, concept: FinancialConcept) -> FactVerificationStatus:
    matches = [
        record for record in records
        if record.fact.concept == concept
        and record.fact.accounting_basis == AccountingBasis.IFRS
        and record.fact.consolidation_scope == ConsolidationScope.CONSOLIDATED
    ]
    assert len(matches) == 1
    return matches[0].verification_status


@pytest.mark.parametrize("case", fixture_cases(), ids=lambda case: str(case["case_id"]))
def test_reviewed_fixture_shadow_decisions(case: dict[str, object]) -> None:
    chunk = chunk_for(case)
    result = compare_validation_paths(
        SemanticFactBatch(candidates=(semantic_candidate(case),)),
        [chunk],
        company=chunk.company,
        reporting_year=chunk.reporting_year,
        extractor=FakeSemanticExtractor(),
        source_hash=source_content_hash([chunk]),
    )
    concept = FinancialConcept(str(case["concept"]))
    assert primary_status(result.old_records, concept).value == case["expected_v4"]
    assert primary_status(result.new_records, concept).value == case["expected_v5"]


def test_unfamiliar_valid_label_needs_no_python_alias() -> None:
    case = next(item for item in fixture_cases() if item["case_id"] == "unfamiliar_valid_label")
    chunk = chunk_for(case)
    candidate = semantic_candidate(case)
    records = validate_and_build_records_v5(
        SemanticFactBatch(candidates=(candidate,)), [chunk],
        company=chunk.company, reporting_year=chunk.reporting_year,
        extractor=FakeSemanticExtractor(), source_hash=source_content_hash([chunk]),
    )
    record = next(record for record in records if record.fact.concept == candidate.concept)
    assert record.verification_status == FactVerificationStatus.VERIFIED
    assert record.fact.status == DataStatus.AVAILABLE
    assert record.candidate_audit[0].semantic_decision == "equivalent"
    assert record.candidate_audit[0].reported_label == candidate.reported_label


def test_reversed_column_mapping_is_checked_objectively() -> None:
    case = next(item for item in fixture_cases() if item["case_id"] == "safran_reversed_year_columns")
    chunk = chunk_for(case)
    valid = semantic_candidate(case)
    invalid = valid.model_copy(update={
        "column_mapping": ColumnMapping(
            fiscal_years=(2025, 2024), values=("4,308", "4,192"), selected_index=0
        )
    })
    records = validate_and_build_records_v5(
        SemanticFactBatch(candidates=(invalid,)), [chunk],
        company=chunk.company, reporting_year=chunk.reporting_year,
        extractor=FakeSemanticExtractor(), source_hash=source_content_hash([chunk]),
    )
    record = next(record for record in records if record.fact.concept == invalid.concept)
    assert record.verification_status == FactVerificationStatus.REVIEW_REQUIRED
    assert "mapped_years_do_not_match_header_order" in record.validation_issues
    assert "mapped_values_do_not_match_value_row_order" in record.validation_issues


def test_unresolved_competing_measure_requires_review() -> None:
    case = next(item for item in fixture_cases() if item["case_id"] == "vinci_competing_operating_measures")
    chunk = chunk_for(case)
    candidate = semantic_candidate(case)
    unresolved = candidate.model_copy(update={
        "competing_measures": (
            CompetingMeasure(
                reported_label="Recurring operating income",
                relationship=SemanticDecision.AMBIGUOUS,
                explanation="The supplied context does not resolve the distinction.",
            ),
        )
    })
    records = validate_and_build_records_v5(
        SemanticFactBatch(candidates=(unresolved,)), [chunk],
        company=chunk.company, reporting_year=chunk.reporting_year,
        extractor=FakeSemanticExtractor(), source_hash=source_content_hash([chunk]),
    )
    record = next(record for record in records if record.fact.concept == unresolved.concept)
    assert record.verification_status == FactVerificationStatus.REVIEW_REQUIRED
    assert "competing_measure_is_unresolved" in record.validation_issues


def test_semantic_explanation_cannot_override_fabricated_evidence_or_wrong_units() -> None:
    for case_id, expected_issue in (
        ("fabricated_evidence", "value_row_not_found_in_source_chunk"),
        ("wrong_unit", "currency_or_scale_not_supported_by_unit_evidence"),
    ):
        case = next(item for item in fixture_cases() if item["case_id"] == case_id)
        chunk = chunk_for(case)
        candidate = semantic_candidate(case)
        records = validate_and_build_records_v5(
            SemanticFactBatch(candidates=(candidate,)), [chunk],
            company=chunk.company, reporting_year=chunk.reporting_year,
            extractor=FakeSemanticExtractor(), source_hash=source_content_hash([chunk]),
        )
        record = next(record for record in records if record.fact.concept == candidate.concept)
        assert record.verification_status == FactVerificationStatus.REVIEW_REQUIRED
        assert expected_issue in record.validation_issues


def test_shadow_comparison_does_not_change_persisted_facts() -> None:
    facts_path = Path("data/processed/vinci/2025/facts.jsonl")
    before = hashlib.sha256(facts_path.read_bytes()).hexdigest()
    case = next(item for item in fixture_cases() if item["case_id"] == "vinci_competing_operating_measures")
    chunk = chunk_for(case)
    compare_validation_paths(
        SemanticFactBatch(candidates=(semantic_candidate(case),)), [chunk],
        company=chunk.company, reporting_year=chunk.reporting_year,
        extractor=FakeSemanticExtractor(), source_hash=source_content_hash([chunk]),
    )
    assert hashlib.sha256(facts_path.read_bytes()).hexdigest() == before


def test_existing_fact_records_remain_schema_compatible() -> None:
    line = Path("data/processed/airbus/2025/facts.jsonl").read_text(encoding="utf-8").splitlines()[0]
    record = PersistedFactRecord.model_validate_json(line)
    assert record.candidate_audit
    assert record.candidate_audit[0].semantic_decision is None
    assert record.candidate_audit[0].evidence_spans == ()


def test_semantic_extractor_uses_structured_responses_without_provider_call() -> None:
    case = fixture_cases()[0]
    batch = SemanticFactBatch(candidates=(semantic_candidate(case),))
    client = Mock()
    client.responses.parse.return_value = SimpleNamespace(output_parsed=batch)
    extractor = OpenAISemanticFactExtractor(client=client, model_name="test-model")
    result = extractor.extract([chunk_for(case)], company="Airbus", reporting_year=2025)
    assert result == batch
    request = client.responses.parse.call_args.kwargs
    assert request["text_format"] is SemanticFactBatch
    assert request["store"] is False
    assert request["model"] == "test-model"
    instructions = " ".join(SEMANTIC_EXTRACTION_INSTRUCTIONS.split())
    assert "fixed label vocabulary" in instructions
    assert SEMANTIC_EXTRACTION_RULES_VERSION == "financial-fact-extraction-v5-shadow"
