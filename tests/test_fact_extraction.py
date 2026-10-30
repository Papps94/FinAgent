"""Tests for source-grounded extraction without real external calls."""

from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from app.fact_extraction import (
    DEFAULT_EXTRACTION_TOP_K,
    EXTRACTION_RULES_VERSION,
    EXTRACTION_INSTRUCTIONS,
    ExtractedFactBatch,
    ExtractedFactCandidate,
    OpenAIFactExtractor,
    TARGET_CONCEPTS,
    extract_financial_facts,
    parse_financial_number,
    retrieve_fact_context,
    source_content_hash,
    validate_and_build_records,
)
from app.fact_store import FactVerificationStatus, load_fact_records
from app.financial_facts import (
    AccountingBasis,
    AttributionScope,
    ConsolidationScope,
    DataStatus,
    FinancialConcept,
    FinancialScale,
    PeriodType,
)
from app.indexing import load_chunks
from app.retrieval import RetrievalResult


class FakeExtractor:
    provider_name = "fake"
    model_name = "reviewed-fixture-v1"

    def __init__(self, batch: ExtractedFactBatch) -> None:
        self.batch = batch
        self.calls = 0

    def extract(self, chunks, *, company, reporting_year):
        self.calls += 1
        return self.batch


def retrieval_result(chunk: dict, score: float = 0.9) -> RetrievalResult:
    return RetrievalResult(
        score=score,
        chunk_id=str(chunk["chunk_id"]),
        company=str(chunk["company"]),
        reporting_year=int(chunk["reporting_year"]),
        document_type=str(chunk["document_type"]),
        page_start=int(chunk["page_start"]),
        page_end=int(chunk["page_end"]),
        page_numbers=list(chunk["page_numbers"]),
        section_path=list(chunk["section_path"]),
        content_type=str(chunk["content_type"]),
        source_filename=str(chunk["source_filename"]),
        source_spans=list(chunk["source_spans"]),
        text=str(chunk["text"]),
    )


def synthetic_chunk(
    chunk_id: str = "airbus-income",
    text: str = (
        "Airbus IFRS Consolidated Income Statement for year ended 31 December 2025\n"
        "(in € million) Note 2025 2024\nRevenue 12 73,420 69,230"
    ),
) -> RetrievalResult:
    return RetrievalResult(
        score=0.95,
        chunk_id=chunk_id,
        company="Airbus",
        reporting_year=2025,
        document_type="FY financial report",
        page_start=4,
        page_end=4,
        page_numbers=[4],
        section_path=["IFRS Consolidated Financial Statements"],
        content_type="table",
        source_filename="airbus-2025.pdf",
        source_spans=[{"page_number": 4, "line_start": 1, "line_end": 3}],
        text=text,
    )


def candidate(
    concept: FinancialConcept = FinancialConcept.REVENUE,
    value_text: str = "73,420",
    normalized_value: str = "73420",
    *,
    source_chunk_id: str = "airbus-income",
    evidence_quote: str = "Revenue 12 73,420 69,230",
    period_type: PeriodType = PeriodType.DURATION,
    attribution: AttributionScope = AttributionScope.NOT_APPLICABLE,
    basis: AccountingBasis = AccountingBasis.IFRS,
    scope: ConsolidationScope = ConsolidationScope.CONSOLIDATED,
    uncertainty_reason: str | None = None,
    fiscal_year: int = 2025,
) -> ExtractedFactCandidate:
    start = date(fiscal_year, 1, 1)
    end = date(fiscal_year, 12, 31)
    if period_type == PeriodType.INSTANT:
        start = end
    return ExtractedFactCandidate(
        source_chunk_id=source_chunk_id,
        concept=concept,
        value_text=value_text,
        normalized_value=normalized_value,
        currency="EUR",
        scale=FinancialScale.MILLION,
        fiscal_year=fiscal_year,
        period_start=start,
        period_end=end,
        period_type=period_type,
        accounting_basis=basis,
        consolidation_scope=scope,
        attribution_scope=attribution,
        row_label=concept.value,
        evidence_quote=evidence_quote,
        uncertainty_reason=uncertainty_reason,
    )


def build_records(
    chunks: list[RetrievalResult],
    candidates: list[ExtractedFactCandidate],
):
    extractor = FakeExtractor(ExtractedFactBatch(candidates=candidates))
    return validate_and_build_records(
        extractor.batch,
        chunks,
        company=chunks[0].company,
        reporting_year=chunks[0].reporting_year,
        rules_version="test-rules-v1",
        extractor=extractor,
        source_hash=source_content_hash(chunks),
    )


def records_for_concept(records, concept: FinancialConcept):
    return [record for record in records if record.fact.concept == concept]


def test_operating_profit_rejects_adjusted_and_recurring_measures() -> None:
    chunk = synthetic_chunk(
        text=(
            "Airbus IFRS Consolidated Income Statement 2025 (in € million)\n"
            "Adjusted profit from operations 4,125 4,718\n"
            "Recurring operating income 4,787 4,186"
        )
    )
    records = build_records(
        [chunk],
        [
            candidate(
                FinancialConcept.OPERATING_PROFIT,
                "4,125",
                "4125",
                evidence_quote="Adjusted profit from operations 4,125 4,718",
            ),
            candidate(
                FinancialConcept.OPERATING_PROFIT,
                "4,787",
                "4787",
                evidence_quote="Recurring operating income 4,787 4,186",
            ),
        ],
    )

    operating_records = records_for_concept(
        records, FinancialConcept.OPERATING_PROFIT
    )
    assert len(operating_records) == 2
    assert all(
        record.verification_status == FactVerificationStatus.REVIEW_REQUIRED
        for record in operating_records
    )
    issues = {issue for record in operating_records for issue in record.validation_issues}
    assert "operating_profit_is_not_primary_ifrs_measure" in issues
    assert "concept_label_not_supported_by_evidence" in issues


def test_unqualified_operating_income_is_verified_in_consolidated_ifrs_statement() -> None:
    chunk = synthetic_chunk(
        text=(
            "VINCI IFRS Consolidated Income Statement 2025 (in â‚¬ million)\n"
            "Operating income from ordinary activities 9,558 8,997\n"
            "Recurring operating income 9,401 8,850\n"
            "Operating income 9,364 8,783"
        )
    )
    records = build_records(
        [chunk],
        [candidate(
            FinancialConcept.OPERATING_PROFIT,
            "9,364",
            "9364",
            evidence_quote="Operating income 9,364 8,783",
        )],
    )

    record = records_for_concept(records, FinancialConcept.OPERATING_PROFIT)[0]
    assert record.verification_status == FactVerificationStatus.VERIFIED
    assert record.fact.status == DataStatus.AVAILABLE
    assert record.fact.value is not None
    assert not record.validation_issues


def test_qualified_operating_income_labels_are_not_operating_profit() -> None:
    chunk = synthetic_chunk(
        text=(
            "VINCI IFRS Consolidated Income Statement 2025 (in â‚¬ million)\n"
            "Operating income from ordinary activities 9,558 8,997\n"
            "Recurring operating income 9,401 8,850\n"
            "Adjusted operating income 9,700 9,100\n"
            "Segment operating income 2,100 1,900"
        )
    )
    candidates = [
        candidate(
            FinancialConcept.OPERATING_PROFIT,
            value,
            normalized,
            evidence_quote=quote,
        )
        for value, normalized, quote in (
            ("9,558", "9558", "Operating income from ordinary activities 9,558 8,997"),
            ("9,401", "9401", "Recurring operating income 9,401 8,850"),
            ("9,700", "9700", "Adjusted operating income 9,700 9,100"),
            ("2,100", "2100", "Segment operating income 2,100 1,900"),
        )
    ]

    records = records_for_concept(
        build_records([chunk], candidates), FinancialConcept.OPERATING_PROFIT
    )

    assert len(records) == 4
    assert all(
        record.verification_status == FactVerificationStatus.REVIEW_REQUIRED
        for record in records
    )
    assert all(record.fact.value is None for record in records)


def test_unqualified_operating_income_requires_consolidated_ifrs_context() -> None:
    chunk = replace(
        synthetic_chunk(
            text="Income statement 2025 (in â‚¬ million)\nOperating income 9,364 8,783"
        ),
        section_path=["Financial highlights"],
    )
    records = build_records(
        [chunk],
        [candidate(
            FinancialConcept.OPERATING_PROFIT,
            "9,364",
            "9364",
            evidence_quote="Operating income 9,364 8,783",
        )],
    )

    record = records_for_concept(records, FinancialConcept.OPERATING_PROFIT)[0]
    assert record.verification_status == FactVerificationStatus.REVIEW_REQUIRED
    assert "accounting_basis_not_supported_by_evidence" in record.validation_issues
    assert "consolidation_scope_not_supported_by_evidence" in record.validation_issues


def test_total_equity_cannot_use_owners_attributable_equity_line() -> None:
    chunk = synthetic_chunk(
        text=(
            "Airbus IFRS Consolidated Statement of Financial Position 2025 "
            "(in € million)\n"
            "Total equity attributable to owners of the parent 26,104 19,606"
        )
    )
    records = build_records(
        [chunk],
        [candidate(
            FinancialConcept.TOTAL_EQUITY,
            "26,104",
            "26104",
            evidence_quote=(
                "Total equity attributable to owners of the parent 26,104 19,606"
            ),
            period_type=PeriodType.INSTANT,
            attribution=AttributionScope.TOTAL,
        )],
    )

    record = records_for_concept(records, FinancialConcept.TOTAL_EQUITY)[0]
    assert record.verification_status == FactVerificationStatus.REVIEW_REQUIRED
    assert "total_equity_is_owners_attributable_equity" in record.validation_issues


def test_new_concepts_enforce_period_and_attribution_rules() -> None:
    chunk = synthetic_chunk(
        text=(
            "Airbus IFRS Consolidated Financial Statements 2025 (in € million)\n"
            "Profit from operations 6,082 5,304\n"
            "Equity attributable to owners of the parent 26,104 19,606"
        )
    )
    records = build_records(
        [chunk],
        [
            candidate(
                FinancialConcept.OPERATING_PROFIT,
                "6,082",
                "6082",
                evidence_quote="Profit from operations 6,082 5,304",
                period_type=PeriodType.INSTANT,
            ),
            candidate(
                FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS,
                "26,104",
                "26104",
                evidence_quote=(
                    "Equity attributable to owners of the parent 26,104 19,606"
                ),
                period_type=PeriodType.INSTANT,
                attribution=AttributionScope.TOTAL,
            ),
        ],
    )

    operating = records_for_concept(records, FinancialConcept.OPERATING_PROFIT)[0]
    owners_equity = records_for_concept(
        records, FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS
    )[0]
    assert "period_type_does_not_match_concept" in operating.validation_issues
    assert (
        "equity_attributable_to_owners_has_wrong_attribution"
        in owners_equity.validation_issues
    )


def test_missing_records_include_both_new_target_concepts() -> None:
    records = build_records([synthetic_chunk()], [candidate()])

    assert {record.fact.concept for record in records} == set(TARGET_CONCEPTS)
    for concept in (
        FinancialConcept.OPERATING_PROFIT,
        FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS,
    ):
        record = records_for_concept(records, concept)[0]
        assert record.verification_status == FactVerificationStatus.MISSING
        assert record.fact.status == DataStatus.MISSING


def test_openai_extractor_uses_responses_structured_output() -> None:
    batch = ExtractedFactBatch(candidates=[candidate()])
    client = Mock()
    client.responses.parse.return_value = SimpleNamespace(output_parsed=batch)
    extractor = OpenAIFactExtractor(client=client, model_name="test-model")

    result = extractor.extract([synthetic_chunk()], company="Airbus", reporting_year=2025)

    assert result == batch
    request = client.responses.parse.call_args.kwargs
    assert request["model"] == "test-model"
    assert request["text_format"] is ExtractedFactBatch
    assert request["store"] is False
    assert "airbus-income" in request["input"]


def test_extraction_instructions_protect_table_interpretation() -> None:
    instructions = " ".join(EXTRACTION_INSTRUCTIONS.casefold().split())

    assert "explicit year-header order" in instructions
    assert "newest year is not necessarily" in instructions
    assert "attribution_scope=not_applicable" in instructions
    assert "start_date and end_date" in instructions
    assert "never reinterpret equity attributable to owners as total equity" in instructions
    assert "one complete, contiguous source line" in instructions
    assert "never combine a table header with a distant row" in instructions
    assert "recurring operating income as operating profit" in instructions
    assert "total equity as owners' equity" in instructions
    assert EXTRACTION_RULES_VERSION == "financial-fact-extraction-v4"
    assert DEFAULT_EXTRACTION_TOP_K == 10


def test_targeted_retrieval_filters_and_deduplicates_chunks() -> None:
    calls = []
    best = synthetic_chunk()
    lower = RetrievalResult(**{**best.__dict__, "score": 0.4})

    def fake_retriever(question, provider, store, **kwargs):
        calls.append((question, kwargs))
        return [lower, best]

    results = retrieve_fact_context(
        "Airbus",
        2025,
        object(),
        object(),
        retriever=fake_retriever,
    )

    assert len(calls) == 7
    assert all(call[1]["company"] == "Airbus" for call in calls)
    assert all(call[1]["reporting_year"] == 2025 for call in calls)
    assert any("TOTAL ASSETS" in call[0] for call in calls)
    assert any("EQUITY AND LIABILITIES" in call[0] for call in calls)
    assert results == [best]


def test_exact_evidence_and_value_are_required_before_verification() -> None:
    chunks = [synthetic_chunk()]
    valid = build_records(chunks, [candidate()])
    revenue = records_for_concept(valid, FinancialConcept.REVENUE)[0]
    assert revenue.verification_status == FactVerificationStatus.VERIFIED
    assert revenue.fact.status == DataStatus.AVAILABLE
    assert str(revenue.fact.value) == "73420"
    assert revenue.fact.provenance[0].evidence_text == "Revenue 12 73,420 69,230"

    invented = build_records(
        chunks,
        [candidate(evidence_quote="Revenue was definitely 73,420")],
    )
    revenue = records_for_concept(invented, FinancialConcept.REVENUE)[0]
    assert revenue.verification_status == FactVerificationStatus.REVIEW_REQUIRED
    assert revenue.fact.status == DataStatus.AMBIGUOUS
    assert revenue.fact.value is None
    assert "evidence_quote_not_found_in_source_chunk" in revenue.validation_issues


def test_vinci_non_contiguous_quote_uses_unique_exact_source_line() -> None:
    chunk_id = (
        "vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0002"
    )
    chunks = _actual_chunks(
        Path(
            "data/processed/vinci/2025/documents/"
            "cce31944-6341-5555-a33f-79a64b1b0e28/chunks.jsonl"
        ),
        {chunk_id},
    )
    original_quote = (
        "(in € millions) 31/12/2025 31/12/2024\n"
        "Total assets 133,065 129,491"
    )
    records = build_records(
        chunks,
        [
            candidate(
                FinancialConcept.TOTAL_ASSETS,
                "133,065",
                "133065",
                source_chunk_id=chunk_id,
                evidence_quote=original_quote,
                period_type=PeriodType.INSTANT,
                attribution=AttributionScope.TOTAL,
            )
        ],
    )

    total_assets = records_for_concept(records, FinancialConcept.TOTAL_ASSETS)[0]
    assert total_assets.verification_status == FactVerificationStatus.VERIFIED
    assert total_assets.fact.value == 133065
    assert (
        total_assets.fact.provenance[0].evidence_text
        == "Total assets 133,065 129,491"
    )
    assert total_assets.candidate_audit[0].evidence_quote == original_quote


def test_evidence_fallback_rejects_incorrect_number() -> None:
    chunk = synthetic_chunk(
        text=(
            "Airbus IFRS Consolidated Balance Sheet for 2025 (in € million)\n"
            "(in € million) 2025 2024\n"
            "Total assets 133,065 129,491"
        )
    )
    records = build_records(
        [chunk],
        [
            candidate(
                FinancialConcept.TOTAL_ASSETS,
                "133,999",
                "133999",
                evidence_quote=(
                    "(in € million) 2025 2024\nTotal assets 133,999 129,491"
                ),
                period_type=PeriodType.INSTANT,
                attribution=AttributionScope.TOTAL,
            )
        ],
    )

    total_assets = records_for_concept(records, FinancialConcept.TOTAL_ASSETS)[0]
    assert total_assets.verification_status == FactVerificationStatus.REVIEW_REQUIRED
    assert "evidence_quote_not_found_in_source_chunk" in total_assets.validation_issues


def test_evidence_fallback_rejects_incorrect_concept_label() -> None:
    chunk = synthetic_chunk(
        text=(
            "Airbus IFRS Consolidated Balance Sheet for 2025 (in € million)\n"
            "(in € million) 2025 2024\n"
            "Total assets 133,065 129,491"
        )
    )
    records = build_records(
        [chunk],
        [
            candidate(
                FinancialConcept.TOTAL_ASSETS,
                "133,065",
                "133065",
                evidence_quote=(
                    "(in € million) 2025 2024\nTotal liabilities 133,065 129,491"
                ),
                period_type=PeriodType.INSTANT,
                attribution=AttributionScope.TOTAL,
            )
        ],
    )

    total_assets = records_for_concept(records, FinancialConcept.TOTAL_ASSETS)[0]
    assert total_assets.verification_status == FactVerificationStatus.REVIEW_REQUIRED
    assert "evidence_quote_not_found_in_source_chunk" in total_assets.validation_issues
    assert "concept_label_not_supported_by_evidence" in total_assets.validation_issues


def test_evidence_fallback_rejects_missing_source_line() -> None:
    chunk = synthetic_chunk(
        text=(
            "Airbus IFRS Consolidated Balance Sheet for 2025 (in € million)\n"
            "(in € million) 2025 2024\n"
            "Total liabilities 133,065 129,491"
        )
    )
    records = build_records(
        [chunk],
        [
            candidate(
                FinancialConcept.TOTAL_ASSETS,
                "133,065",
                "133065",
                evidence_quote=(
                    "(in € million) 2025 2024\nTotal assets 133,065 129,491"
                ),
                period_type=PeriodType.INSTANT,
                attribution=AttributionScope.TOTAL,
            )
        ],
    )

    total_assets = records_for_concept(records, FinancialConcept.TOTAL_ASSETS)[0]
    assert total_assets.verification_status == FactVerificationStatus.REVIEW_REQUIRED
    assert "evidence_quote_not_found_in_source_chunk" in total_assets.validation_issues


def test_evidence_fallback_rejects_ambiguous_source_lines() -> None:
    chunk = synthetic_chunk(
        text=(
            "Airbus IFRS Consolidated Balance Sheet for 2025 (in € million)\n"
            "(in € million) 2025 2024\n"
            "Non-current assets\n"
            "Total assets 133,065 129,491\n"
            "Other table\n"
            "Total assets 133,065 129,491"
        )
    )
    records = build_records(
        [chunk],
        [
            candidate(
                FinancialConcept.TOTAL_ASSETS,
                "133,065",
                "133065",
                evidence_quote=(
                    "(in € million) 2025 2024\nTotal assets 133,065 129,491"
                ),
                period_type=PeriodType.INSTANT,
                attribution=AttributionScope.TOTAL,
            )
        ],
    )

    total_assets = records_for_concept(records, FinancialConcept.TOTAL_ASSETS)[0]
    assert total_assets.verification_status == FactVerificationStatus.REVIEW_REQUIRED
    assert "evidence_quote_not_found_in_source_chunk" in total_assets.validation_issues


def test_scope_and_basis_claims_need_source_support() -> None:
    parent_chunk = synthetic_chunk(
        text=(
            "Airbus Parent Company Financial Statements for 2025\n"
            "(in € million) Revenue 73,420"
        )
    )
    parent_chunk = RetrievalResult(
        **{
            **parent_chunk.__dict__,
            "section_path": ["Parent Company Financial Statements"],
        }
    )

    records = build_records(
        [parent_chunk],
        [candidate(evidence_quote="Revenue 73,420")],
    )
    revenue = records_for_concept(records, FinancialConcept.REVENUE)[0]

    assert revenue.verification_status == FactVerificationStatus.REVIEW_REQUIRED
    assert "accounting_basis_not_supported_by_evidence" in revenue.validation_issues
    assert "consolidation_scope_not_supported_by_evidence" in revenue.validation_issues


def test_uncertain_and_conflicting_candidates_require_review() -> None:
    chunk = synthetic_chunk(
        text=(
            "Airbus IFRS Consolidated Income Statement for 2025 (in € million)\n"
            "Revenue 73,420\nRevenue 74,000"
        )
    )
    conflicting = [
        candidate(evidence_quote="Revenue 73,420"),
        candidate(
            value_text="74,000",
            normalized_value="74000",
            evidence_quote="Revenue 74,000",
        ),
    ]

    records = build_records([chunk], conflicting)
    revenue = records_for_concept(records, FinancialConcept.REVENUE)[0]

    assert revenue.verification_status == FactVerificationStatus.REVIEW_REQUIRED
    assert revenue.fact.value is None
    assert revenue.validation_issues == ("conflicting_values_in_source_evidence",)
    assert len(revenue.candidate_audit) == 2


def test_number_parser_handles_report_format_and_rejects_non_numbers() -> None:
    assert parse_financial_number("73,420") == 73420
    assert parse_financial_number("(667)") == -667
    assert parse_financial_number("31 189") == 31189
    try:
        parse_financial_number("about 100")
    except ValueError:
        pass
    else:
        raise AssertionError("approximate prose must not be parsed as a fact")


def test_cache_reuses_unchanged_facts_and_invalidates_source_or_rules(tmp_path) -> None:
    current_chunk = synthetic_chunk()
    state = {"chunk": current_chunk}

    def fake_retriever(question, provider, store, **kwargs):
        return [state["chunk"]]

    extractor = FakeExtractor(ExtractedFactBatch(candidates=[candidate()]))
    path = tmp_path / "facts.jsonl"
    first = extract_financial_facts(
        "Airbus",
        2025,
        object(),
        object(),
        extractor,
        output_path=path,
        retriever=fake_retriever,
        rules_version="rules-v1",
    )
    second = extract_financial_facts(
        "Airbus",
        2025,
        object(),
        object(),
        extractor,
        output_path=path,
        retriever=fake_retriever,
        rules_version="rules-v1",
    )
    assert not first.cache_hit
    assert second.cache_hit
    assert extractor.calls == 1

    state["chunk"] = synthetic_chunk(text=current_chunk.text + "\nSource changed.")
    changed_source = extract_financial_facts(
        "Airbus",
        2025,
        object(),
        object(),
        extractor,
        output_path=path,
        retriever=fake_retriever,
        rules_version="rules-v1",
    )
    assert not changed_source.cache_hit
    assert extractor.calls == 2

    changed_rules = extract_financial_facts(
        "Airbus",
        2025,
        object(),
        object(),
        extractor,
        output_path=path,
        retriever=fake_retriever,
        rules_version="rules-v2",
    )
    assert not changed_rules.cache_hit
    assert extractor.calls == 3
    assert load_fact_records(path)[0].extraction_rules_version == "rules-v2"


def _actual_chunks(path: Path, chunk_ids: set[str]) -> list[RetrievalResult]:
    chunks = load_chunks(path)
    selected = [retrieval_result(chunk) for chunk in chunks if chunk["chunk_id"] in chunk_ids]
    assert {chunk.chunk_id for chunk in selected} == chunk_ids
    return selected


def test_reviewed_airbus_2025_statement_examples_validate() -> None:
    chunks = _actual_chunks(
        Path("data/processed/airbus/2025/chunks.jsonl"),
        {
            "airbus-2025-airbus-fy-2025-financial-statements-0004",
            "airbus-2025-airbus-fy-2025-financial-statements-0005",
        },
    )
    candidates = [
        candidate(
            source_chunk_id="airbus-2025-airbus-fy-2025-financial-statements-0004",
            evidence_quote="Revenue 12 73,420 69,230",
        ),
        candidate(
            FinancialConcept.OPERATING_PROFIT,
            "6,082",
            "6082",
            source_chunk_id="airbus-2025-airbus-fy-2025-financial-statements-0004",
            evidence_quote="Profit before financial result and income taxes 6,082 5,304",
        ),
        candidate(
            FinancialConcept.NET_INCOME,
            "5,221",
            "5221",
            source_chunk_id="airbus-2025-airbus-fy-2025-financial-statements-0004",
            evidence_quote="Equity owners of the parent (Net Income) 5,221 4,232",
            attribution=AttributionScope.OWNERS_OF_PARENT,
        ),
        candidate(
            FinancialConcept.TOTAL_ASSETS,
            "134,939",
            "134939",
            source_chunk_id="airbus-2025-airbus-fy-2025-financial-statements-0005",
            evidence_quote="Total assets 134,939 129,213",
            period_type=PeriodType.INSTANT,
            attribution=AttributionScope.TOTAL,
        ),
        candidate(
            FinancialConcept.TOTAL_EQUITY,
            "26,184",
            "26184",
            source_chunk_id="airbus-2025-airbus-fy-2025-financial-statements-0005",
            evidence_quote="Total equity 34 26,184 19,696",
            period_type=PeriodType.INSTANT,
            attribution=AttributionScope.TOTAL,
        ),
        candidate(
            FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS,
            "26,104",
            "26104",
            source_chunk_id="airbus-2025-airbus-fy-2025-financial-statements-0005",
            evidence_quote="Total equity attributable to owners of the parent 26,104 19,606",
            period_type=PeriodType.INSTANT,
            attribution=AttributionScope.OWNERS_OF_PARENT,
        ),
    ]

    records = build_records(chunks, candidates)

    assert len(records) == 6
    assert all(
        record.verification_status == FactVerificationStatus.VERIFIED
        for record in records
    )


def test_reviewed_airbus_2024_statement_examples_validate() -> None:
    chunks = _actual_chunks(
        Path("data/processed/airbus/2024/chunks.jsonl"),
        {
            "airbus-2024-airbus-fy-2024-financial-statements-0007",
            "airbus-2024-airbus-fy-2024-financial-statements-0009",
            "airbus-2024-airbus-fy-2024-financial-statements-0010",
        },
    )
    prefix = "airbus-2024-airbus-fy-2024-financial-statements-"
    candidates = [
        candidate(
            value_text="69,230",
            normalized_value="69230",
            source_chunk_id=prefix + "0007",
            evidence_quote="Revenue 12 69,230 65,446",
            fiscal_year=2024,
        ),
        candidate(
            FinancialConcept.OPERATING_PROFIT,
            "5,304",
            "5304",
            source_chunk_id=prefix + "0007",
            evidence_quote="Profit before financial result and income taxes 5,304 4,603",
            fiscal_year=2024,
        ),
        candidate(
            FinancialConcept.NET_INCOME,
            "4,232",
            "4232",
            source_chunk_id=prefix + "0007",
            evidence_quote="Equity owners of the parent (Net income) 4,232 3,789",
            attribution=AttributionScope.OWNERS_OF_PARENT,
            fiscal_year=2024,
        ),
        candidate(
            FinancialConcept.TOTAL_ASSETS,
            "129,213",
            "129213",
            source_chunk_id=prefix + "0009",
            evidence_quote="Total assets 129,213 118,871",
            period_type=PeriodType.INSTANT,
            attribution=AttributionScope.TOTAL,
            fiscal_year=2024,
        ),
        candidate(
            FinancialConcept.TOTAL_EQUITY,
            "19,696",
            "19696",
            source_chunk_id=prefix + "0010",
            evidence_quote="Total equity 34 19,696 17,730",
            period_type=PeriodType.INSTANT,
            attribution=AttributionScope.TOTAL,
            fiscal_year=2024,
        ),
        candidate(
            FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS,
            "19,606",
            "19606",
            source_chunk_id=prefix + "0010",
            evidence_quote="Total equity attributable to owners of the parent 19,606 17,695",
            period_type=PeriodType.INSTANT,
            attribution=AttributionScope.OWNERS_OF_PARENT,
            fiscal_year=2024,
        ),
    ]

    records = build_records(chunks, candidates)

    assert len(records) == 6
    assert all(
        record.verification_status == FactVerificationStatus.VERIFIED
        for record in records
    )


def test_reviewed_safran_2025_statement_examples_validate() -> None:
    chunks = _actual_chunks(
        Path("data/processed/safran/2025/chunks.jsonl"),
        {
            "safran-2025-safran-2025-universal-registration-document-0327",
            "safran-2025-safran-2025-universal-registration-document-0328",
            "safran-2025-safran-2025-universal-registration-document-0330",
            "safran-2025-safran-2025-universal-registration-document-0335",
        },
    )
    prefix = "safran-2025-safran-2025-universal-registration-document-"
    candidates = [
        candidate(
            value_text="31,189",
            normalized_value="31189",
            source_chunk_id=prefix + "0328",
            evidence_quote="Revenue 5.1 27,716 31,189",
        ),
        candidate(
            FinancialConcept.OPERATING_PROFIT,
            "4,308",
            "4308",
            source_chunk_id=prefix + "0328",
            evidence_quote="Profit from operations 4,192 4,308",
        ),
        candidate(
            FinancialConcept.NET_INCOME,
            "7,177",
            "7177",
            source_chunk_id=prefix + "0328",
            evidence_quote="owners of the parent (667) 7,177",
            attribution=AttributionScope.OWNERS_OF_PARENT,
        ),
        candidate(
            FinancialConcept.TOTAL_ASSETS,
            "61,814",
            "61814",
            source_chunk_id=prefix + "0330",
            evidence_quote="TOTAL ASSETS 55,012 61,814",
            period_type=PeriodType.INSTANT,
            attribution=AttributionScope.TOTAL,
        ),
        candidate(
            FinancialConcept.TOTAL_EQUITY,
            "15,461",
            "15461",
            source_chunk_id=prefix + "0330",
            evidence_quote="Total equity 10,725 15,461",
            period_type=PeriodType.INSTANT,
            attribution=AttributionScope.TOTAL,
        ),
        candidate(
            FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS,
            "14,839",
            "14839",
            source_chunk_id=prefix + "0330",
            evidence_quote="Equity attributable to owners of the parent 10,176 14,839",
            period_type=PeriodType.INSTANT,
            attribution=AttributionScope.OWNERS_OF_PARENT,
        ),
    ]

    records = build_records(chunks, candidates)

    assert len(records) == 6
    assert all(
        record.verification_status == FactVerificationStatus.VERIFIED
        for record in records
    )
