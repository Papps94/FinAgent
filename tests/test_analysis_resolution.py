"""Chat-only missing-fact resolution without external service calls."""

from pathlib import Path
from types import SimpleNamespace
from decimal import Decimal

from app.analysis_models import AnalysisMeasure, AnalysisRequest
from app.analysis_resolution import resolve_and_analyze_financials
from app.document_models import DocumentStatus
from app.document_store import DocumentJobStore
from app.fact_repository import FactRepository
from app.fact_store import (
    FactVerificationStatus,
    load_fact_records,
    write_fact_records,
)
from app.financial_facts import DataStatus, FinancialConcept


def _source_records():
    return load_fact_records(Path("data/processed/airbus/2025/facts.jsonl"))


def _record(concept: FinancialConcept):
    return next(record for record in _source_records() if record.fact.concept == concept)


def _operating_profit_record():
    revenue = _record(FinancialConcept.REVENUE)
    return revenue.model_copy(
        update={
            "fact": revenue.fact.model_copy(
                update={
                    "fact_id": "airbus-2025-operating-profit",
                    "concept": FinancialConcept.OPERATING_PROFIT,
                    "value": Decimal("6082"),
                }
            )
        }
    )


def _setup_job(tmp_path: Path, facts_path: Path) -> DocumentJobStore:
    store = DocumentJobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    store.create(
        document_id="airbus-2025",
        content_sha256="a" * 64,
        original_filename="airbus-2025.pdf",
        stored_filename="airbus-2025.pdf",
        company="Airbus",
        company_key="airbus",
        reporting_year=2025,
        document_type="FY financial report",
        raw_path=tmp_path / "airbus-2025.pdf",
        pages_path=tmp_path / "pages.jsonl",
        chunks_path=tmp_path / "chunks.jsonl",
        facts_path=facts_path,
        status=DocumentStatus.COMPLETED,
    )
    return store


def _request(*metrics: AnalysisMeasure) -> AnalysisRequest:
    return AnalysisRequest(
        company_ids=["airbus"],
        fiscal_years=[2025],
        metrics=list(metrics),
    )


def _run(
    tmp_path: Path,
    initial_records,
    extraction_runner,
    request: AnalysisRequest,
):
    root = tmp_path / "processed"
    path = root / "airbus" / "2025" / "facts.jsonl"
    write_fact_records(path, list(initial_records))
    store = _setup_job(tmp_path, path)
    return resolve_and_analyze_financials(
        request,
        embedding_provider=object(),
        vector_store=object(),
        repository_factory=lambda: FactRepository(root),
        job_store=store,
        extractor=object(),
        extraction_runner=extraction_runner,
    ), path


def test_existing_verified_facts_do_not_trigger_extraction(tmp_path: Path) -> None:
    calls = 0

    def extraction_runner(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise AssertionError("extraction must not run")

    result, _ = _run(
        tmp_path,
        [_record(FinancialConcept.REVENUE), _record(FinancialConcept.NET_INCOME)],
        extraction_runner,
        _request(AnalysisMeasure.NET_MARGIN),
    )

    assert calls == 0
    assert result.attempts == ()
    assert result.extraction_triggered is False
    assert result.response.calculated_metrics[0].status == DataStatus.AVAILABLE


def test_missing_fact_is_extracted_persisted_and_used_with_provenance(
    tmp_path: Path,
) -> None:
    revenue = _record(FinancialConcept.REVENUE)
    income = _record(FinancialConcept.NET_INCOME)
    calls = 0

    def extraction_runner(*args, output_path, **kwargs):
        nonlocal calls
        calls += 1
        return SimpleNamespace(records=[revenue, income], output_path=output_path)

    result, path = _run(
        tmp_path,
        [revenue],
        extraction_runner,
        _request(AnalysisMeasure.NET_MARGIN),
    )

    assert calls == 1
    assert result.attempts[0].outcome == "verified"
    assert result.extraction_triggered is True
    metric = result.response.calculated_metrics[0]
    assert metric.status == DataStatus.AVAILABLE
    assert metric.value is not None
    assert len(metric.source_ids) == 2
    persisted = load_fact_records(path)
    assert {record.fact.concept for record in persisted} == {
        FinancialConcept.REVENUE,
        FinancialConcept.NET_INCOME,
    }
    assert next(record for record in persisted if record.fact.concept == FinancialConcept.REVENUE).fact.fact_id == revenue.fact.fact_id


def test_ambiguous_extraction_is_persisted_for_review_but_not_calculated(
    tmp_path: Path,
) -> None:
    revenue = _record(FinancialConcept.REVENUE)
    income = _record(FinancialConcept.NET_INCOME)
    ambiguous = income.model_copy(
        update={
            "verification_status": FactVerificationStatus.REVIEW_REQUIRED,
            "validation_issues": ("conflicting evidence",),
            "fact": income.fact.model_copy(
                update={
                    "value": None,
                    "currency": None,
                    "scale": None,
                    "status": DataStatus.AMBIGUOUS,
                    "issues": ("conflicting evidence",),
                }
            ),
        }
    )

    def extraction_runner(*args, output_path, **kwargs):
        return SimpleNamespace(records=[ambiguous], output_path=output_path)

    result, path = _run(
        tmp_path,
        [revenue],
        extraction_runner,
        _request(AnalysisMeasure.NET_MARGIN),
    )

    assert result.attempts[0].outcome == "review_required"
    assert result.extraction_triggered is True
    assert result.response.calculated_metrics[0].status == DataStatus.AMBIGUOUS
    assert result.response.calculated_metrics[0].value is None
    persisted = load_fact_records(path)
    saved = next(record for record in persisted if record.fact.concept == FinancialConcept.NET_INCOME)
    assert saved.verification_status == FactVerificationStatus.REVIEW_REQUIRED


def test_existing_review_required_fact_is_distinguished_and_retried(
    tmp_path: Path,
) -> None:
    revenue = _record(FinancialConcept.REVENUE)
    verified_income = _record(FinancialConcept.NET_INCOME)
    review_income = verified_income.model_copy(
        update={
            "verification_status": FactVerificationStatus.REVIEW_REQUIRED,
            "validation_issues": ("concept_label_not_supported_by_evidence",),
            "fact": verified_income.fact.model_copy(
                update={
                    "value": None,
                    "status": DataStatus.AMBIGUOUS,
                    "issues": ("concept_label_not_supported_by_evidence",),
                }
            ),
        }
    )
    calls = 0

    def extraction_runner(*args, output_path, **kwargs):
        nonlocal calls
        calls += 1
        return SimpleNamespace(records=[verified_income], output_path=output_path)

    result, path = _run(
        tmp_path,
        [revenue, review_income],
        extraction_runner,
        _request(AnalysisMeasure.NET_MARGIN),
    )

    assert calls == 1
    assert result.extraction_triggered is True
    assert result.attempts[0].missing_concepts == ()
    assert result.attempts[0].review_required_concepts == ("net_income",)
    assert result.attempts[0].outcome == "verified"
    assert result.response.calculated_metrics[0].status == DataStatus.AVAILABLE
    saved_income = next(
        record
        for record in load_fact_records(path)
        if record.fact.concept == FinancialConcept.NET_INCOME
    )
    assert saved_income.verification_status == FactVerificationStatus.VERIFIED


def test_extraction_failure_keeps_existing_facts_and_returns_missing(
    tmp_path: Path,
) -> None:
    revenue = _record(FinancialConcept.REVENUE)

    def extraction_runner(*args, **kwargs):
        raise RuntimeError("provider detail must not escape")

    result, path = _run(
        tmp_path,
        [revenue],
        extraction_runner,
        _request(AnalysisMeasure.NET_MARGIN),
    )

    assert result.attempts[0].outcome == "failed"
    assert result.extraction_triggered is True
    assert result.attempts[0].issues == ("financial fact extraction failed",)
    assert result.response.calculated_metrics[0].status == DataStatus.MISSING
    assert load_fact_records(path) == [revenue]


def test_existing_fact_write_lock_defers_on_demand_extraction(tmp_path: Path) -> None:
    revenue = _record(FinancialConcept.REVENUE)
    root = tmp_path / "processed"
    path = root / "airbus" / "2025" / "facts.jsonl"
    write_fact_records(path, [revenue])
    store = _setup_job(tmp_path, path)
    assert store.acquire_fact_lock("airbus-2025")
    calls = 0

    def extraction_runner(*args, **kwargs):
        nonlocal calls
        calls += 1

    try:
        result = resolve_and_analyze_financials(
            _request(AnalysisMeasure.NET_MARGIN),
            embedding_provider=object(),
            vector_store=object(),
            repository_factory=lambda: FactRepository(root),
            job_store=store,
            extractor=object(),
            extraction_runner=extraction_runner,
        )
    finally:
        store.release_fact_lock("airbus-2025")

    assert calls == 0
    assert result.attempts[0].outcome == "busy"
    assert result.extraction_triggered is False
    assert result.response.calculated_metrics[0].status == DataStatus.MISSING


def test_missing_fact_without_completed_report_does_not_trigger_extraction(
    tmp_path: Path,
) -> None:
    revenue = _record(FinancialConcept.REVENUE)
    root = tmp_path / "processed"
    write_fact_records(root / "airbus" / "2025" / "facts.jsonl", [revenue])
    store = DocumentJobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    calls = 0

    def extraction_runner(*args, **kwargs):
        nonlocal calls
        calls += 1

    result = resolve_and_analyze_financials(
        _request(AnalysisMeasure.NET_MARGIN),
        embedding_provider=object(),
        vector_store=object(),
        repository_factory=lambda: FactRepository(root),
        job_store=store,
        extractor=object(),
        extraction_runner=extraction_runner,
    )

    assert calls == 0
    assert result.extraction_triggered is False
    assert result.attempts[0].outcome == "unavailable"
    assert result.attempts[0].issues == (
        "no completed registered report is available",
    )


def test_incompatible_verified_inputs_are_not_reextracted_or_calculated(
    tmp_path: Path,
) -> None:
    revenue = _record(FinancialConcept.REVENUE)
    income = _record(FinancialConcept.NET_INCOME)
    incompatible = income.model_copy(
        update={"fact": income.fact.model_copy(update={"currency": "USD"})}
    )

    def extraction_runner(*args, **kwargs):
        raise AssertionError("verified facts must not be re-extracted")

    result, _ = _run(
        tmp_path,
        [revenue, incompatible],
        extraction_runner,
        _request(AnalysisMeasure.NET_MARGIN),
    )

    assert result.attempts == ()
    assert result.response.calculated_metrics[0].status == DataStatus.NOT_COMPARABLE
    assert result.response.calculated_metrics[0].value is None


def test_revenue_growth_requires_and_resolves_prior_year_revenue() -> None:
    request = AnalysisRequest(
        company_ids=["airbus"],
        fiscal_years=[2025],
        metrics=[AnalysisMeasure.REVENUE_GROWTH],
    )
    from app.analysis_service import required_analysis_facts

    assert [(item.fiscal_year, item.concept) for item in required_analysis_facts(request)] == [
        (2024, FinancialConcept.REVENUE),
        (2025, FinancialConcept.REVENUE),
    ]


def test_operating_margin_resolves_only_missing_operating_profit(
    tmp_path: Path,
) -> None:
    revenue = _record(FinancialConcept.REVENUE)
    operating_profit = _operating_profit_record()
    calls = 0

    def extraction_runner(*args, output_path, **kwargs):
        nonlocal calls
        calls += 1
        return SimpleNamespace(
            records=[revenue, operating_profit], output_path=output_path
        )

    result, path = _run(
        tmp_path,
        [revenue],
        extraction_runner,
        _request(AnalysisMeasure.OPERATING_MARGIN),
    )

    assert calls == 1
    assert result.extraction_triggered is True
    assert result.attempts[0].concepts == ("operating_profit",)
    assert result.response.calculated_metrics[0].status == DataStatus.AVAILABLE
    persisted = load_fact_records(path)
    assert {record.fact.concept for record in persisted} == {
        FinancialConcept.REVENUE,
        FinancialConcept.OPERATING_PROFIT,
    }
    assert next(
        record for record in persisted if record.fact.concept == FinancialConcept.REVENUE
    ).fact.fact_id == revenue.fact.fact_id


def test_new_analysis_fact_requirements_are_planned() -> None:
    from app.analysis_service import required_analysis_facts

    request = AnalysisRequest(
        company_ids=["airbus"],
        fiscal_years=[2025],
        metrics=[
            AnalysisMeasure.OPERATING_MARGIN,
            AnalysisMeasure.EQUITY_ATTRIBUTABLE_TO_OWNERS,
        ],
    )

    assert [(item.fiscal_year, item.concept) for item in required_analysis_facts(request)] == [
        (2025, FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS),
        (2025, FinancialConcept.OPERATING_PROFIT),
        (2025, FinancialConcept.REVENUE),
    ]
