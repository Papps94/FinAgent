"""Tests for the deterministic financial analysis API and service."""

from decimal import Decimal
from pathlib import Path

from fastapi.testclient import TestClient

from app.analysis_models import AnalysisMeasure, AnalysisRequest
from app.analysis_resolution import FactResolutionAttempt, OnDemandAnalysisResult
from app.analysis_service import analyze_financials
from app.fact_repository import FactRepository
from app.fact_store import load_fact_records, write_fact_records
from app.financial_facts import AttributionScope, DataStatus, FinancialConcept
from app.main import app


client = TestClient(app)


def find(items, **expected):
    return next(
        item
        for item in items
        if all(getattr(item, key) == value for key, value in expected.items())
    )


def test_analysis_options_expose_fact_backed_companies_years_and_metrics() -> None:
    response = client.get("/analysis/options")

    assert response.status_code == 200
    payload = response.json()
    assert payload["companies"] == [
        {"company_id": "airbus", "name": "Airbus", "fiscal_years": [2024, 2025]},
        {"company_id": "safran", "name": "Safran", "fiscal_years": [2025]},
        {"company_id": "vinci", "name": "Vinci", "fiscal_years": [2025]},
    ]
    assert [metric["key"] for metric in payload["metrics"]] == [
        "revenue",
        "operating_profit",
        "net_income",
        "total_assets",
        "total_equity",
        "equity_attributable_to_owners",
        "revenue_growth",
        "operating_margin",
        "net_margin",
        "current_assets",
        "current_liabilities",
        "operating_cash_flow",
        "current_ratio",
        "operating_cash_flow_margin",
    ]
    assert payload["accounting_bases"] == ["ifrs"]
    assert payload["consolidation_scopes"] == ["consolidated"]


def test_analysis_returns_exact_facts_metrics_sources_and_missing_growth() -> None:
    result = analyze_financials(
        AnalysisRequest(company_ids=["airbus"], fiscal_years=[2024, 2025])
    )

    assert result.selection.metrics == [
        AnalysisMeasure.REVENUE,
        AnalysisMeasure.NET_INCOME,
        AnalysisMeasure.TOTAL_ASSETS,
        AnalysisMeasure.TOTAL_EQUITY,
        AnalysisMeasure.REVENUE_GROWTH,
        AnalysisMeasure.NET_MARGIN,
    ]
    assert result.status.value == "partial"
    assert len(result.observations) == 8
    assert len(result.calculated_metrics) == 4
    revenue = find(
        result.observations,
        company_id="airbus",
        fiscal_year=2025,
        concept=FinancialConcept.REVENUE,
    )
    assert revenue.value == Decimal("73420")
    assert revenue.normalized_value == Decimal("73420000000")
    assert revenue.source_ids

    growth = find(
        result.calculated_metrics,
        fiscal_year=2025,
        metric_name=AnalysisMeasure.REVENUE_GROWTH.value,
    )
    assert growth.status == DataStatus.AVAILABLE
    assert growth.value == Decimal("6.052289469882998699985555395")
    assert len(growth.input_fact_ids) == 2
    assert len(growth.source_ids) == 2

    prior_growth = find(
        result.calculated_metrics,
        fiscal_year=2024,
        metric_name=AnalysisMeasure.REVENUE_GROWTH.value,
    )
    assert prior_growth.status == DataStatus.MISSING
    assert prior_growth.value is None
    assert any(warning.code == "revenue_growth_missing" for warning in result.warnings)


def test_new_statement_measures_are_opt_in_and_read_only_analysis_does_not_invent_them() -> None:
    result = analyze_financials(AnalysisRequest(
        company_ids=["airbus"], fiscal_years=[2025],
        metrics=["current_assets", "current_liabilities", "operating_cash_flow",
                 "current_ratio", "operating_cash_flow_margin"],
    ))
    assert len(result.observations) == 4  # cash-flow margin also needs revenue
    assert len(result.calculated_metrics) == 2
    assert all(item.value is None for item in result.calculated_metrics)
    assert all(item.status == DataStatus.MISSING for item in result.calculated_metrics)
    assert find(result.calculated_metrics, metric_name="current_ratio").source_ids == []
    assert find(result.calculated_metrics, metric_name="operating_cash_flow_margin").source_ids


def test_cross_company_analysis_marks_missing_growth_comparison_unavailable() -> None:
    result = analyze_financials(
        AnalysisRequest(
            company_ids=["airbus", "safran"],
            fiscal_years=[2025],
        )
    )

    assert result.status.value == "partial"
    net_margin = find(
        result.comparisons,
        fiscal_year=2025,
        measure=AnalysisMeasure.NET_MARGIN,
    )
    growth = find(
        result.comparisons,
        fiscal_year=2025,
        measure=AnalysisMeasure.REVENUE_GROWTH,
    )
    assert net_margin.status == DataStatus.AVAILABLE
    assert growth.status == DataStatus.MISSING
    assert growth.issues


def test_missing_company_year_returns_nulls_and_warnings_not_invented_values() -> None:
    result = analyze_financials(
        AnalysisRequest(
            company_ids=["safran"],
            fiscal_years=[2024],
            metrics=[AnalysisMeasure.REVENUE, AnalysisMeasure.NET_MARGIN],
        )
    )

    assert result.status.value == "unavailable"
    assert all(item.value is None for item in result.observations)
    assert all(item.status == DataStatus.MISSING for item in result.observations)
    assert result.calculated_metrics[0].value is None
    assert result.calculated_metrics[0].status == DataStatus.MISSING
    assert len(result.warnings) == 2


def test_analysis_api_serializes_decimal_values_without_float_rounding() -> None:
    response = client.post(
        "/analysis",
        json={
            "company_ids": ["airbus"],
            "fiscal_years": [2025],
            "metrics": ["revenue", "net_margin"],
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["observations"][0]["value"] == "73420"
    assert payload["observations"][0]["normalized_value"] == "73420000000"
    assert isinstance(payload["calculated_metrics"][0]["value"], str)
    assert payload["sources"][0]["chunk_id"]
    assert payload["sources"][0]["page_numbers"]
    assert payload["sources"][0]["evidence_text"]


def test_analysis_api_rejects_unknown_company() -> None:
    response = client.post(
        "/analysis",
        json={"company_ids": ["unknown"], "fiscal_years": [2025]},
    )

    assert response.status_code == 422
    assert response.json() == {"detail": "Unknown analysis company: unknown"}


def test_analysis_resolution_endpoint_delegates_to_production_resolver(
    monkeypatch,
) -> None:
    calls: list[AnalysisRequest] = []

    def fake_resolver(request: AnalysisRequest) -> OnDemandAnalysisResult:
        calls.append(request)
        return OnDemandAnalysisResult(
            response=analyze_financials(request),
            repository=FactRepository(),
            attempts=(
                FactResolutionAttempt(
                    company_id="airbus",
                    fiscal_year=2025,
                    concepts=("operating_profit",),
                    outcome="verified",
                    extraction_invoked=True,
                ),
            ),
        )

    monkeypatch.setattr("app.main.resolve_and_analyze_financials", fake_resolver)
    response = client.post(
        "/analysis/resolve",
        json={
            "company_ids": ["airbus"],
            "fiscal_years": [2025],
            "metrics": ["operating_margin"],
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert len(calls) == 1
    assert calls[0].metrics == [AnalysisMeasure.OPERATING_MARGIN]
    assert payload["extraction_triggered"] is True
    assert payload["attempts"] == [
        {
            "company_id": "airbus",
            "fiscal_year": 2025,
            "concepts": ["operating_profit"],
            "outcome": "verified",
            "issues": [],
            "candidates_requiring_review": [],
            "missing_concepts": [],
            "review_required_concepts": [],
        }
    ]
    assert payload["analysis"]["selection"]["metrics"] == ["operating_margin"]


def test_analysis_resolution_endpoint_reports_no_extraction_when_facts_exist(
    monkeypatch,
) -> None:
    def fake_resolver(request: AnalysisRequest) -> OnDemandAnalysisResult:
        return OnDemandAnalysisResult(
            response=analyze_financials(request),
            repository=FactRepository(),
            attempts=(),
        )

    monkeypatch.setattr("app.main.resolve_and_analyze_financials", fake_resolver)
    response = client.post(
        "/analysis/resolve",
        json={
            "company_ids": ["airbus"],
            "fiscal_years": [2025],
            "metrics": ["revenue"],
        },
    )

    assert response.status_code == 200
    assert response.json()["extraction_triggered"] is False
    assert response.json()["attempts"] == []


def _airbus_revenue_record():
    return next(
        record
        for record in load_fact_records(
            Path("data/processed/airbus/2025/facts.jsonl")
        )
        if record.fact.concept == FinancialConcept.REVENUE
    )


def test_duplicate_verified_facts_are_ambiguous(tmp_path: Path) -> None:
    original = _airbus_revenue_record()
    conflicting_fact = original.fact.model_copy(
        update={"fact_id": "conflicting-revenue", "value": Decimal("99999")}
    )
    conflicting = original.model_copy(update={"fact": conflicting_fact})
    path = tmp_path / "airbus" / "2025" / "facts.jsonl"
    write_fact_records(path, [original, conflicting])

    result = analyze_financials(
        AnalysisRequest(
            company_ids=["airbus"],
            fiscal_years=[2025],
            metrics=[AnalysisMeasure.REVENUE],
        ),
        FactRepository(tmp_path),
    )

    assert result.status.value == "unavailable"
    assert result.observations[0].status == DataStatus.AMBIGUOUS
    assert result.observations[0].value is None
    assert "conflicting" in result.observations[0].issues[0]


def test_cross_company_context_mismatch_is_not_comparable(tmp_path: Path) -> None:
    airbus = _airbus_revenue_record()
    other_fact = airbus.fact.model_copy(
        update={
            "fact_id": "other-revenue",
            "company": "Other Corp",
            "currency": "USD",
        }
    )
    other = airbus.model_copy(update={"company": "Other Corp", "fact": other_fact})
    write_fact_records(tmp_path / "airbus" / "2025" / "facts.jsonl", [airbus])
    write_fact_records(tmp_path / "other-corp" / "2025" / "facts.jsonl", [other])

    result = analyze_financials(
        AnalysisRequest(
            company_ids=["airbus", "other-corp"],
            fiscal_years=[2025],
            metrics=[AnalysisMeasure.REVENUE],
        ),
        FactRepository(tmp_path),
    )

    assert result.status.value == "partial"
    assert result.comparisons[0].status == DataStatus.NOT_COMPARABLE
    assert result.comparisons[0].issues


def test_analysis_exposes_new_facts_and_calculates_operating_margin(
    tmp_path: Path,
) -> None:
    source_records = load_fact_records(
        Path("data/processed/airbus/2025/facts.jsonl")
    )
    revenue = next(
        record
        for record in source_records
        if record.fact.concept == FinancialConcept.REVENUE
    )
    total_equity = next(
        record
        for record in source_records
        if record.fact.concept == FinancialConcept.TOTAL_EQUITY
    )
    operating_profit = revenue.model_copy(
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
    owners_equity = total_equity.model_copy(
        update={
            "fact": total_equity.fact.model_copy(
                update={
                    "fact_id": "airbus-2025-owners-equity",
                    "concept": FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS,
                    "value": Decimal("26104"),
                    "attribution_scope": AttributionScope.OWNERS_OF_PARENT,
                }
            )
        }
    )
    write_fact_records(
        tmp_path / "airbus" / "2025" / "facts.jsonl",
        [revenue, operating_profit, owners_equity],
    )

    result = analyze_financials(
        AnalysisRequest(
            company_ids=["airbus"],
            fiscal_years=[2025],
            metrics=[
                AnalysisMeasure.OPERATING_PROFIT,
                AnalysisMeasure.EQUITY_ATTRIBUTABLE_TO_OWNERS,
                AnalysisMeasure.OPERATING_MARGIN,
            ],
        ),
        FactRepository(tmp_path),
    )

    assert result.status.value == "complete"
    assert {item.concept for item in result.observations} == {
        FinancialConcept.REVENUE,
        FinancialConcept.OPERATING_PROFIT,
        FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS,
    }
    margin = result.calculated_metrics[0]
    assert margin.metric_name.value == "operating_margin"
    assert margin.value == Decimal("6082") / Decimal("73420") * Decimal("100")
    assert margin.input_fact_ids == [
        "airbus-2025-operating-profit",
        revenue.fact.fact_id,
    ]
    assert margin.source_ids
