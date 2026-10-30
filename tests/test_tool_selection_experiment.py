"""Offline checks for the reversible GPT tool selection and evaluation harness."""

import json
import hashlib
import sys
from pathlib import Path

import pytest

from experiments.tool_selection import evaluate


def test_cases_are_mode_fair_and_cover_required_categories() -> None:
    cases = evaluate.load_cases()
    assert {case["category"] for case in cases} == {
        "single_company_analysis", "multi_company_comparison", "multi_year_comparison",
        "individual_ratio", "statement_exploration", "missing_or_unverified",
    }
    assert all(case["question"] and case["baseline"] and case["specialized"] for case in cases)
    assert all(step["name"] not in {"compare_financials", "calculate_roe"} for case in cases
               for mode in evaluate.MODES for step in case[mode])


def test_offline_evaluation_uses_cached_data_without_provider_or_qdrant(monkeypatch) -> None:
    def forbidden(*_args, **_kwargs):
        raise AssertionError("Offline evaluation attempted an external service")

    monkeypatch.setattr(evaluate, "answer_with_tools", forbidden)
    monkeypatch.setattr("app.report_tools.search_reports", forbidden)
    monkeypatch.setattr("app.embeddings.OpenAIEmbeddingProvider", forbidden)
    monkeypatch.setattr("app.vector_store.QdrantVectorStore.from_environment", forbidden)
    protected = [Path("data/state/financial_knowledge.sqlite3"),
                 *Path("data/processed").glob("*/*/facts.jsonl")]
    before = {str(path): hashlib.sha256(path.read_bytes()).digest() for path in protected}
    report = evaluate.run_offline(evaluate.load_cases())
    assert {str(path): hashlib.sha256(path.read_bytes()).digest()
            for path in protected} == before
    assert report["evaluation_type"] == "offline_scripted_capability"
    assert len(report["results"]) == 12
    assert {result["question"] for result in report["results"]} == {
        case["question"] for case in evaluate.load_cases()
    }
    by_case = {(result["case_id"], result["mode"]): result for result in report["results"]}
    assert by_case[("multi_company", "baseline")]["scores"]["structured_comparisons_returned"] == 2
    assert by_case[("multi_company", "specialized")]["scores"]["structured_comparisons_returned"] == 0
    assert by_case[("unverified_fact", "baseline")]["observed"]["items"]["vinci:2025:total_assets"]["value"] is None
    assert by_case[("unverified_fact", "specialized")]["observed"]["items"]["vinci:2025:total_assets"]["value"] is None
    assert all(not result["scores"]["unsafe_values_for_unavailable_items"] for result in report["results"])


def test_scoring_rejects_wrong_value_or_unsupported_source() -> None:
    case = {"required_items": ["airbus:2025:revenue"]}
    reference = {"items": {"airbus:2025:revenue": {
        "key": "airbus:2025:revenue", "kind": "fact", "status": "available",
        "value": "100", "source_ids": ["S1"]}},
        "comparisons": {}, "statement_rows": {}, "sources": {}}
    observed = {"items": {"airbus:2025:revenue": {
        "key": "airbus:2025:revenue", "kind": "fact", "status": "available",
        "value": "101", "source_ids": ["S2"]}},
        "comparisons": {}, "statement_rows": {}, "sources": {}}
    scores = evaluate._score(case, reference, observed)
    assert scores["answer_completeness"] == 0
    assert scores["source_quality"] == 0


def test_search_tool_cannot_be_added_to_offline_plan(tmp_path: Path) -> None:
    path = tmp_path / "cases.json"
    case = evaluate.load_cases()[0]
    case["specialized"][0]["name"] = "search_reports"
    path.write_text(json.dumps([case]), encoding="utf-8")
    with pytest.raises(ValueError, match="embedding/Qdrant"):
        evaluate.load_cases(path)


def test_live_mode_requires_explicit_paid_confirmation(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(sys, "argv", ["evaluate", "--live", "--output", str(tmp_path / "out.json")])
    monkeypatch.setattr(evaluate, "run_live", lambda _cases: (_ for _ in ()).throw(
        AssertionError("live requests must not start")))
    with pytest.raises(SystemExit) as exc:
        evaluate.main()
    assert exc.value.code == 2
    assert not (tmp_path / "out.json").exists()
