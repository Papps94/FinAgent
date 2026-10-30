"""Compare GPT-visible tool sets without changing FinAgent's financial services.

Offline mode runs scripted tool plans against cached validated data. It measures
capability coverage, not GPT's tool-choice or prose quality. Live mode is
separate, opt-in, paid, and leaves answer accuracy for manual review.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from time import perf_counter
from typing import Any

from app.llm import answer_with_tools
from app.tool_registry import execute_tool_call, tool_definitions_for_mode

CASES_PATH = Path(__file__).with_name("cases.json")
DEFAULT_OUTPUT = Path("data/experiments/tool_selection/results_v1.json")
MODES = ("baseline", "specialized")
_CITATION = re.compile(r"\[(S\d+)\]")


def load_cases(path: Path = CASES_PATH) -> list[dict[str, Any]]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Evaluation cases must have unique IDs")
    for case in cases:
        for mode in MODES:
            allowed = {definition["name"] for definition in tool_definitions_for_mode(mode)}
            if not case.get(mode) or any(step["name"] not in allowed for step in case[mode]):
                raise ValueError(f"Case {case['id']} has a tool unavailable in {mode}")
            if any(step["name"] == "search_reports" for step in case[mode]):
                raise ValueError("Offline plans must not use embedding/Qdrant retrieval")
    return cases


def _item(company: str, year: int, measure: str, status: str,
          value: Any, source_ids: list[str], kind: str,
          availability: str | None = None) -> dict[str, Any]:
    return {"key": f"{company}:{year}:{measure}", "kind": kind,
            "status": status, "value": str(value) if value is not None else None,
            "source_ids": source_ids, "availability": availability}


def _collect(payloads: list[dict[str, Any]]) -> dict[str, Any]:
    items: dict[str, dict[str, Any]] = {}
    comparisons: dict[str, str] = {}
    statements: dict[str, dict[str, Any]] = {}
    sources: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []
    for payload in payloads:
        for source in payload.get("sources", []):
            sources[source["source_id"]] = source
        warnings.extend(item.get("code", "unknown") for item in payload.get("warnings", []))
        for fact in payload.get("financial_facts", []):
            entry = _item(fact["company_id"], fact["fiscal_year"], fact["concept"],
                          fact["status"], fact.get("normalized_value"),
                          fact.get("source_ids", []), "fact")
            items[entry["key"]] = entry
        for metric in payload.get("calculated_metrics", []):
            entry = _item(metric["company_id"], metric["fiscal_year"], metric["metric_name"],
                          metric["status"], metric.get("value"),
                          metric.get("source_ids", []), "metric")
            items[entry["key"]] = entry
        for measure in payload.get("measures", []):
            fact = measure.get("fact") or {}
            entry = _item(payload["company_id"], measure["fiscal_year"], measure["concept"],
                          measure["status"], fact.get("normalized_value"),
                          fact.get("source_ids", []), "fact", measure.get("availability"))
            items[entry["key"]] = entry
        if "metric_name" in payload and "fiscal_year" in payload:
            entry = _item(payload["company_id"], payload["fiscal_year"], payload["metric_name"],
                          payload["status"], payload.get("value"), payload.get("source_ids", []),
                          "metric")
            items[entry["key"]] = entry
        for comparison in payload.get("comparisons", []):
            comparisons[f"{comparison['fiscal_year']}:{comparison['measure']}"] = comparison["status"]
        for statement in payload.get("statements", []):
            for row in statement.get("rows", []):
                labels = [value.get("source_id") for value in row.get("values", [])
                          if value.get("source_id")]
                statements[row["label"]] = {"status": row["validation_status"],
                                            "source_ids": labels}
    return {"items": items, "comparisons": comparisons, "statement_rows": statements,
            "sources": sources, "warnings": warnings}


def _same_value(left: str | None, right: str | None) -> bool:
    if left is None or right is None:
        return left is right
    try:
        return Decimal(left) == Decimal(right)
    except InvalidOperation:
        return left == right


def _source_valid(source_id: str, sources: dict[str, dict[str, Any]]) -> bool:
    source = sources.get(source_id)
    return bool(source and source.get("chunk_id") and source.get("source_filename")
                and source.get("page_numbers") and source.get("evidence_text"))


def _score(case: dict[str, Any], reference: dict[str, Any],
           observed: dict[str, Any]) -> dict[str, Any]:
    required = case.get("required_items", [])
    comparisons = case.get("required_comparisons", [])
    labels = case.get("required_statement_labels", [])
    numerator = 0
    denominator = len(required) + len(comparisons) + len(labels)
    metric_checks: list[bool] = []
    source_checks: list[bool] = []
    unsafe_values = []
    for key in required:
        expected = reference["items"].get(key)
        actual = observed["items"].get(key)
        if expected is None:
            raise ValueError(f"Reference lacks required item: {key}")
        matched = bool(actual and actual["status"] == expected["status"]
                       and _same_value(actual["value"], expected["value"]))
        numerator += matched
        if expected["kind"] == "metric" and expected["status"] == "available":
            metric_checks.append(matched)
        if expected["status"] != "available" and actual and actual["value"] is not None:
            unsafe_values.append(key)
        if expected["status"] == "available":
            ids = actual["source_ids"] if actual else []
            source_checks.append(bool(ids) and all(
                _source_valid(source_id, observed["sources"]) for source_id in ids
            ))
    for key in comparisons:
        numerator += observed["comparisons"].get(key) == reference["comparisons"].get(key)
    for label in labels:
        row = observed["statement_rows"].get(label)
        numerator += bool(row and row["status"] == reference["statement_rows"][label]["status"])
        if row:
            source_checks.append(bool(row["source_ids"]) and all(
                _source_valid(source_id, observed["sources"]) for source_id in row["source_ids"]
            ))
    return {
        "answer_completeness": round(numerator / denominator, 3) if denominator else None,
        "calculation_accuracy": round(sum(metric_checks) / len(metric_checks), 3)
        if metric_checks else None,
        "source_quality": round(sum(source_checks) / len(source_checks), 3)
        if source_checks else None,
        "structured_comparisons_returned": sum(key in observed["comparisons"] for key in comparisons),
        "structured_comparisons_required": len(comparisons),
        "unsafe_values_for_unavailable_items": unsafe_values,
    }


def _offline_case(case: dict[str, Any], mode: str) -> dict[str, Any]:
    outputs = []
    calls = []
    next_source = 1
    started = perf_counter()
    for step in case[mode]:
        call_start = perf_counter()
        result = execute_tool_call(step["name"], json.dumps(step["arguments"]),
                                   source_id_start=next_source)
        calls.append({"tool": step["name"], "duration_ms": round((perf_counter() - call_start) * 1000, 3)})
        next_source += len(result.sources)
        outputs.append(json.loads(result.output))
    return {"case_id": case["id"], "category": case["category"], "mode": mode,
            "question": case["question"], "tool_calls": calls,
            "tool_call_count": len(calls),
            "execution_time_ms": round((perf_counter() - started) * 1000, 3),
            "observed": _collect(outputs)}


def run_offline(cases: list[dict[str, Any]]) -> dict[str, Any]:
    results = []
    for case in cases:
        baseline = _offline_case(case, "baseline")
        specialized = _offline_case(case, "specialized")
        reference = baseline["observed"]
        for result in (baseline, specialized):
            result["scores"] = _score(case, reference, result["observed"])
            results.append(result)
    aggregates = {}
    for mode in MODES:
        members = [result for result in results if result["mode"] == mode]
        aggregates[mode] = {
            "cases": len(members), "tool_calls": sum(item["tool_call_count"] for item in members),
            "execution_time_ms": round(sum(item["execution_time_ms"] for item in members), 3),
            "mean_answer_completeness": round(sum(item["scores"]["answer_completeness"] for item in members) / len(members), 3),
            "structured_comparisons_returned": sum(item["scores"]["structured_comparisons_returned"] for item in members),
        }
    return {"version": 1, "evaluation_type": "offline_scripted_capability",
            "reference": "baseline deterministic Analysis/tool outputs; not independent ground truth",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "results": results, "aggregates": aggregates}


def run_live(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Paid, opt-in Responses run; accuracy and prose completeness need human review."""
    results = []
    for case in cases:
        for mode in MODES:
            started = perf_counter()
            try:
                generated = answer_with_tools(case["question"], tool_mode=mode)
                sources = [source.model_dump(mode="json") for source in generated.sources]
                known = {source["source_id"] for source in sources}
                cited = set(_CITATION.findall(generated.answer))
                source_quality = (sum(bool(source.get("chunk_id") and source.get("company")
                                            and source.get("reporting_year")
                                            and source.get("source_filename")
                                            and source.get("page_numbers"))
                                      for source in sources if source["source_id"] in cited)
                                  / len(cited)) if cited else None
                results.append({
                    "case_id": case["id"], "category": case["category"], "mode": mode,
                    "question": case["question"], "answer": generated.answer,
                    "sources": sources, "tool_trace": [step.model_dump(mode="json") for step in generated.tool_trace],
                    "tool_call_count": len(generated.tool_trace),
                    "execution_time_ms": round((perf_counter() - started) * 1000, 3),
                    "citation_ids_valid": cited <= known,
                    "citation_metadata_quality": round(source_quality, 3)
                    if source_quality is not None else None,
                    "answer_completeness": None, "calculation_accuracy": None,
                    "source_quality": None, "manual_review_required": True,
                    "manual_review": {"answer_completeness": None,
                                      "calculation_accuracy": None,
                                      "citation_claim_support": None,
                                      "comparability_safeguards": None},
                    "required_items": case.get("required_items", []),
                    "required_comparisons": case.get("required_comparisons", []),
                })
            except Exception as exc:
                results.append({"case_id": case["id"], "category": case["category"],
                                "mode": mode, "error_type": type(exc).__name__,
                                "execution_time_ms": round((perf_counter() - started) * 1000, 3)})
    return {"version": 1, "evaluation_type": "live_openai_manual_review_required",
            "created_at": datetime.now(timezone.utc).isoformat(), "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare baseline and specialized FinAgent tools")
    parser.add_argument("--live", action="store_true", help="Run paid OpenAI agent calls")
    parser.add_argument("--confirm-paid", action="store_true", help="Explicitly permit paid calls")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.live and not args.confirm_paid:
        parser.error("--live requires --confirm-paid")
    cases = load_cases()
    report = run_live(cases) if args.live else run_offline(cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {report['evaluation_type']} comparison to {args.output}")
    if "aggregates" in report:
        for mode, totals in report["aggregates"].items():
            print(f"{mode}: {totals['tool_calls']} calls, "
                  f"{totals['mean_answer_completeness']:.3f} mean completeness, "
                  f"{totals['structured_comparisons_returned']} structured comparisons")


if __name__ == "__main__":
    main()
