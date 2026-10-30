"""Safe, bounded public summaries of the tools FinAgent actually handled."""

import json
from typing import Literal

from pydantic import BaseModel, Field


SafeValue = str | int | bool


class ToolTrace(BaseModel):
    tool_name: str
    argument_summary: dict[str, SafeValue] = Field(default_factory=dict)
    duration_ms: int = Field(ge=0)
    status: Literal["success", "error", "rejected"]
    executed: bool
    error_code: str | None = None
    result_metadata: dict[str, SafeValue] = Field(default_factory=dict)


def safe_argument_summary(name: str, arguments_json: str) -> dict[str, SafeValue]:
    """Never include free text, numeric financial inputs, IDs, or unknown keys."""
    try:
        arguments = json.loads(arguments_json)
    except (TypeError, ValueError):
        return {}
    if not isinstance(arguments, dict):
        return {}

    def count(key: str) -> int:
        value = arguments.get(key)
        return min(len(value), 20) if isinstance(value, list) else 0

    if name == "search_reports":
        top_k = arguments.get("top_k")
        return {
            "company_filter": isinstance(arguments.get("company"), str) and bool(arguments["company"].strip()),
            "year_filter": type(arguments.get("reporting_year")) is int,
            "top_k": top_k if type(top_k) is int and 1 <= top_k <= 10 else 0,
        }
    if name in {"analyze_financials", "compare_financials"}:
        return {"company_count": count("company_ids"), "year_count": count("fiscal_years"),
                "measure_count": count("metrics")}
    if name == "get_validated_measures":
        return {"year_count": count("fiscal_years"), "concept_count": count("concepts")}
    if name == "explore_financial_statements":
        allowed = {"consolidated_income_statement", "consolidated_balance_sheet",
                   "consolidated_cash_flow_statement"}
        kind = arguments.get("statement_type")
        return {"statement_type": kind if isinstance(kind, str) and kind in allowed else "unknown"}
    if name == "calculate_financial_ratio":
        from app.financial_metrics import MetricName

        metric = arguments.get("metric_name")
        return {"metric_name": metric if isinstance(metric, str) and metric in MetricName._value2member_map_ else "unknown"}
    if name == "compare_financial_periods":
        return {"concept_count": count("concepts"),
                "year_count": sum(type(arguments.get(key)) is int
                                  for key in ("prior_year", "current_year"))}
    if name == "reconcile_statement_rows":
        return {"component_count": count("component_measure_ids"),
                "year_filter": type(arguments.get("reporting_year")) is int}
    if name == "generate_financial_report":
        return {"company_count": count("company_ids"), "year_count": count("fiscal_years"),
                "focus_count": count("focus_areas")}
    if name == "calculate_roe":
        return {"input_count": sum(key in arguments for key in ("net_income", "equity"))}
    return {}


def safe_result_metadata(name: str, output: str, source_count: int) -> dict[str, SafeValue]:
    """Only counts and allowlisted status codes, never tool text or values."""
    metadata: dict[str, SafeValue] = {"source_count": source_count}
    try:
        result = json.loads(output)
    except (TypeError, ValueError):
        return metadata
    if not isinstance(result, dict):
        return metadata
    if name == "search_reports":
        value = result.get("sources")
        metadata["result_count"] = min(len(value), 100) if isinstance(value, list) else 0
    elif name in {"analyze_financials", "compare_financials"}:
        for field, label in (("financial_facts", "fact_count"),
                             ("calculated_metrics", "metric_count"),
                             ("comparisons", "comparison_count"),
                             ("unavailable_or_non_comparable", "unavailable_count")):
            value = result.get(field)
            metadata[label] = min(len(value), 100) if isinstance(value, list) else 0
    elif name == "get_validated_measures":
        measures = result.get("measures")
        if isinstance(measures, list):
            metadata["result_count"] = min(len(measures), 100)
            metadata["available_count"] = sum(
                isinstance(item, dict) and item.get("status") == "available" for item in measures
            )
    elif name == "explore_financial_statements":
        statements = result.get("statements")
        if isinstance(statements, list):
            metadata["statement_count"] = min(len(statements), 100)
            metadata["row_count"] = sum(len(item.get("rows", [])) for item in statements
                                        if isinstance(item, dict))
    elif name == "calculate_financial_ratio":
        status = result.get("status")
        if isinstance(status, str) and status in {"available", "missing", "ambiguous", "invalid", "not_comparable"}:
            metadata["result_status"] = status
    elif name == "compare_financial_periods":
        changes = result.get("changes")
        if isinstance(changes, list):
            metadata["result_count"] = min(len(changes), 100)
            metadata["available_count"] = sum(
                isinstance(item, dict) and item.get("status") == "available"
                for item in changes)
    elif name == "reconcile_statement_rows":
        metadata["reconciled"] = result.get("status") == "reconciled"
        metadata["component_count"] = min(len(result.get("components", [])), 20)
        allowed_issues = {"statement_not_unique_or_missing", "statement_scope_or_basis_unverified",
                          "row_identity_invalid", "row_unverified_or_nonmonetary",
                          "value_or_provenance_unverified", "comparative_values_missing",
                          "period_or_units_not_comparable", "nonzero_residual"}
        issues = result.get("issues")
        if isinstance(issues, list) and issues and issues[0] in allowed_issues:
            metadata["issue_code"] = issues[0]
    elif name == "calculate_roe":
        metadata["calculated"] = result.get("ok") is True
    elif name == "generate_financial_report":
        metadata["queued"] = result.get("ok") is True
        status = result.get("status")
        if status in {"queued", "preparing", "commentary", "rendering", "completed", "failed"}:
            metadata["job_status"] = status
    return metadata


def safe_result_error_code(output: str) -> str | None:
    """Recognize only public tool-domain errors; discard arbitrary error text."""
    try:
        result = json.loads(output)
    except (TypeError, ValueError):
        return None
    if not isinstance(result, dict) or result.get("ok") is not False:
        return None
    code = result.get("error")
    return code if isinstance(code, str) and code in {"equity_must_not_be_zero"} else "tool_returned_error"
