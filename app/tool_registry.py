"""Explicit tool definitions, validation, and dispatch for FinAgent."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from app.analysis_models import AnalysisMeasure, AnalysisRequest
from app.analysis_service import AnalysisSelectionError
from app.analysis_tools import run_financial_analysis
from app.agent_financial_tools import (
    calculate_financial_ratio, compare_financial_periods,
    explore_financial_statements, get_validated_measures,
    reconcile_statement_rows,
)
from app.financial_facts import FinancialConcept
from app.financial_metrics import MetricName
from app.statement_models import StatementType
from app.models import AnswerSource
from app.report_tools import search_reports
from app.chat_report_tool import queue_chat_report
from app.financial_report_models import ReportJob


SEARCH_REPORTS_TOOL = {
    "type": "function",
    "name": "search_reports",
    "description": (
        "Search indexed financial reports for evidence needed to answer a "
        "company- or report-specific factual question. For comparisons, search "
        "each company separately using its exact company and reporting-year "
        "filters. Name the precise accounting measure in the query, such as "
        "IFRS consolidated net income attributable to owners, adjusted revenue, "
        "or recurring operating income."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "A focused search query using the report's likely accounting "
                    "terminology and identifying whether a figure is consolidated, "
                    "adjusted, attributable, or recurring."
                ),
            },
            "company": {
                "type": ["string", "null"],
                "description": "Optional exact company filter.",
            },
            "reporting_year": {
                "type": ["integer", "null"],
                "description": "Optional reporting-year filter.",
            },
            "top_k": {
                "type": "integer",
                "minimum": 1,
                "maximum": 10,
                "description": "Number of ranked chunks to retrieve; normally 5.",
            },
        },
        "required": ["query", "company", "reporting_year", "top_k"],
        "additionalProperties": False,
    },
    "strict": True,
}

ANALYZE_FINANCIALS_TOOL = {
    "type": "function",
    "name": "analyze_financials",
    "description": (
        "Run FinAgent's deterministic financial analysis engine for structured "
        "company analysis, cross-company comparisons, period comparisons, or "
        "requests involving several financial facts or calculated metrics. The "
        "engine resolves verified facts, calculates supported metrics, checks "
        "comparability, and returns provenance. Prefer this over asking the LLM "
        "to calculate report-based metrics."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "company_ids": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1,
                "maxItems": 10,
                "description": "Canonical company IDs, such as airbus, safran, or vinci.",
            },
            "fiscal_years": {
                "type": "array",
                "items": {"type": "integer", "minimum": 1900, "maximum": 2200},
                "minItems": 1,
                "maxItems": 20,
                "description": "Fiscal years required for the analysis or comparison.",
            },
            "metrics": {
                "type": "array",
                "items": {"type": "string", "enum": [item.value for item in AnalysisMeasure]},
                "minItems": 1,
                "description": "Facts and deterministic metrics requested by the user.",
            },
            "accounting_basis": {
                "type": "string",
                "enum": ["ifrs"],
                "description": "Accounting basis; currently IFRS only.",
            },
            "consolidation_scope": {
                "type": "string",
                "enum": ["consolidated"],
                "description": "Statement scope; currently consolidated only.",
            },
        },
        "required": [
            "company_ids",
            "fiscal_years",
            "metrics",
            "accounting_basis",
            "consolidation_scope",
        ],
        "additionalProperties": False,
    },
    "strict": True,
}

GET_VALIDATED_MEASURES_TOOL = {
    "type": "function", "name": "get_validated_measures",
    "description": "Read validated IFRS consolidated financial measures from cached SQLite knowledge, or explicitly labeled v4 fallback. Never extracts new data.",
    "parameters": {"type": "object", "properties": {
        "company_id": {"type": "string"},
        "fiscal_years": {"type": "array", "items": {"type": "integer", "minimum": 1900, "maximum": 2200}, "minItems": 1, "maxItems": 5},
        "concepts": {"type": "array", "items": {"type": "string", "enum": [item.value for item in FinancialConcept]}, "minItems": 1, "maxItems": 8},
    }, "required": ["company_id", "fiscal_years", "concepts"], "additionalProperties": False},
    "strict": True,
}

EXPLORE_FINANCIAL_STATEMENTS_TOOL = {
    "type": "function", "name": "explore_financial_statements",
    "description": "Inspect original reported rows, comparative columns, validation states and provenance in an already cached consolidated statement. Unverified rows are not calculation inputs.",
    "parameters": {"type": "object", "properties": {
        "company_id": {"type": "string"},
        "reporting_year": {"type": "integer", "minimum": 1900, "maximum": 2200},
        "statement_type": {"type": "string", "enum": [item.value for item in StatementType]},
    }, "required": ["company_id", "reporting_year", "statement_type"], "additionalProperties": False},
    "strict": True,
}

CALCULATE_FINANCIAL_RATIO_TOOL = {
    "type": "function", "name": "calculate_financial_ratio",
    "description": "Calculate a supported ratio using only verified compatible facts and FinAgent's deterministic Decimal formulas. Never calculate a report ratio yourself.",
    "parameters": {"type": "object", "properties": {
        "company_id": {"type": "string"},
        "fiscal_year": {"type": "integer", "minimum": 1900, "maximum": 2200},
        "metric_name": {"type": "string", "enum": [item.value for item in MetricName]},
    }, "required": ["company_id", "fiscal_year", "metric_name"], "additionalProperties": False},
    "strict": True,
}

COMPARE_FINANCIAL_PERIODS_TOOL = {
    "type": "function", "name": "compare_financial_periods",
    "description": (
        "Compute exact period movements for the same verified IFRS consolidated "
        "financial concepts. Returns both source-backed inputs, their compatible "
        "absolute change and, only when meaningful, percentage change. A movement "
        "is not a causal explanation or complete earnings bridge; search report "
        "notes for drivers and state any unresolved residual."
    ),
    "parameters": {"type": "object", "properties": {
        "company_id": {"type": "string"},
        "prior_year": {"type": "integer", "minimum": 1900, "maximum": 2200},
        "current_year": {"type": "integer", "minimum": 1900, "maximum": 2200},
        "concepts": {"type": "array", "items": {"type": "string",
                     "enum": [item.value for item in FinancialConcept]},
                     "minItems": 1, "maxItems": 4},
    }, "required": ["company_id", "prior_year", "current_year", "concepts"],
        "additionalProperties": False}, "strict": True,
}

RECONCILE_STATEMENT_ROWS_TOOL = {
    "type": "function", "name": "reconcile_statement_rows",
    "description": (
        "Test whether selected validated comparative income-statement rows add "
        "exactly to a reported subtotal in both years. First use "
        "explore_financial_statements to obtain stable reported_measure_id values. "
        "An exact unique original row label also works; ambiguous labels fail closed. "
        "Returns exact row movements and residuals with source evidence. "
        "A balanced arithmetic bridge is not proof of an economic cause."
    ),
    "parameters": {"type": "object", "properties": {
        "company_id": {"type": "string"},
        "reporting_year": {"type": "integer", "minimum": 1900, "maximum": 2200},
        "target_measure_id": {"type": "string"},
        "component_measure_ids": {"type": "array", "items": {"type": "string"},
                                  "minItems": 2, "maxItems": 6},
    }, "required": ["company_id", "reporting_year", "target_measure_id",
                    "component_measure_ids"], "additionalProperties": False},
    "strict": True,
}

GENERATE_FINANCIAL_REPORT_TOOL = {
    "type": "function", "name": "generate_financial_report",
    "description": (
        "Queue a professional PDF report from existing validated financial data. "
        "Use only when the user explicitly requests a report or PDF. Resolve companies, "
        "years and focus from the current request and recent conversation, but never "
        "guess. Pass empty arrays or null for essential missing details so FinAgent can "
        "ask a clarification. This starts an asynchronous job; it does not return a PDF."
    ),
    "parameters": {"type": "object", "properties": {
        "company_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
        "fiscal_years": {"type": "array", "items": {"type": "integer", "minimum": 1900, "maximum": 2200}, "maxItems": 10},
        "report_type": {"type": ["string", "null"], "enum": ["single_company", "company_comparison", None]},
        "focus_areas": {"type": "array", "items": {"type": "string", "enum":
                        ["profitability", "cash_flow", "liquidity", "growth"]}, "maxItems": 4},
    }, "required": ["company_ids", "fiscal_years", "report_type", "focus_areas"],
        "additionalProperties": False}, "strict": True,
}

TOOL_DEFINITIONS = [SEARCH_REPORTS_TOOL, ANALYZE_FINANCIALS_TOOL,
                    GET_VALIDATED_MEASURES_TOOL, EXPLORE_FINANCIAL_STATEMENTS_TOOL,
                    CALCULATE_FINANCIAL_RATIO_TOOL, COMPARE_FINANCIAL_PERIODS_TOOL,
                    RECONCILE_STATEMENT_ROWS_TOOL,
                    GENERATE_FINANCIAL_REPORT_TOOL]
SPECIALIZED_TOOL_DEFINITIONS = [definition for definition in TOOL_DEFINITIONS
                                if definition["name"] != "analyze_financials"]


def tool_definitions_for_mode(mode: str) -> list[dict[str, Any]]:
    """Select the GPT-visible schemas; Python financial services stay unchanged."""
    if mode == "baseline":
        return TOOL_DEFINITIONS
    if mode == "specialized":
        return SPECIALIZED_TOOL_DEFINITIONS
    raise ValueError("FINAGENT_AGENT_TOOL_MODE must be baseline or specialized")
TOOL_HANDLERS: dict[str, Callable[..., Any]] = {
    "search_reports": search_reports,
    "analyze_financials": run_financial_analysis,
    "get_validated_measures": get_validated_measures,
    "explore_financial_statements": explore_financial_statements,
    "calculate_financial_ratio": calculate_financial_ratio,
    "compare_financial_periods": compare_financial_periods,
    "reconcile_statement_rows": reconcile_statement_rows,
    "compare_financials": run_financial_analysis,
    "generate_financial_report": queue_chat_report,
}


@dataclass(frozen=True)
class ToolExecutionResult:
    output: str
    sources: list[AnswerSource]
    report_job: ReportJob | None = None


class ToolRegistryError(Exception):
    """Base exception for rejected tool calls."""


class UnknownToolError(ToolRegistryError):
    """Raised when a model requests a tool that is not registered."""


class ToolArgumentsError(ToolRegistryError):
    """Raised when tool arguments fail local validation."""


def _validated_search_arguments(arguments: Any) -> dict[str, Any]:
    required = {"query", "company", "reporting_year", "top_k"}
    if not isinstance(arguments, dict):
        raise ToolArgumentsError("Tool arguments must be a JSON object")
    if set(arguments) != required:
        raise ToolArgumentsError("search_reports received invalid arguments")

    query = arguments["query"]
    if not isinstance(query, str) or not query.strip():
        raise ToolArgumentsError("query must be a non-empty string")
    company = arguments["company"]
    if company is not None and (
        not isinstance(company, str) or not company.strip()
    ):
        raise ToolArgumentsError("company must be a non-empty string or null")
    reporting_year = arguments["reporting_year"]
    if reporting_year is not None and (
        isinstance(reporting_year, bool) or not isinstance(reporting_year, int)
    ):
        raise ToolArgumentsError("reporting_year must be an integer or null")
    top_k = arguments["top_k"]
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 10:
        raise ToolArgumentsError("top_k must be an integer between 1 and 10")
    return {
        "query": query.strip(),
        "company": company.strip() if company else None,
        "reporting_year": reporting_year,
        "top_k": top_k,
    }


def _validated_analysis_arguments(arguments: Any) -> AnalysisRequest:
    required = {
        "company_ids",
        "fiscal_years",
        "metrics",
        "accounting_basis",
        "consolidation_scope",
    }
    if not isinstance(arguments, dict) or set(arguments) != required:
        raise ToolArgumentsError("analyze_financials received invalid arguments")
    if arguments.get("accounting_basis") != "ifrs":
        raise ToolArgumentsError("analyze_financials currently supports IFRS only")
    if arguments.get("consolidation_scope") != "consolidated":
        raise ToolArgumentsError(
            "analyze_financials currently supports consolidated scope only"
        )
    try:
        return AnalysisRequest.model_validate(arguments)
    except ValidationError as exc:
        raise ToolArgumentsError("analyze_financials arguments are invalid") from exc


def _validated_financial_arguments(name: str, arguments: Any) -> dict[str, Any]:
    required = {
        "get_validated_measures": {"company_id", "fiscal_years", "concepts"},
        "explore_financial_statements": {"company_id", "reporting_year", "statement_type"},
        "calculate_financial_ratio": {"company_id", "fiscal_year", "metric_name"},
    }[name]
    if not isinstance(arguments, dict) or set(arguments) != required:
        raise ToolArgumentsError("financial tool arguments are invalid")
    company = arguments["company_id"]
    if not isinstance(company, str) or not company.strip() or len(company) > 80:
        raise ToolArgumentsError("company_id is invalid")
    result = {"company_id": company.strip().casefold()}
    year_names = ["fiscal_years"] if name == "get_validated_measures" else ["reporting_year" if name == "explore_financial_statements" else "fiscal_year"]
    for key in year_names:
        values = arguments[key] if key == "fiscal_years" else [arguments[key]]
        if (not isinstance(values, list) or not values or len(values) > 5
                or any(isinstance(value, bool) or not isinstance(value, int)
                       or not 1900 <= value <= 2200 for value in values)):
            raise ToolArgumentsError("fiscal year selection is invalid")
        result[key] = sorted(set(values)) if key == "fiscal_years" else values[0]
    if name == "get_validated_measures":
        concepts = arguments["concepts"]
        if not isinstance(concepts, list) or not 1 <= len(concepts) <= 8:
            raise ToolArgumentsError("concept selection is invalid")
        try:
            result["concepts"] = list(dict.fromkeys(FinancialConcept(item) for item in concepts))
        except (ValueError, TypeError) as exc:
            raise ToolArgumentsError("concept selection is invalid") from exc
    elif name == "explore_financial_statements":
        try:
            result["statement_type"] = StatementType(arguments["statement_type"]).value
        except (ValueError, TypeError) as exc:
            raise ToolArgumentsError("statement type is invalid") from exc
    else:
        try:
            result["metric_name"] = MetricName(arguments["metric_name"])
        except (ValueError, TypeError) as exc:
            raise ToolArgumentsError("metric name is invalid") from exc
    return result


def _validated_period_arguments(arguments: Any) -> dict[str, Any]:
    if not isinstance(arguments, dict) or set(arguments) != {
        "company_id", "prior_year", "current_year", "concepts"
    }:
        raise ToolArgumentsError("period comparison arguments are invalid")
    company = arguments["company_id"]
    prior, current = arguments["prior_year"], arguments["current_year"]
    if (not isinstance(company, str) or not company.strip() or len(company) > 80
            or type(prior) is not int or type(current) is not int
            or not 1900 <= prior < current <= 2200):
        raise ToolArgumentsError("period comparison selection is invalid")
    concepts = arguments["concepts"]
    if not isinstance(concepts, list) or not 1 <= len(concepts) <= 4:
        raise ToolArgumentsError("period comparison concepts are invalid")
    try:
        parsed = list(dict.fromkeys(FinancialConcept(item) for item in concepts))
    except (ValueError, TypeError) as exc:
        raise ToolArgumentsError("period comparison concepts are invalid") from exc
    return {"company_id": company.strip().casefold(), "prior_year": prior,
            "current_year": current, "concepts": parsed}


def _validated_reconciliation_arguments(arguments: Any) -> dict[str, Any]:
    if not isinstance(arguments, dict) or set(arguments) != {
        "company_id", "reporting_year", "target_measure_id", "component_measure_ids"
    }:
        raise ToolArgumentsError("statement reconciliation arguments are invalid")
    company, year = arguments["company_id"], arguments["reporting_year"]
    target, components = arguments["target_measure_id"], arguments["component_measure_ids"]
    if (not isinstance(company, str) or not company.strip() or len(company) > 80
            or type(year) is not int or not 1900 <= year <= 2200
            or not isinstance(target, str) or not 1 <= len(target) <= 100
            or not isinstance(components, list) or not 2 <= len(components) <= 6
            or any(not isinstance(item, str) or not 1 <= len(item) <= 100
                   for item in components) or len(set([target, *components])) != 1 + len(components)):
        raise ToolArgumentsError("statement reconciliation selection is invalid")
    return {"company_id": company.strip().casefold(), "reporting_year": year,
            "target_measure_id": target, "component_measure_ids": components}


def _search_result_payload(result: Any, source_id: str) -> dict[str, Any]:
    return {
        "source_id": source_id,
        "chunk_id": result.chunk_id,
        "text": result.text,
        "company": result.company,
        "reporting_year": result.reporting_year,
        "source_filename": result.source_filename,
        "page_numbers": result.page_numbers,
        "section_path": result.section_path,
        "content_type": result.content_type,
        "similarity_score": result.score,
    }


def _attach_financial_sources(payload: dict[str, Any], name: str,
                              source_id_start: int) -> list[AnswerSource]:
    """Assign labels to exact stored evidence and expose matching API sources."""
    if source_id_start < 1:
        raise ValueError("source_id_start must be positive")
    sources: list[AnswerSource] = []
    evidence_by_id: dict[str, str | None] = {}
    labels: dict[tuple[Any, ...], str] = {}

    def add(evidence: dict[str, Any], company: str, year: int,
            content_type: str, statement_type: str | None = None) -> str | None:
        if not evidence.get("chunk_id") or not evidence.get("page_numbers"):
            return None
        key = (evidence["chunk_id"], evidence["source_filename"],
               tuple(evidence["page_numbers"]), evidence.get("evidence_text"))
        if key not in labels:
            source_id = f"S{source_id_start + len(sources)}"
            labels[key] = source_id
            evidence_by_id[source_id] = evidence.get("evidence_text")
            sources.append(AnswerSource(
                source_id=source_id, chunk_id=evidence["chunk_id"], company=company,
                reporting_year=year, document_type="Financial report",
                source_filename=evidence["source_filename"],
                page_numbers=evidence["page_numbers"],
                section_path=evidence.get("section_path", []),
                content_type=content_type, similarity_score=1.0,
                statement_type=statement_type,
                evidence_text=evidence.get("evidence_text"),
            ))
        return labels[key]

    if name == "get_validated_measures":
        for item in payload["measures"]:
            fact = item["fact"]
            if fact:
                fact["source_ids"] = [label for evidence in fact.pop("provenance")
                                      if (label := add(evidence, fact["company"],
                                                       fact["fiscal_year"], "verified_financial_fact"))]
    elif name == "calculate_financial_ratio":
        payload["source_ids"] = [label for evidence in payload.pop("provenance")
                                 if (label := add(evidence, payload["company_id"],
                                                  payload["fiscal_year"], "verified_financial_fact"))]
    elif name == "compare_financial_periods":
        for change in payload["changes"]:
            for side in ("prior", "current"):
                fact = change[side]
                if fact:
                    fact["source_ids"] = [label for evidence in fact.pop("provenance")
                                          if (label := add(evidence, fact["company"],
                                                           fact["fiscal_year"],
                                                           "verified_financial_fact"))]
            change["source_ids"] = list(dict.fromkeys(
                label for side in ("prior", "current") if change[side]
                for label in change[side]["source_ids"]))
    elif name == "reconcile_statement_rows":
        for row in [payload.get("target"), *payload.get("components", [])]:
            if not row:
                continue
            row["source_ids"] = []
            for value in row["values"]:
                evidence = value.pop("evidence")
                value["source_id"] = add(evidence, payload["company_id"],
                                          value["fiscal_year"], "statement_row",
                                          "consolidated_income_statement")
                if value["source_id"]:
                    row["source_ids"].append(value["source_id"])
    elif name == "explore_financial_statements":
        for statement in payload["statements"]:
            for row in statement["rows"]:
                for value in row["values"]:
                    evidence = value.pop("evidence")
                    value["source_id"] = (add(evidence, payload["company_id"],
                                              payload["reporting_year"], "statement_row",
                                              payload["statement_type"])
                                          if evidence else None)
    payload["sources"] = [{**source.model_dump(mode="json"),
                           "evidence_text": evidence_by_id[source.source_id]}
                          for source in sources]
    return sources


def execute_tool_call(
    name: str,
    arguments_json: str,
    *,
    provider: Any | None = None,
    store: Any | None = None,
    source_id_start: int = 1,
    report_manager: Any | None = None,
    selection_context: str | None = None,
    report_model: str | None = None,
    report_reasoning_effort: str | None = None,
) -> ToolExecutionResult:
    """Execute one explicitly registered tool and return its bounded result."""
    handler = TOOL_HANDLERS.get(name)
    if handler is None:
        raise UnknownToolError("The requested tool is not registered")

    try:
        arguments = json.loads(arguments_json)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ToolArgumentsError("Tool arguments are not valid JSON") from exc

    if name == "generate_financial_report":
        if not isinstance(arguments, dict):
            raise ToolArgumentsError("Tool arguments must be a JSON object")
        output, job = handler(arguments, report_manager, selection_context,
                              report_model=report_model,
                              report_reasoning_effort=report_reasoning_effort)
        return ToolExecutionResult(output=json.dumps(output, separators=(",", ":")),
                                   sources=[], report_job=job)

    if name == "search_reports":
        if source_id_start < 1:
            raise ValueError("source_id_start must be positive")
        validated_search = _validated_search_arguments(arguments)
        results = handler(
            **validated_search,
            provider=provider,
            store=store,
        )
        payloads = [
            _search_result_payload(result, f"S{index}")
            for index, result in enumerate(results, start=source_id_start)
        ]
        sources = [
            AnswerSource(
                source_id=payload["source_id"],
                chunk_id=result.chunk_id,
                company=result.company,
                reporting_year=result.reporting_year,
                document_type=result.document_type,
                source_filename=result.source_filename,
                page_numbers=result.page_numbers,
                section_path=result.section_path,
                content_type=result.content_type,
                similarity_score=result.score,
                evidence_text=result.text,
            )
            for payload, result in zip(payloads, results)
        ]
        return ToolExecutionResult(
            output=json.dumps(
                {"sources": payloads},
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            sources=sources,
        )

    if name in {"analyze_financials", "compare_financials"}:
        if source_id_start < 1:
            raise ValueError("source_id_start must be positive")
        request = _validated_analysis_arguments(arguments)
        try:
            analysis = handler(
                request,
                source_id_start=source_id_start,
                provider=provider,
                store=store,
            )
        except AnalysisSelectionError as exc:
            raise ToolArgumentsError("analyze_financials selection is invalid") from exc
        return ToolExecutionResult(
            output=json.dumps(
                analysis.payload,
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            sources=analysis.sources,
        )

    if name in {"get_validated_measures", "explore_financial_statements",
                "calculate_financial_ratio", "compare_financial_periods",
                "reconcile_statement_rows"}:
        validated = (_validated_period_arguments(arguments)
                     if name == "compare_financial_periods" else
                     _validated_reconciliation_arguments(arguments)
                     if name == "reconcile_statement_rows" else
                     _validated_financial_arguments(name, arguments))
        payload = handler(**validated)
        sources = _attach_financial_sources(payload, name, source_id_start)
        return ToolExecutionResult(
            output=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            sources=sources,
        )

    raise UnknownToolError("The requested tool is not registered")
