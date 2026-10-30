"""Bounded, read-only selection followed by the existing report job submission."""

from __future__ import annotations

import re
from typing import Any, TYPE_CHECKING

from pydantic import ValidationError

from app.analysis_service import analysis_options
from app.financial_report_models import ReportJob, ReportRequest

if TYPE_CHECKING:
    from app.financial_report_jobs import ReportManager


def queue_chat_report(arguments: dict[str, Any], manager: ReportManager | None,
                      selection_context: str | None = None,
                      report_model: str | None = None,
                      report_reasoning_effort: str | None = None) -> tuple[dict[str, Any], ReportJob | None]:
    """Never infer missing selections or bypass the report engine's validation."""
    if set(arguments) != {"company_ids", "fiscal_years", "report_type", "focus_areas"}:
        return {"ok": False, "error": "invalid_selection"}, None
    companies = arguments["company_ids"]
    years = arguments["fiscal_years"]
    focus = arguments["focus_areas"]
    report_type = arguments["report_type"]
    if not isinstance(companies, list) or not isinstance(years, list) or not isinstance(focus, list):
        return {"ok": False, "error": "invalid_selection"}, None
    if not companies or not years:
        return {"ok": False, "error": "clarification_required",
                "missing": [key for key, value in (("companies", companies), ("years", years),
                            ) if not value]}, None
    if any(not isinstance(company, str) for company in companies):
        return {"ok": False, "error": "invalid_selection"}, None
    available = analysis_options().companies
    names = {item.name.casefold(): item.company_id for item in available}
    normalized_companies = [names.get(company.strip().casefold(), company.strip().casefold())
                            for company in companies]
    if report_type is None:
        report_type = "single_company" if len(set(normalized_companies)) == 1 else "company_comparison"
    try:
        request = ReportRequest.model_validate({"company_ids": normalized_companies, "fiscal_years": years,
                                                 "report_type": report_type, "focus_areas": focus})
    except ValidationError:
        return {"ok": False, "error": "invalid_selection"}, None
    options = {item.company_id: set(item.fiscal_years) for item in available}
    if any(company not in options for company in request.company_ids):
        return {"ok": False, "error": "unavailable_company"}, None
    if any(not (set(request.fiscal_years) & options[company]) for company in request.company_ids):
        return {"ok": False, "error": "unavailable_year"}, None
    if selection_context is not None:
        # A valid issuer/year in storage is not evidence that the user selected
        # it. Reject a model-supplied selection absent from bounded chat text.
        context = selection_context.casefold()
        names_by_id = {item.company_id: item.name.casefold() for item in available}
        unsupported_companies = [company for company in request.company_ids if not any(
            re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", context)
            for alias in (company, names_by_id[company]))]
        unsupported_years = [year for year in request.fiscal_years if not
                             re.search(r"(?<!\d)" + str(year) + r"(?!\d)", context)]
        if unsupported_companies or unsupported_years:
            return {"ok": False, "error": "clarification_required",
                    "missing": (["companies"] if unsupported_companies else []) +
                    (["years"] if unsupported_years else [])}, None
    if manager is None:
        return {"ok": False, "error": "report_service_unavailable"}, None
    from app.financial_report_jobs import ReportConfigurationError, ReportQueueFullError
    try:
        submit_kwargs = {"model": report_model}
        if report_reasoning_effort is not None:
            submit_kwargs["reasoning_effort"] = report_reasoning_effort
        job = manager.submit(request, **submit_kwargs)
    except ReportQueueFullError:
        return {"ok": False, "error": "report_queue_full"}, None
    except ReportConfigurationError:
        return {"ok": False, "error": "report_model_settings_unavailable"}, None
    return {"ok": True, "report_id": job.report_id, "status": job.status.value,
            "report_type": request.report_type.value, "company_ids": request.company_ids,
            "fiscal_years": request.fiscal_years, "focus_areas": request.focus_areas,
            "commentary_source": job.commentary_source,
            "model_requested": job.model_requested,
            "reasoning_effort_requested": job.reasoning_effort_requested}, job
