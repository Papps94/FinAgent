"""Conservative, deterministic report observations from the Analysis contract.

This module does not calculate new ratios or resolve facts. It only describes
available observations and metrics already accepted by the Analysis service.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.analysis_models import AnalysisResponse, CalculatedMetric, FinancialObservation
from app.financial_facts import DataStatus
from app.financial_report_models import ReportRequest


SECTION_ORDER = (
    "performance", "profitability", "balance_sheet", "cash_flow", "ratios", "conclusion",
)


@dataclass(frozen=True)
class ReportFinding:
    text: str
    source_ids: tuple[str, ...] = ()


def _observation(analysis: AnalysisResponse, company: str, year: int,
                 concept: str) -> FinancialObservation | None:
    return next((item for item in analysis.observations
                 if item.company_id == company and item.fiscal_year == year
                 and item.concept.value == concept and item.status == DataStatus.AVAILABLE
                 and item.value is not None and item.source_ids), None)


def _metric(analysis: AnalysisResponse, company: str, year: int,
            name: str) -> CalculatedMetric | None:
    return next((item for item in analysis.calculated_metrics
                 if item.company_id == company and item.fiscal_year == year
                 and item.metric_name.value == name and item.status == DataStatus.AVAILABLE
                 and item.value is not None and item.source_ids), None)


def _amount(item: FinancialObservation) -> str:
    return f"{item.value:,} {item.currency or 'currency unspecified'} ({item.scale.value if item.scale else 'unit'})"


def _ratio(item: CalculatedMetric) -> str:
    value = f"{item.value:,.2f}"
    return f"{value}%" if item.unit == "percent" else f"{value} {item.unit}"


def build_report_findings(request: ReportRequest, analysis: AnalysisResponse
                          ) -> dict[str, list[ReportFinding]]:
    """Produce section-specific statements; no value or citation is inferred."""
    sections: dict[str, list[ReportFinding]] = {name: [] for name in SECTION_ORDER}
    for company in request.company_ids:
        for year in request.fiscal_years:
            label = next((item.company for item in analysis.observations
                          if item.company_id == company and item.fiscal_year == year), company.title())
            revenue = _observation(analysis, company, year, "revenue")
            profit = _observation(analysis, company, year, "operating_profit")
            income = _observation(analysis, company, year, "net_income")
            assets = _observation(analysis, company, year, "total_assets")
            equity = _observation(analysis, company, year, "total_equity")
            current_assets = _observation(analysis, company, year, "current_assets")
            current_liabilities = _observation(analysis, company, year, "current_liabilities")
            cash = _observation(analysis, company, year, "operating_cash_flow")
            operating_margin = _metric(analysis, company, year, "operating_margin")
            net_margin = _metric(analysis, company, year, "net_margin")
            current_ratio = _metric(analysis, company, year, "current_ratio")
            cash_margin = _metric(analysis, company, year, "operating_cash_flow_margin")
            growth = _metric(analysis, company, year, "revenue_growth")
            prior = _observation(analysis, company, year - 1, "revenue")

            if revenue:
                sections["performance"].append(ReportFinding(
                    f"{label} FY{year} reported revenue of {_amount(revenue)}.", tuple(revenue.source_ids)))
            if growth and revenue and prior and prior.currency == revenue.currency and prior.scale == revenue.scale:
                sections["performance"].append(ReportFinding(
                    f"Revenue growth was {_ratio(growth)} against FY{year - 1} revenue of "
                    f"{_amount(prior)} and FY{year} revenue of {_amount(revenue)}; "
                    "the rate is the existing deterministic Analysis result.",
                    tuple(dict.fromkeys([*growth.source_ids, *prior.source_ids, *revenue.source_ids]))))
            elif growth and len(request.fiscal_years) == 1:
                sections["performance"].append(ReportFinding(
                    f"A FY{year} revenue-growth calculation exists, but its prior-year "
                    "underlying observation is not in this report selection; no trend conclusion is presented."))
            if profit:
                sections["profitability"].append(ReportFinding(
                    f"{label} FY{year} reported operating profit of {_amount(profit)}.", tuple(profit.source_ids)))
            if income:
                sections["profitability"].append(ReportFinding(
                    f"Net income attributable to owners was {_amount(income)}.", tuple(income.source_ids)))
            for metric in (operating_margin, net_margin):
                if metric:
                    sections["profitability"].append(ReportFinding(
                        f"{metric.label} was {_ratio(metric)} on validated, compatible inputs.",
                        tuple(metric.source_ids)))
            if assets and equity:
                sections["balance_sheet"].append(ReportFinding(
                    f"{label} FY{year} reported total assets of {_amount(assets)} and "
                    f"total equity of {_amount(equity)}. These are reported balances, not a derived leverage ratio.",
                    tuple(dict.fromkeys([*assets.source_ids, *equity.source_ids]))))
            if (current_assets and current_liabilities and current_ratio
                    and current_assets.normalized_value is not None
                    and current_liabilities.normalized_value is not None):
                relation = "exceeded" if current_assets.normalized_value > current_liabilities.normalized_value else "did not exceed"
                sections["balance_sheet"].append(ReportFinding(
                    f"Current assets of {_amount(current_assets)} {relation} current liabilities of "
                    f"{_amount(current_liabilities)}; the validated current ratio was {_ratio(current_ratio)}.",
                    tuple(dict.fromkeys([*current_assets.source_ids, *current_liabilities.source_ids,
                                          *current_ratio.source_ids]))))
            if cash:
                sections["cash_flow"].append(ReportFinding(
                    f"{label} FY{year} reported operating cash flow of {_amount(cash)}.", tuple(cash.source_ids)))
            if cash_margin:
                sections["cash_flow"].append(ReportFinding(
                    f"Operating cash flow margin was {_ratio(cash_margin)} on validated inputs.",
                    tuple(cash_margin.source_ids)))
            if operating_margin and current_ratio and cash_margin:
                liquidity = ("current assets exceeded current liabilities"
                             if current_ratio.value >= 1 else
                             "current assets did not cover current liabilities")
                sections["conclusion"].append(ReportFinding(
                    f"For {label} FY{year}, validated operating margin of {_ratio(operating_margin)} "
                    f"and cash-flow margin of {_ratio(cash_margin)} accompany a current ratio of "
                    f"{_ratio(current_ratio)}; {liquidity}. This combines profitability, "
                    "cash generation and near-term balance-sheet coverage without inferring a cause.",
                    tuple(dict.fromkeys([*operating_margin.source_ids, *cash_margin.source_ids,
                                          *current_ratio.source_ids]))))

    requested = [item for item in [*analysis.observations, *analysis.calculated_metrics]
                 if item.fiscal_year in request.fiscal_years and item.company_id in request.company_ids]
    available = sum(item.status == DataStatus.AVAILABLE for item in requested)
    unavailable = len(requested) - available
    if unavailable:
        sections["conclusion"].append(ReportFinding(
            f"{unavailable} requested observations or metrics remain unavailable or require review; "
            "they are excluded from the financial assessment."))
    if any(item.fiscal_year in request.fiscal_years and item.status != DataStatus.AVAILABLE
           for item in analysis.comparisons):
        sections["conclusion"].append(ReportFinding(
            "At least one cross-company comparison failed the existing comparability checks; "
            "its values are shown separately and no ranking is inferred."))
    if not any(sections[name] for name in SECTION_ORDER[:-1]):
        sections["conclusion"].append(ReportFinding(
            "The selected validated dataset is insufficient for a substantive financial assessment."))
    return sections
