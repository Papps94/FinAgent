"""Reader-facing report selections from validated Analysis output only.

This module chooses what to show; it never resolves facts or calculates ratios.
Value comparisons are made only between compatible available observations.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from app.analysis_models import AnalysisResponse, CalculatedMetric, FinancialObservation
from app.financial_facts import DataStatus
from app.financial_report_models import ReportRequest


@dataclass(frozen=True)
class ResearchInsight:
    title: str
    text: str
    source_ids: tuple[str, ...]
    section: str
    priority: int = 0
    numeric_claims: tuple[str, ...] = ()
    cover_text: str | None = None


@dataclass(frozen=True)
class EarningsDivergence:
    company: str
    prior_year: int
    year: int
    prior_income: FinancialObservation
    current_income: FinancialObservation
    prior_margin: CalculatedMetric | None
    current_margin: CalculatedMetric | None
    source_ids: tuple[str, ...]


def observation(analysis: AnalysisResponse, company_id: str, year: int,
                concept: str) -> FinancialObservation | None:
    return next((item for item in analysis.observations
                 if item.company_id == company_id and item.fiscal_year == year
                 and item.concept.value == concept and item.status == DataStatus.AVAILABLE
                 and item.value is not None and item.source_ids), None)


def metric(analysis: AnalysisResponse, company_id: str, year: int,
           name: str) -> CalculatedMetric | None:
    return next((item for item in analysis.calculated_metrics
                 if item.company_id == company_id and item.fiscal_year == year
                 and item.metric_name.value == name and item.status == DataStatus.AVAILABLE
                 and item.value is not None and item.source_ids), None)


def company_name(analysis: AnalysisResponse, company_id: str) -> str:
    return next((item.company for item in analysis.observations
                 if item.company_id == company_id), company_id.title())


def comparable(analysis: AnalysisResponse, year: int, measure: str) -> bool:
    """Trust the existing Analysis cross-company comparability decision."""
    return any(item.fiscal_year == year and item.measure.value == measure
               and item.status == DataStatus.AVAILABLE for item in analysis.comparisons)


def compatible_periods(left: FinancialObservation, right: FinancialObservation) -> bool:
    """Conservative comparison across years within one issuer."""
    return (left.company_id == right.company_id
            and left.concept == right.concept
            and left.currency == right.currency and left.scale == right.scale
            and left.accounting_basis == right.accounting_basis
            and left.consolidation_scope == right.consolidation_scope
            and left.attribution_scope == right.attribution_scope
            and left.fiscal_period is not None and right.fiscal_period is not None
            and left.fiscal_period.period_type == right.fiscal_period.period_type)


def source_ids(*items: FinancialObservation | CalculatedMetric) -> tuple[str, ...]:
    return tuple(dict.fromkeys(ref for item in items for ref in item.source_ids))


def compatible_metrics(left: CalculatedMetric, right: CalculatedMetric) -> bool:
    return (left.company_id == right.company_id
            and left.metric_name == right.metric_name
            and left.accounting_basis == right.accounting_basis
            and left.consolidation_scope == right.consolidation_scope
            and left.unit == right.unit and left.formula_version == right.formula_version
            and bool(left.source_ids) and bool(right.source_ids))


def displayed_percentage(item: CalculatedMetric) -> Decimal:
    """Use the same two-decimal display precision throughout charts and prose."""
    assert item.value is not None
    return item.value.quantize(Decimal("0.01"))


def percentage_point_change(current: CalculatedMetric,
                            prior: CalculatedMetric) -> Decimal | None:
    if not compatible_metrics(current, prior) or current.unit != "percent":
        return None
    return displayed_percentage(current) - displayed_percentage(prior)


def earnings_divergences(request: ReportRequest, analysis: AnalysisResponse
                         ) -> list[EarningsDivergence]:
    """Find sign reversals; a margin contrast is attached only when compatible."""
    found: list[EarningsDivergence] = []
    selected = set(request.fiscal_years)
    for company_id in request.company_ids:
        for year in sorted(selected):
            if year - 1 not in selected:
                continue
            prior = observation(analysis, company_id, year - 1, "net_income")
            current = observation(analysis, company_id, year, "net_income")
            if not (prior and current and compatible_periods(prior, current)
                    and prior.value < 0 < current.value):
                continue
            prior_margin = metric(analysis, company_id, year - 1, "operating_margin")
            current_margin = metric(analysis, company_id, year, "operating_margin")
            if not (prior_margin and current_margin
                    and compatible_metrics(prior_margin, current_margin)):
                prior_margin = current_margin = None
            refs = source_ids(prior, current, *(
                (prior_margin, current_margin) if prior_margin and current_margin else ()))
            found.append(EarningsDivergence(
                current.company, year - 1, year, prior, current,
                prior_margin, current_margin, refs))
    return found


def _direction(current: Decimal, prior: Decimal) -> str:
    return "increased" if current > prior else "declined" if current < prior else "was unchanged"


def build_research_insights(request: ReportRequest, analysis: AnalysisResponse
                            ) -> list[ResearchInsight]:
    """Detect meaningful movements without attributing a cause or deriving a metric."""
    insights: list[ResearchInsight] = []
    selected = set(request.fiscal_years)
    divergences = earnings_divergences(request, analysis)
    for item in divergences:
        prior_scale = item.prior_income.scale.value if item.prior_income.scale else "units"
        current_scale = item.current_income.scale.value if item.current_income.scale else "units"
        text = (f"{item.company} net income attributable to owners moved from "
                f"{item.prior_income.value:,.0f} {item.prior_income.currency} "
                f"{prior_scale} in FY{item.prior_year} to "
                f"{item.current_income.value:,.0f} {item.current_income.currency} "
                f"{current_scale} in FY{item.year}, an arithmetic change of "
                f"{item.current_income.value - item.prior_income.value:+,} "
                f"{item.current_income.currency} {current_scale}.")
        claims: tuple[str, ...] = (f"{item.current_income.value - item.prior_income.value:+,}",)
        if item.prior_margin and item.current_margin:
            delta = percentage_point_change(item.current_margin, item.prior_margin)
            assert delta is not None
            direction = "declined" if delta < 0 else "increased" if delta > 0 else "was unchanged"
            text += (f" Its operating margin {direction} from "
                     f"{displayed_percentage(item.prior_margin):.2f}% to "
                     f"{displayed_percentage(item.current_margin):.2f}% "
                     f"({abs(delta):.2f} percentage points).")
            claims += (f"{abs(delta):.2f}", f"{delta:+.2f}")
        text += " The validated figures establish a divergence, not its cause."
        insights.append(ResearchInsight(
            "Earnings swing requires explanation", text, item.source_ids,
            "profitability", 100, claims,
            f"{item.company} moved from a loss to a profit while operating margin "
            "declined; the cause remains unverified." if item.prior_margin and
            item.current_margin and item.current_margin.value < item.prior_margin.value else
            f"{item.company} moved from a loss to a profit; the cause remains unverified."))
    for company_id in request.company_ids:
        name = company_name(analysis, company_id)
        for year in sorted(selected):
            prior_year = year - 1
            if prior_year not in selected and len(selected) > 1:
                continue
            revenue = observation(analysis, company_id, year, "revenue")
            prior_revenue = observation(analysis, company_id, prior_year, "revenue")
            growth = metric(analysis, company_id, year, "revenue_growth")
            if revenue and prior_revenue and growth and compatible_periods(revenue, prior_revenue):
                insights.append(ResearchInsight(
                    "Revenue momentum",
                    f"{name} revenue {_direction(revenue.value, prior_revenue.value)} from "
                    f"{prior_revenue.value:,.0f} to {revenue.value:,.0f} "
                    f"{revenue.currency} {revenue.scale.value if revenue.scale else 'units'} "
                    f"between FY{prior_year} "
                    f"and FY{year}; validated growth was {displayed_percentage(growth):.2f}%.",
                    source_ids(revenue, prior_revenue, growth), "performance", 55))
            if prior_year not in selected:
                continue
            for concept, title, section in (
                ("operating_profit", "Operating-profit movement", "profitability"),
                ("net_income", "Owners-attributable earnings movement", "profitability"),
            ):
                current_fact = observation(analysis, company_id, year, concept)
                prior_fact = observation(analysis, company_id, prior_year, concept)
                if (current_fact and prior_fact
                        and compatible_periods(current_fact, prior_fact)):
                    change = current_fact.value - prior_fact.value
                    insights.append(ResearchInsight(
                        title,
                        f"{name} {concept.replace('_', ' ')} moved from "
                        f"{prior_fact.value:,} in FY{prior_year} to "
                        f"{current_fact.value:,} in FY{year}, a change of "
                        f"{change:+,} {current_fact.currency} "
                        f"{current_fact.scale.value if current_fact.scale else 'units'}. "
                        "This is an arithmetic movement, not an explanation of its drivers.",
                        source_ids(prior_fact, current_fact), section,
                        72 if concept == "net_income" else 58, (f"{change:+,}",)))
            current_margin = metric(analysis, company_id, year, "operating_margin")
            prior_margin = metric(analysis, company_id, prior_year, "operating_margin")
            delta = (percentage_point_change(current_margin, prior_margin)
                     if current_margin and prior_margin else None)
            if delta is not None:
                insights.append(ResearchInsight(
                    "Operating profitability",
                    f"{name}'s validated operating margin {_direction(delta, Decimal(0))} "
                    f"from {displayed_percentage(prior_margin):.2f}% in FY{prior_year} "
                    f"to {displayed_percentage(current_margin):.2f}% in FY{year}, "
                    f"a change of {abs(delta):.2f} percentage points. "
                    "This direction alone does not establish a cause.",
                    source_ids(current_margin, prior_margin), "profitability",
                    65 if delta < 0 else 45,
                    (f"{abs(delta):.2f}", f"{delta:+.2f}")))
            current_cash = observation(analysis, company_id, year, "operating_cash_flow")
            prior_cash = observation(analysis, company_id, prior_year, "operating_cash_flow")
            if current_cash and prior_cash and compatible_periods(current_cash, prior_cash):
                current_cash_margin = metric(analysis, company_id, year,
                                             "operating_cash_flow_margin")
                prior_cash_margin = metric(analysis, company_id, prior_year,
                                           "operating_cash_flow_margin")
                cash_delta = (percentage_point_change(current_cash_margin, prior_cash_margin)
                              if current_cash_margin and prior_cash_margin else None)
                text = (f"{name} operating cash flow {_direction(current_cash.value, prior_cash.value)} "
                        f"from {prior_cash.value:,.0f} to {current_cash.value:,.0f} "
                        f"{current_cash.currency} "
                        f"{current_cash.scale.value if current_cash.scale else 'units'} "
                        f"between FY{prior_year} and FY{year}, a change of "
                        f"{current_cash.value - prior_cash.value:+,} "
                        f"{current_cash.currency} {current_cash.scale.value if current_cash.scale else 'units'}.")
                refs = source_ids(current_cash, prior_cash)
                if cash_delta is not None:
                    text += (f" Its cash-flow margin moved from "
                             f"{displayed_percentage(prior_cash_margin):.2f}% to "
                             f"{displayed_percentage(current_cash_margin):.2f}%, "
                             f"a change of {cash_delta:+.2f} percentage points.")
                    refs = source_ids(current_cash, prior_cash, current_cash_margin,
                                      prior_cash_margin)
                insights.append(ResearchInsight(
                    "Cash generation", text, refs, "cash_flow", 50,
                    (f"{current_cash.value - prior_cash.value:+,}",
                     *((f"{cash_delta:+.2f}",) if cash_delta is not None else ()))))
    latest = max(request.fiscal_years)
    for company_id in request.company_ids:
        current_ratio = metric(analysis, company_id, latest, "current_ratio")
        if current_ratio and current_ratio.value < 1:
            insights.append(ResearchInsight(
                "Liquidity watch",
                f"{current_ratio.company}'s FY{latest} current ratio was "
                f"{displayed_percentage(current_ratio):.2f}x, below the 1x coverage "
                "reference. This warrants working-capital review, not a conclusion "
                "about solvency.", source_ids(current_ratio), "balance_sheet", 78,
                ("1",)))
    if len(request.company_ids) == 2:
        left, right = request.company_ids
        for measure, label, section in (
            ("revenue_growth", "revenue growth", "performance"),
            ("operating_margin", "operating margin", "profitability"),
            ("operating_cash_flow_margin", "operating cash-flow margin", "cash_flow"),
        ):
            first, second = metric(analysis, left, latest, measure), metric(analysis, right, latest, measure)
            if (first and second and comparable(analysis, latest, measure)
                    and first.unit == second.unit == "percent"):
                leader = first if first.value > second.value else second
                if first.value != second.value:
                    gap = abs(displayed_percentage(first) - displayed_percentage(second))
                    insights.append(ResearchInsight(
                        "Comparable company difference",
                        f"{leader.company} reported higher validated {label} in FY{latest}: "
                        f"{displayed_percentage(leader):.2f}% versus "
                        f"{displayed_percentage(second if leader is first else first):.2f}%, "
                        f"a {gap:.2f} percentage-point gap. "
                        "The difference is an observed outcome, not an explanation of drivers.",
                        source_ids(first, second), section,
                        85 if measure == "revenue_growth" else 58,
                        (f"{gap:.2f}",),
                        f"{leader.company} led validated {label} by {gap:.2f} "
                        f"percentage points in FY{latest}."))
    return sorted(insights, key=lambda item: -item.priority)
