"""Data-bound editorial components for GPT-directed financial reports.

The director chooses a sequence of catalog IDs. Only this module supplies the
numbers and creates ReportLab objects, using the existing visual identity.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

from reportlab.lib import colors
from reportlab.platypus import (CondPageBreak, HRFlowable, KeepTogether, LongTable,
                               PageBreak, SimpleDocTemplate, Spacer, TableStyle)

from app.analysis_models import AnalysisResponse, CalculatedMetric, FinancialObservation
from app.financial_facts import DataStatus, FinancialScale
from app.financial_report_charts import (
    cash_flow_columns, comparison_bars, liquidity_benchmark,
    paired_metric_trends, paired_margin_slope, reconciled_waterfall,
    signed_comparison_bars,
)
from app.financial_report_models import ReportRequest, ReportType
from app.financial_report_presentation import (
    comparable, company_name, compatible_metrics, compatible_periods,
)
from app.financial_report_editorial import (
    CONTENT_W, PAGE_H, PAGE_W, MARGIN, RULE, _body_page, _cards, _cover,
    _heading, _p, _panel, _refs, _source_map, _styles,
)

if TYPE_CHECKING:
    from app.financial_report_director import DirectedPlan


def _available_items(request: ReportRequest, analysis: AnalysisResponse
                     ) -> dict[str, FinancialObservation | CalculatedMetric]:
    selected = set(request.fiscal_years)
    items: dict[str, FinancialObservation | CalculatedMetric] = {}
    for item in analysis.observations:
        if (item.company_id in request.company_ids and item.fiscal_year in selected
                and item.status == DataStatus.AVAILABLE and item.value is not None
                and item.source_ids):
            items[item.observation_id] = item
    for item in analysis.calculated_metrics:
        if (item.company_id in request.company_ids and item.fiscal_year in selected
                and item.status == DataStatus.AVAILABLE and item.value is not None
                and item.source_ids):
            items[item.metric_id] = item
    return items


def _display(item: FinancialObservation | CalculatedMetric) -> str:
    assert item.value is not None
    if isinstance(item, FinancialObservation):
        if item.currency == "EUR" and item.scale == FinancialScale.MILLION:
            return f"EUR {item.value / Decimal(1000):,.2f}bn"
        return f"{item.value:,.2f} {item.currency or 'currency unknown'} " + (
            item.scale.value if item.scale else "units")
    if item.unit == "percent":
        return f"{item.value:,.2f}%"
    if item.unit == "ratio":
        return f"{item.value:,.2f}x"
    return f"{item.value:,.2f} {item.unit}"


def _label(item: FinancialObservation | CalculatedMetric) -> str:
    measure = item.concept.value if isinstance(item, FinancialObservation) else item.metric_name.value
    return f"{item.company} FY{item.fiscal_year} {measure.replace('_', ' ')}"


def build_data_catalog(request: ReportRequest, analysis: AnalysisResponse
                       ) -> dict[str, dict[str, Any]]:
    return {key: {"id": key, "label": _label(item), "display": _display(item),
                  "company": item.company_id, "year": item.fiscal_year,
                  "measure": (item.concept.value if isinstance(item, FinancialObservation)
                              else item.metric_name.value),
                  "source_ids": item.source_ids}
            for key, item in _available_items(request, analysis).items()}


def build_visual_catalog(request: ReportRequest, analysis: AnalysisResponse,
                         reconciliations: list[dict[str, Any]] | None = None
                         ) -> dict[str, dict[str, Any]]:
    """Offer meaningful, comparable series; never let GPT provide chart values."""
    items = _available_items(request, analysis)
    catalog: dict[str, dict[str, Any]] = {}
    groups: dict[tuple[str, str], list[FinancialObservation | CalculatedMetric]] = {}
    for item in items.values():
        name = item.concept.value if isinstance(item, FinancialObservation) else item.metric_name.value
        groups.setdefault((item.company_id, name), []).append(item)
    for (company, measure), series in groups.items():
        series.sort(key=lambda item: item.fiscal_year)
        if len(series) < 2 or len(series) > 5:
            continue
        first = series[0]
        if isinstance(first, FinancialObservation):
            compatible_units = len({(item.currency, item.scale, item.accounting_basis,
                                     item.consolidation_scope, item.attribution_scope,
                                     item.fiscal_period.period_type if item.fiscal_period else None)
                                    for item in series}) == 1
            unit = f"{first.currency or 'currency'} {first.scale.value if first.scale else 'units'}"
        else:
            compatible_units = len({(item.unit, item.accounting_basis,
                                     item.consolidation_scope, item.formula_version)
                                    for item in series}) == 1
            unit = first.unit
        if not compatible_units:
            continue
        visual_id = f"series:{company}:{measure}"
        catalog[visual_id] = {
            "id": visual_id, "title": f"{first.company} / {measure.replace('_', ' ')} trend",
            "description": "Selected-year trend; zero-centered when values change sign.",
            "unit": unit, "item_ids": [item.observation_id if isinstance(item, FinancialObservation)
                                        else item.metric_id for item in series],
            "source_ids": list(dict.fromkeys(ref for item in series for ref in item.source_ids)),
        }
        if (len(series) == 2 and isinstance(first, CalculatedMetric)
                and first.unit == "percent"):
            paired_id = f"paired:{company}:{measure}"
            catalog[paired_id] = {
                **catalog[visual_id], "id": paired_id,
                "title": f"{first.company} / {measure.replace('_', ' ')} change",
                "description": "Shows both years and a deterministic percentage-point difference.",
            }
    if len(request.fiscal_years) == 2:
        for company in request.company_ids:
            points = []
            for measure in ("operating_margin", "operating_cash_flow_margin"):
                pair = groups.get((company, measure), [])
                if (len(pair) != 2 or any(not isinstance(item, CalculatedMetric)
                                          or item.unit != "percent" or item.value < 0
                                          for item in pair)
                        or not compatible_metrics(pair[0], pair[1])):
                    break
                points.extend(pair)
            if len(points) == 4 and len({(item.accounting_basis,
                                          item.consolidation_scope) for item in points}) == 1:
                visual_id = f"paired_metrics:{company}"
                catalog[visual_id] = {
                    "id": visual_id, "title": f"{points[0].company} / operating and cash-flow margins",
                    "description": "Two distinct revenue-based margins on one percentage scale; "
                                   "the slopes represent observed change, not causation.",
                    "unit": "percent", "item_ids": [item.metric_id for item in points],
                    "source_ids": list(dict.fromkeys(ref for item in points for ref in item.source_ids)),
                }
    if len(request.company_ids) > 1:
        latest = max(request.fiscal_years)
        measures = {name for _, name in groups}
        for measure in measures:
            if not comparable(analysis, latest, measure):
                continue
            current = [next((item for item in groups.get((company, measure), [])
                             if item.fiscal_year == latest), None)
                       for company in request.company_ids]
            if any(item is None for item in current):
                continue
            ids = [item.observation_id if isinstance(item, FinancialObservation)
                   else item.metric_id for item in current]
            first = current[0]
            visual_id = f"comparison:{latest}:{measure}"
            catalog[visual_id] = {
                "id": visual_id, "title": f"FY{latest} / {measure.replace('_', ' ')} comparison",
                "description": "Cross-company values passed the existing comparability check.",
                "unit": (first.currency or "currency") + " " + (
                    first.scale.value if first.scale else "units")
                if isinstance(first, FinancialObservation) else first.unit,
                "item_ids": ids,
                "source_ids": list(dict.fromkeys(ref for item in current for ref in item.source_ids)),
            }
        # Multi-issuer, multi-year margins: one shared scale and deterministic
        # percentage-point deltas, only when every comparison is approved.
        for measure in ("operating_margin", "net_margin", "operating_cash_flow_margin"):
            if len(request.fiscal_years) != 2 or not all(
                    comparable(analysis, year, measure) for year in request.fiscal_years):
                continue
            series = [groups.get((company, measure), []) for company in request.company_ids]
            if any(len(points) != 2 or not all(isinstance(item, CalculatedMetric)
                                               and item.unit == "percent" and item.value >= 0
                                               for item in points)
                   or not compatible_metrics(points[0], points[1])
                   for points in series):
                continue
            ids = [item.metric_id for points in series for item in points]
            catalog[f"margin_trends:{measure}"] = {
                "id": f"margin_trends:{measure}",
                "title": f"Comparable {measure.replace('_', ' ')} / percentage-point change",
                "description": "Common-scale multi-company margin trends with deterministic pp changes.",
                "unit": "percent", "item_ids": ids,
                "source_ids": list(dict.fromkeys(ref for points in series
                                                  for item in points for ref in item.source_ids)),
            }
        if comparable(analysis, latest, "current_ratio"):
            current = [next((item for item in groups.get((company, "current_ratio"), [])
                             if item.fiscal_year == latest), None)
                       for company in request.company_ids]
            if all(isinstance(item, CalculatedMetric) and item.unit == "ratio"
                   for item in current):
                catalog[f"liquidity:{latest}"] = {
                    "id": f"liquidity:{latest}", "title": f"FY{latest} liquidity coverage",
                    "description": "Current ratios against a labeled 1x reference, not a solvency conclusion.",
                    "unit": "ratio", "item_ids": [item.metric_id for item in current],
                    "source_ids": list(dict.fromkeys(ref for item in current
                                                      for ref in item.source_ids)),
                }
        if all(comparable(analysis, year, "operating_cash_flow")
               for year in request.fiscal_years) and len(request.fiscal_years) >= 2:
            cash = [next((item for item in groups.get((company, "operating_cash_flow"), [])
                          if item.fiscal_year == year), None)
                    for company in request.company_ids for year in request.fiscal_years]
            if (all(isinstance(item, FinancialObservation) and item.value >= 0 for item in cash)
                    and all(compatible_periods(cash[index], cash[index + 1])
                            for start in range(0, len(cash), len(request.fiscal_years))
                            for index in range(start, start + len(request.fiscal_years) - 1))):
                catalog["cashflow:multi_year"] = {
                    "id": "cashflow:multi_year", "title": "Operating cash flow by issuer and year",
                    "description": "Common-zero columns for comparable reported cash flows.",
                    "unit": f"{cash[0].currency} {cash[0].scale.value}",
                    "item_ids": [item.observation_id for item in cash],
                    "source_ids": list(dict.fromkeys(ref for item in cash
                                                      for ref in item.source_ids)),
                }
    for index, bridge in enumerate(reconciliations or []):
        if bridge.get("status") != "reconciled" or bridge.get("company") not in request.company_ids:
            continue
        target = bridge.get("target") or {}
        components = bridge.get("components") or []
        if not 2 <= len(components) <= 5:
            continue
        try:
            values = target["values"]
            prior_year, current_year = (value["fiscal_year"] for value in values)
            if (prior_year not in request.fiscal_years or current_year not in request.fiscal_years
                    or any(Decimal(str(value)) != 0 for value in bridge["residuals"].values())):
                continue
            start = Decimal(str(values[0]["value"]))
            end = Decimal(str(values[1]["value"]))
            changes = [(row["label"], Decimal(str(row["change"]))) for row in components]
            if start + sum((change for _, change in changes), Decimal(0)) != end:
                continue
            refs = list(dict.fromkeys(ref for row in [target, *components]
                                      for ref in row["source_ids"]))
            if not refs or any(not row.get("source_ids") for row in [target, *components]):
                continue
            unit = f"{values[0]['currency']} {values[0]['scale']}"
        except (KeyError, TypeError, ValueError, ArithmeticError):
            continue
        visual_id = f"waterfall:{bridge['company']}:{current_year}:{index}"
        catalog[visual_id] = {
            "id": visual_id,
            "title": f"{bridge['company'].title()} / {target['label']} reconciliation",
            "description": "Exact validated statement-row accounting bridge; "
                           "not an economic or causal attribution.",
            "unit": unit, "item_ids": [], "source_ids": refs,
            "bridge": {"start": str(start), "end": str(end),
                       "changes": [(label, str(change)) for label, change in changes],
                       "prior_year": prior_year, "current_year": current_year},
        }
    return catalog


def _draw_visual(spec: dict[str, Any], items: dict[str, FinancialObservation | CalculatedMetric]):
    if spec["id"].startswith("waterfall:"):
        bridge = spec["bridge"]
        return reconciled_waterfall(
            Decimal(bridge["start"]),
            [(label, Decimal(value)) for label, value in bridge["changes"]],
            Decimal(bridge["end"]), prior_year=bridge["prior_year"],
            current_year=bridge["current_year"], title=spec["title"], unit=spec["unit"])
    values = [items[item_id] for item_id in spec["item_ids"]]
    if spec["id"].startswith("paired_metrics:"):
        return paired_margin_slope(
            [(f"{item.company} / {item.metric_name.value.replace('_', ' ')}",
              item.fiscal_year, values[index + 1].fiscal_year, item.value,
              values[index + 1].value)
             for index, item in enumerate(values) if index % 2 == 0],
            title=spec["title"])
    if spec["id"].startswith("margin_trends:"):
        rows = []
        for index in range(0, len(values), 2):
            first, second = values[index:index + 2]
            rows.append((first.company, first.fiscal_year, second.fiscal_year,
                         first.value.quantize(Decimal("0.01")),
                         second.value.quantize(Decimal("0.01"))))
        return paired_metric_trends(rows, title=spec["title"])
    if spec["id"].startswith("liquidity:"):
        return liquidity_benchmark([(item.company, item.value) for item in values],
                                   year=values[0].fiscal_year)
    if spec["id"] == "cashflow:multi_year":
        names = list(dict.fromkeys(item.company_id for item in values))
        return cash_flow_columns(
            [(item.company, item.fiscal_year, item.value,
              names.index(item.company_id)) for item in values],
            title=spec["title"], unit=spec["unit"])
    if spec["id"].startswith("paired:"):
        first, second = values
        return paired_metric_trends(
            [(first.company, first.fiscal_year, second.fiscal_year,
              first.value.quantize(Decimal("0.01")),
              second.value.quantize(Decimal("0.01")))],
            title=spec["title"],
        )
    rows = [(f"{item.company} {item.fiscal_year}", item.value) for item in values]
    if any(value < 0 for _, value in rows):
        return signed_comparison_bars(rows, title=spec["title"], unit=spec["unit"])
    return comparison_bars(rows, title=spec["title"], unit=spec["unit"])


def _data_table(item_ids: list[str], catalog: dict[str, dict[str, Any]],
                styles: dict, analysis: AnalysisResponse) -> LongTable:
    """Compact long grids without splitting a wall of oversized KPI cards."""
    years = sorted({catalog[item_id]["year"] for item_id in item_ids})
    grouped: dict[tuple[str, str], dict[int, dict]] = {}
    for item_id in item_ids:
        item = catalog[item_id]
        grouped.setdefault((item["company"], item["measure"]), {})[item["year"]] = item
    companies = list(dict.fromkeys(catalog[item_id]["company"] for item_id in item_ids))
    measures = list(dict.fromkeys(catalog[item_id]["measure"] for item_id in item_ids))
    if (len(years) == 1 and 2 <= len(companies) <= 4 and len(measures) >= 2
            and all(all((company, measure) in grouped for company in companies)
                    and comparable(analysis, years[0], measure) for measure in measures)):
        rows = [[_p("VALIDATED MEASURE", styles["table_header"]),
                 *[_p(company.upper(), styles["table_header"]) for company in companies]]]
        for measure in measures:
            rows.append([_p(measure.replace("_", " ").title(), styles["table"]),
                         *[[_p(grouped[(company, measure)][years[0]]["display"], styles["table"]),
                            _p(_refs(grouped[(company, measure)][years[0]]["source_ids"]),
                               styles["source"])] for company in companies]])
        widths = [CONTENT_W * .36] + [CONTENT_W * .64 / len(companies)] * len(companies)
    else:
        paired = (len(years) == 2 and all(len(group) == 2 for group in grouped.values()))
        if paired:
            rows = [[_p("VALIDATED MEASURE", styles["table_header"]),
                     *[_p(f"FY{year}", styles["table_header"]) for year in years]]]
            for (company, measure), group in grouped.items():
                rows.append([
                    _p(f"{company.title()} / {measure.replace('_', ' ')}", styles["table"]),
                    *[[_p(group[year]["display"], styles["table"]),
                       _p(_refs(group[year]["source_ids"]), styles["source"])]
                      for year in years],
                ])
            widths = [CONTENT_W * .46, CONTENT_W * .27, CONTENT_W * .27]
        else:
            rows = [[_p("VALIDATED MEASURE", styles["table_header"]),
                     _p("VALUE / SOURCE", styles["table_header"])]]
            for item_id in item_ids:
                item = catalog[item_id]
                rows.append([_p(item["label"], styles["table"]),
                             [_p(item["display"], styles["table"]),
                              _p(_refs(item["source_ids"]), styles["source"])]])
            widths = [CONTENT_W * .56, CONTENT_W * .44]
    table = LongTable(rows, colWidths=widths,
                      repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0c2333")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.HexColor("#f1f5f6"), colors.white]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return table


def _opening_space(section, first, styles: dict,
                   visuals: dict[str, dict[str, Any]],
                   items: dict[str, FinancialObservation | CalculatedMetric]) -> int:
    """Reserve the rendered heading and its first content, not a character guess."""
    def height(value: str, style: str) -> float:
        return _p(value, styles[style]).wrap(CONTENT_W, PAGE_H)[1]
    heading = (11 + height("01 / Analysis", "eyebrow") + 8
               + height(section.title, "title") + 6
               + height(section.deck, "deck") + 9)
    if first.kind == "narrative":
        body = height(first.text, "body")
        if len(first.text) >= 550:
            body = min(body, styles["body"].leading * 3)
        opening = (height(first.label, "eyebrow") if first.label else 0) + body
        opening += height("Evidence " + _refs(first.source_ids), "small") + 12
    elif first.kind == "callout":
        opening = _panel(first.text, first.source_ids, styles, dark=True,
                         heading=first.label or "Key finding").wrap(CONTENT_W, PAGE_H)[1] + 12
    elif first.kind == "quote":
        opening = (height(first.label or "Document evidence", "eyebrow") + 5
                   + height(first.text, "body")
                   + height("Evidence " + _refs(first.source_ids), "small") + 9)
    elif first.kind == "visual" and first.visual_id in visuals:
        drawing = _draw_visual(visuals[first.visual_id], items)
        opening = (drawing.height if drawing is not None else 80) + 26
    else:
        opening = 105  # A readable table header and first rows, not a whole long grid.
    return int(heading + opening + 5)


def render_directed_report(path: Path, request: ReportRequest, analysis: AnalysisResponse,
                           plan: "DirectedPlan", research_sources: list[dict[str, Any]],
                           *, reconciliations: list[dict[str, Any]] | None = None,
                           generated_at: datetime | None = None) -> None:
    """Render GPT's validated composition with the existing ReportLab components."""
    path.parent.mkdir(parents=True, exist_ok=True)
    now = generated_at or datetime.now(UTC)
    styles = _styles()
    items = _available_items(request, analysis)
    data_catalog = build_data_catalog(request, analysis)
    visuals = build_visual_catalog(request, analysis, reconciliations)
    names = [company_name(analysis, company) for company in request.company_ids]
    document = SimpleDocTemplate(str(path), pagesize=(PAGE_W, PAGE_H),
                                 leftMargin=MARGIN, rightMargin=MARGIN,
                                 topMargin=62, bottomMargin=58,
                                 title="FinAgent Financial Research Report")
    story: list = [PageBreak()]
    used_sources = set(plan.headline_source_ids)
    for section_index, section in enumerate(plan.sections, 1):
        first = section.blocks[0]
        min_space = _opening_space(section, first, styles, visuals, items)
        _heading(story, f"{section_index:02d} / Analysis", section.title,
                 section.deck, styles, min_space=min_space)
        quoted_excerpts = {block.text for block in section.blocks if block.kind == "quote"}
        for block in section.blocks:
            used_sources.update(block.source_ids)
            if block.kind in {"narrative", "callout"}:
                if block.kind == "callout":
                    story.append(_panel(block.text, block.source_ids, styles,
                                        dark=True, heading=block.label or "Key finding"))
                else:
                    narrative = []
                    if block.label:
                        narrative.append(_p(block.label, styles["eyebrow"]))
                    narrative.extend([_p(block.text, styles["body"]),
                                      _p("Evidence  " + _refs(block.source_ids), styles["small"])])
                    story.append(KeepTogether(narrative) if len(block.text) < 550
                                 else narrative[0])
                    if len(block.text) >= 550:
                        story.extend(narrative[1:])
                if (block.evidence_quote and block.evidence_quote not in quoted_excerpts
                        and len(block.evidence_quote) >= 90
                        and block.evidence_quote.rstrip().endswith((".", "!", "?"))):
                    story.append(Spacer(1, 4))
                    story.append(_p("Supporting report excerpt: " + block.evidence_quote,
                                    styles["small"]))
                story.append(Spacer(1, 12))
            elif block.kind == "quote":
                story.append(KeepTogether([
                    _p(block.label or "Document evidence", styles["eyebrow"]),
                    Spacer(1, 5), _p(block.text, styles["body"]),
                    _p("Evidence  " + _refs(block.source_ids), styles["small"]),
                    Spacer(1, 9),
                ]))
            elif block.kind == "data_grid":
                cards = [(data_catalog[item_id]["label"],
                          data_catalog[item_id]["display"],
                          _refs(data_catalog[item_id]["source_ids"]))
                         for item_id in block.item_ids]
                used_sources.update(ref for item_id in block.item_ids
                                    for ref in data_catalog[item_id]["source_ids"])
                story.append(CondPageBreak(155))
                if block.label:
                    story.append(_p(block.label, styles["eyebrow"]))
                    story.append(Spacer(1, 7))
                story.append(_cards(cards, styles) if len(cards) <= 3
                             else _data_table(block.item_ids, data_catalog, styles, analysis))
                story.append(Spacer(1, 14))
            elif block.kind == "visual":
                spec = visuals[block.visual_id]
                drawing = _draw_visual(spec, items)
                if drawing is not None:
                    used_sources.update(spec["source_ids"])
                    story.append(CondPageBreak(min(340, int(drawing.height) + 70)))
                    story.append(drawing)
                    story.append(_p("Evidence: " + _refs(spec["source_ids"]),
                                    styles["small"]))
                    story.append(Spacer(1, 14))
    warnings = [item for item in analysis.warnings
                if item.fiscal_year is None or item.fiscal_year in request.fiscal_years]
    source_map_values = {f"block_{i}": {"source_ids": list(used_sources)} for i in range(1)}
    source_map_values["_retrieved_sources"] = [item for item in research_sources
                                                if item["source_id"] in used_sources]
    story.append(CondPageBreak(145))
    story.append(Spacer(1, 15))
    story.append(_p("RESEARCH REFERENCES", styles["eyebrow"]))
    story.append(Spacer(1, 6))
    story.append(_p("Documents and cited pages", styles["title"]))
    story.append(_p("Source identifiers in the analysis resolve to these report pages. "
                    "The research audit retains detailed validation diagnostics.", styles["deck"]))
    story.extend(_source_map(request, analysis, source_map_values, styles,
                             used_override=used_sources, detailed=True))
    story.append(Spacer(1, 12))
    story.append(HRFlowable(width="100%", color=RULE, thickness=.6))
    if warnings:
        story.append(_p("Selected data-quality limitations were excluded from charts and "
                        "calculations; their status is available in Financial Analysis.",
                        styles["small"]))
    story.append(_p("Figures and visuals: validated financial knowledge and deterministic "
                    "calculation. Interpretation: source-checked GPT research.", styles["small"]))
    document.build(story,
                   onFirstPage=lambda canvas, doc: _cover(
                       canvas, doc, names=names, years=request.fiscal_years,
                       lead=plan.headline, generated_at=now,
                       comparison=request.report_type == ReportType.COMPANY_COMPARISON,
                       focus_areas=request.focus_areas),
                   onLaterPages=lambda canvas, doc: _body_page(canvas, doc, generated_at=now))
