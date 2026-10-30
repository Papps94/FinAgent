"""Editorial PDF presentation of the existing, validated Analysis contract.

The reader-facing report is intentionally curated. The Analysis API remains the
place to inspect every unavailable measure, comparison decision, and warning.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from decimal import Decimal
from html import escape
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    CondPageBreak, HRFlowable, KeepTogether, LongTable, PageBreak, Paragraph,
    SimpleDocTemplate, Spacer, Table, TableStyle,
)

from app.analysis_models import AnalysisResponse, CalculatedMetric, FinancialObservation
from app.financial_facts import DataStatus, FinancialScale
from app.financial_report_models import ReportRequest, ReportType
from app.financial_report_charts import (
    cash_flow_columns, comparison_bars, liquidity_benchmark, paired_metric_trends,
)
from app.financial_report_presentation import (
    ResearchInsight, build_research_insights, company_name, comparable,
    compatible_periods, earnings_divergences, displayed_percentage,
    percentage_point_change, metric, observation,
)


NAVY = colors.HexColor("#0c2333")
DEEP = colors.HexColor("#133246")
TEAL = colors.HexColor("#008e87")
TURQUOISE = colors.HexColor("#29c4b4")
AMBER = colors.HexColor("#d8943a")
WARM = colors.HexColor("#fff5e9")
MUTED = colors.HexColor("#5d7383")
PALE = colors.HexColor("#f1f5f6")
RULE = colors.HexColor("#dbe4e8")
WHITE = colors.white
PAGE_W, PAGE_H = 595.28, 841.89
MARGIN = 44
CONTENT_W = PAGE_W - 2 * MARGIN


def _safe(value: object) -> str:
    normalized = (str(value).replace("\u2013", "-").replace("\u2014", "-")
                  .replace("\u2018", "'").replace("\u2019", "'")
                  .replace("\u201c", '"').replace("\u201d", '"'))
    return escape(normalized)


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    def style(name: str, *, size: float, leading: float, color=NAVY,
              bold: bool = False, space_after: float = 0, align: int = TA_LEFT) -> ParagraphStyle:
        return ParagraphStyle(name, parent=base["Normal"],
                              fontName="Helvetica-Bold" if bold else "Helvetica",
                              fontSize=size, leading=leading, textColor=color,
                              spaceAfter=space_after, alignment=align)
    return {
        "eyebrow": style("ResearchEyebrow", size=8.5, leading=12, color=TEAL, bold=True),
        "title": style("ResearchTitle", size=21, leading=26, bold=True),
        "deck": style("ResearchDeck", size=10, leading=15, color=MUTED, space_after=9),
        "body": style("ResearchBody", size=9.4, leading=14.6, space_after=7),
        "small": style("ResearchSmall", size=7.7, leading=11.2, color=MUTED),
        "small_on_dark": style("ResearchSmallOnDark", size=7.7, leading=11.2,
                               color=colors.HexColor("#c5dce4")),
        "white": style("ResearchWhite", size=11, leading=16, color=WHITE, bold=True),
        "card_label": style("ResearchCardLabel", size=8, leading=11, color=MUTED, bold=True),
        "card_value": style("ResearchCardValue", size=19, leading=24, bold=True),
        "card_note": style("ResearchCardNote", size=7.5, leading=11, color=MUTED),
        "table_header": style("ResearchTableHeader", size=8, leading=11, color=WHITE, bold=True),
        "table": style("ResearchTable", size=8.5, leading=12, bold=True),
        "source": style("ResearchSource", size=7.2, leading=10, color=MUTED),
    }


def _p(text: object, style: ParagraphStyle) -> Paragraph:
    return Paragraph(_safe(text), style)


def _refs(refs: list[str] | tuple[str, ...]) -> str:
    return f"[{', '.join(dict.fromkeys(refs))}]" if refs else ""


def _amount(item: FinancialObservation, *, compact: bool = False) -> str:
    assert item.value is not None
    if compact and item.currency == "EUR" and item.scale == FinancialScale.MILLION:
        return f"EUR {item.value / Decimal(1000):,.2f}bn"
    scale = item.scale.value if item.scale else "units"
    return f"{item.value:,.0f} {item.currency or 'currency unspecified'} {scale}"


def _metric_value(item: CalculatedMetric) -> str:
    assert item.value is not None
    value = f"{item.value:,.2f}"
    return f"{value}%" if item.unit == "percent" else f"{value}x" if item.unit == "ratio" else f"{value} {item.unit}"


def _panel(text: str, refs: list[str] | tuple[str, ...], styles: dict,
           *, dark: bool = False, heading: str | None = None) -> Table:
    body = []
    if heading:
        body.append(_p(heading.upper(), styles["eyebrow"]))
    body.append(_p(text, styles["white"] if dark else styles["body"]))
    if refs:
        body.append(_p("Source basis: " + _refs(refs),
                       styles["small_on_dark"] if dark else styles["small"]))
    panel = Table([[body]], colWidths=[CONTENT_W], hAlign="LEFT")
    panel.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), DEEP if dark else WARM),
        ("BOX", (0, 0), (-1, -1), 0, DEEP if dark else WARM),
        ("LEFTPADDING", (0, 0), (-1, -1), 16),
        ("RIGHTPADDING", (0, 0), (-1, -1), 16),
        ("TOPPADDING", (0, 0), (-1, -1), 9 if heading == "Cash generation" else 14),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7 if heading == "Cash generation" else 12),
        ("LINEBEFORE", (0, 0), (0, -1), 3, TEAL if dark else AMBER),
    ]))
    return panel


def _cards(cards: list[tuple[str, str, str]], styles: dict) -> Table:
    columns = min(len(cards), 3)
    width = CONTENT_W / columns
    rows = []
    for start in range(0, len(cards), columns):
        row = []
        for label, value, note in cards[start:start + columns]:
            row.append([_p(label.upper(), styles["card_label"]), Spacer(1, 7),
                        _p(value, styles["card_value"]), Spacer(1, 5),
                        _p(note, styles["card_note"])])
        row += [""] * (columns - len(row))
        rows.append(row)
    table = Table(rows, colWidths=[width] * columns, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PALE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 13),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 14),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 14),
        ("LINEBEFORE", (0, 0), (0, -1), 2.5, TEAL),
    ]))
    return table


def _heading(content: list, number: str, title: str, deck: str, styles: dict,
             *, min_space: int = 175) -> None:
    content.append(CondPageBreak(min_space))
    content.append(Spacer(1, 11))
    content.append(KeepTogether([
        _p(number.upper(), styles["eyebrow"]), Spacer(1, 8),
        _p(title, styles["title"]), Spacer(1, 6),
        _p(deck, styles["deck"]),
    ]))
    content.append(Spacer(1, 9))


def _bar_chart(rows: list[tuple[str, Decimal, str]], title: str,
               *, unit: str, colors_by_company: dict[str, colors.Color]) -> Drawing | None:
    if len(rows) < 2 or len(rows) > 10 or any(value < 0 for _, value, _ in rows):
        return None
    maximum = max(value for _, value, _ in rows)
    if maximum <= 0:
        return None
    height = 44 + len(rows) * 29
    drawing = Drawing(CONTENT_W, height)
    drawing.add(String(0, height - 11, title.upper(), fontName="Helvetica-Bold",
                       fontSize=8.5, fillColor=TEAL))
    drawing.add(String(CONTENT_W, height - 11, unit, textAnchor="end",
                       fontSize=7.5, fillColor=MUTED))
    for index, (label, value, company) in enumerate(rows):
        y = height - 42 - index * 29
        drawing.add(String(0, y + 3, label[:24], fontSize=7.8, fillColor=NAVY))
        drawing.add(Rect(145, y, 265, 8, fillColor=PALE, strokeColor=None))
        drawing.add(Rect(145, y, float(value / maximum) * 265, 8,
                         fillColor=colors_by_company.get(company, TEAL), strokeColor=None))
        drawing.add(String(CONTENT_W - 2, y + 2, f"{value:,.2f}", textAnchor="end",
                           fontName="Helvetica-Bold", fontSize=8, fillColor=NAVY))
    return drawing


def _observation_chart(analysis: AnalysisResponse, request: ReportRequest,
                       concept: str, title: str) -> Drawing | None:
    years = set(request.fiscal_years)
    if concept == "revenue" and len(years) == 1:
        year = next(iter(years))
        if any(metric(analysis, company, year, "revenue_growth")
               for company in request.company_ids):
            years.add(year - 1)
    items = [observation(analysis, company, year, concept)
             for company in request.company_ids for year in sorted(years)]
    items = [item for item in items if item is not None and item.value > 0]
    if len(items) < 2:
        return None
    context = {(item.currency, item.scale, item.accounting_basis,
                item.consolidation_scope, item.attribution_scope,
                item.fiscal_period.period_type if item.fiscal_period else None)
               for item in items}
    if len(context) != 1:
        return None
    for year in years:
        on_year = [item for item in items if item.fiscal_year == year]
        if len(on_year) > 1 and not comparable(analysis, year, concept):
            return None
    for company in request.company_ids:
        series = sorted([item for item in items if item.company_id == company],
                        key=lambda item: item.fiscal_year)
        if any(not compatible_periods(first, second)
               for first, second in zip(series, series[1:])):
            return None
    palette = {company: NAVY if index % 2 == 0 else TEAL
               for index, company in enumerate(request.company_ids)}
    rows = [(f"{item.company} {item.fiscal_year}", item.value, item.company_id)
            for item in items]
    unit = f"{items[0].currency or 'currency unspecified'} {items[0].scale.value if items[0].scale else 'units'}"
    return _bar_chart(rows, title, unit=unit, colors_by_company=palette)


def _metric_chart(analysis: AnalysisResponse, request: ReportRequest,
                  measure: str, title: str) -> Drawing | None:
    items = [metric(analysis, company, year, measure)
             for company in request.company_ids for year in request.fiscal_years]
    items = [item for item in items if item is not None and item.value >= 0]
    if len(items) < 2:
        return None
    for year in request.fiscal_years:
        if sum(item.fiscal_year == year for item in items) > 1 and not comparable(analysis, year, measure):
            return None
    if len({(item.accounting_basis, item.consolidation_scope, item.unit) for item in items}) != 1:
        return None
    palette = {company: NAVY if index % 2 == 0 else TEAL
               for index, company in enumerate(request.company_ids)}
    rows = [(f"{item.company} {item.fiscal_year}", item.value, item.company_id)
            for item in items]
    unit = "%" if items[0].unit == "percent" else items[0].unit
    return _bar_chart(rows, title, unit=unit, colors_by_company=palette)


def _scorecard(request: ReportRequest, analysis: AnalysisResponse, styles: dict) -> Table | None:
    year = max(request.fiscal_years)
    measures = (
        ("Revenue growth", "revenue_growth"), ("Operating margin", "operating_margin"),
        ("Cash-flow margin", "operating_cash_flow_margin"),
        ("Current ratio", "current_ratio"), ("Net margin", "net_margin"),
    )
    rows = []
    for label, key in measures:
        items = [metric(analysis, company, year, key) for company in request.company_ids]
        if key == "revenue_growth":
            supported = []
            for company, item in zip(request.company_ids, items):
                current = observation(analysis, company, year, "revenue")
                prior = observation(analysis, company, year - 1, "revenue")
                supported.append(bool(item and current and prior and
                                      compatible_periods(current, prior)))
            if not all(supported):
                continue
        if all(items) and (len(items) == 1 or comparable(analysis, year, key)):
            rows.append([label, *[_metric_value(item) for item in items]])
    if not rows:
        return None
    headers = ["INDICATOR", *[company_name(analysis, company).upper()
                              for company in request.company_ids]]
    if len(headers) > 6:
        return None
    widths = [CONTENT_W * .42] + [CONTENT_W * .58 / (len(headers) - 1)] * (len(headers) - 1)
    data = [[_p(value, styles["table_header"]) for value in headers]]
    data.extend([_p(value, styles["table"]) for value in row] for row in rows)
    table = LongTable(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PALE, WHITE]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))
    return table


def _amount_table(analysis: AnalysisResponse, request: ReportRequest,
                  concept: str, styles: dict) -> LongTable | None:
    years = sorted(request.fiscal_years)[-2:]
    if len(years) < 2 or len(request.company_ids) > 5:
        return None
    if len(request.company_ids) > 1 and not all(
        comparable(analysis, year, concept) for year in years
    ):
        return None
    rows = [[_p("COMPANY / PERIOD", styles["table_header"]),
             _p("VALIDATED AMOUNT / SOURCE", styles["table_header"])]]
    for company in request.company_ids:
        items = [observation(analysis, company, year, concept) for year in years]
        if not all(items) or not compatible_periods(items[0], items[1]):
            continue
        for item in items:
            rows.append([_p(f"{item.company} / FY{item.fiscal_year}", styles["table"]),
                         [_p(_amount(item, compact=True), styles["table"]),
                          _p(_refs(item.source_ids), styles["source"]) ]])
    if len(rows) < 3:
        return None
    table = LongTable(rows, colWidths=[CONTENT_W * .43, CONTENT_W * .57],
                      repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PALE, WHITE]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    return table


def _commentary_sections(text: str, source: str) -> dict:
    if source != "ai_interpretation":
        return {}
    try:
        sections = json.loads(text)
        return sections if isinstance(sections, dict) else {}
    except (TypeError, ValueError):
        return {}


def _section_interpretation(content: list, key: str, ai: dict,
                            insights: list[ResearchInsight], styles: dict,
                            *, excluded_titles: tuple[str, ...] = ()) -> None:
    note = ai.get(key)
    if isinstance(note, dict) and note.get("text"):
        refs = [ref for ref in note.get("source_ids", []) if isinstance(ref, str)]
        content.append(_panel(note["text"], refs, styles, heading="Interpretation"))
        if note.get("evidence_quote"):
            content.append(Spacer(1, 5))
            content.append(_p("Supporting excerpt: " + note["evidence_quote"], styles["small"]))
    else:
        selected = [item for item in insights if item.section == key
                    and item.title not in excluded_titles][:3]
        if key in {"cash_flow", "performance"} and len(selected) >= 2:
            content.append(_panel(
                " ".join(item.text for item in selected),
                tuple(dict.fromkeys(ref for item in selected for ref in item.source_ids)),
                styles, heading="Cash generation" if key == "cash_flow" else
                "Performance readout"))
            content.append(Spacer(1, 7))
            return
        for item in selected[:1]:
            content.append(_panel(item.text, item.source_ids, styles,
                                  heading=item.title))
            content.append(Spacer(1, 7))


def _cover(canvas, document, *, names: list[str], years: list[int],
           lead: str, generated_at: datetime, comparison: bool,
           focus_areas: list[str] | None = None) -> None:
    canvas.saveState()
    canvas.setFillColor(NAVY)
    canvas.rect(0, 0, PAGE_W, PAGE_H, fill=1, stroke=0)
    canvas.setFillColor(TEAL)
    canvas.rect(0, PAGE_H - 12, PAGE_W, 12, fill=1, stroke=0)
    canvas.rect(MARGIN, PAGE_H - 86, 39, 3, fill=1, stroke=0)
    canvas.setFillColor(TURQUOISE)
    canvas.setFont("Helvetica-Bold", 10)
    canvas.drawString(MARGIN, PAGE_H - 118, "F I N A G E N T   R E S E A R C H")
    headline = "  /  ".join(name.upper() for name in names[:3])
    if len(names) > 3:
        headline += f"  +{len(names) - 3}"
    cover_title = Paragraph(_safe(headline), ParagraphStyle(
        "DynamicCover", fontName="Helvetica-Bold", fontSize=36 if len(headline) < 24 else 26,
        leading=45 if len(headline) < 24 else 34, textColor=WHITE))
    _, title_height = cover_title.wrap(PAGE_W - MARGIN * 2, 170)
    cover_title.drawOn(canvas, MARGIN, PAGE_H - 180 - title_height)
    canvas.setFillColor(colors.HexColor("#b8ced6"))
    canvas.setFont("Helvetica", 17)
    canvas.drawString(MARGIN, PAGE_H - 280 - title_height,
                      "Comparative financial assessment" if comparison else "Financial statement assessment")
    canvas.setFont("Helvetica-Bold", 10)
    canvas.drawString(MARGIN, PAGE_H - 307 - title_height,
                      "FY " + " - FY ".join(map(str, [min(years), max(years)]))
                      if len(years) > 1 else f"FY {years[0]}")
    if focus_areas:
        canvas.setFont("Helvetica", 9)
        canvas.setFillColor(TURQUOISE)
        canvas.drawString(MARGIN, PAGE_H - 328 - title_height,
                          "RESEARCH FOCUS  /  " + ", ".join(
                              area.replace("_", " ").upper() for area in focus_areas))
    canvas.setFillColor(DEEP)
    canvas.roundRect(MARGIN, 168, CONTENT_W, 160, 10, fill=1, stroke=0)
    canvas.setFillColor(TURQUOISE)
    canvas.setFont("Helvetica-Bold", 9)
    canvas.drawString(MARGIN + 18, 300, "THE FINANCIAL RESEARCH READOUT")
    lead_paragraph = Paragraph(_safe(lead), ParagraphStyle(
        "CoverLead", fontName="Helvetica-Bold", fontSize=15, leading=22, textColor=WHITE))
    _, lead_height = lead_paragraph.wrap(CONTENT_W - 36, 110)
    lead_paragraph.drawOn(canvas, MARGIN + 18, 282 - lead_height)
    canvas.setStrokeColor(colors.HexColor("#416173"))
    canvas.line(MARGIN, 124, PAGE_W - MARGIN, 124)
    canvas.setFillColor(colors.HexColor("#b8ced6"))
    canvas.setFont("Helvetica", 8)
    canvas.drawString(MARGIN, 98, "SOURCE-GROUNDED FINANCIAL STATEMENT RESEARCH")
    canvas.drawString(MARGIN, 80, "Validated figures; interpretation clearly identified. No investment advice.")
    canvas.drawRightString(PAGE_W - MARGIN, 42, generated_at.date().isoformat())
    canvas.restoreState()


def _body_page(canvas, document, *, generated_at: datetime) -> None:
    canvas.saveState()
    canvas.setFillColor(TEAL)
    canvas.rect(0, PAGE_H - 8, PAGE_W, 8, fill=1, stroke=0)
    canvas.setFont("Helvetica-Bold", 8)
    canvas.setFillColor(NAVY)
    canvas.drawString(MARGIN, PAGE_H - 36, "FINAGENT / RESEARCH")
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 36,
                           "FINANCIAL ASSESSMENT  /  " + str(generated_at.year))
    canvas.setStrokeColor(RULE)
    canvas.line(MARGIN, PAGE_H - 45, PAGE_W - MARGIN, PAGE_H - 45)
    canvas.line(MARGIN, 40, PAGE_W - MARGIN, 40)
    canvas.setFont("Helvetica", 7)
    canvas.drawString(MARGIN, 27, "FINAGENT  /  VALIDATED FINANCIAL KNOWLEDGE")
    canvas.drawRightString(PAGE_W - MARGIN, 27, f"{document.page:02d}")
    canvas.restoreState()


def _source_map(request: ReportRequest, analysis: AnalysisResponse, ai: dict,
                styles: dict, *, used_override: set[str] | None = None,
                detailed: bool = False) -> list:
    used = (set(used_override) if used_override is not None else
            {ref for item in [*analysis.observations, *analysis.calculated_metrics]
             if item.company_id in request.company_ids and item.fiscal_year in request.fiscal_years
             and item.status == DataStatus.AVAILABLE for ref in item.source_ids})
    for value in ai.values():
        if isinstance(value, dict):
            used.update(ref for ref in value.get("source_ids", []) if isinstance(ref, str))
    for finding in ai.get("_supported_anomalies", []):
        if isinstance(finding, dict):
            used.update(ref for ref in finding.get("source_ids", []) if isinstance(ref, str))
    groups: dict[str, dict[tuple[int, ...], list[str]]] = {}
    for source in analysis.sources:
        if source.source_id in used:
            groups.setdefault(source.source_filename, {}).setdefault(
                tuple(source.page_numbers), []).append(source.source_id)
    for item in ai.get("_retrieved_sources", []):
        if isinstance(item, dict) and item.get("source_id") in used:
            groups.setdefault(item.get("document") or "Document", {}).setdefault(
                tuple(item.get("pages") or []), []).append(item["source_id"])
    if detailed:
        rows = [[_p("DOCUMENT", styles["table_header"]),
                 _p("PAGE", styles["table_header"]),
                 _p("SOURCE IDS", styles["table_header"])]]
        for filename, page_groups in groups.items():
            for index, (pages, refs) in enumerate(sorted(
                    page_groups.items(), key=lambda item: item[0] or (999999,))):
                rows.append([_p(filename if index == 0 else "", styles["source"]),
                             _p(", ".join(map(str, pages)) or "n/a", styles["source"]),
                             _p(", ".join(dict.fromkeys(refs)), styles["source"])])
        widths = [CONTENT_W * .50, CONTENT_W * .13, CONTENT_W * .37]
    else:
        rows = [[_p("DOCUMENT", styles["table_header"]),
                 _p("SOURCE IDENTIFIERS / PAGES", styles["table_header"])]]
        for filename, page_groups in groups.items():
            mapping = "; ".join(
                f"{', '.join(refs)} / p. {', '.join(map(str, pages)) or 'unavailable'}"
                for pages, refs in page_groups.items()
            )
            rows.append([_p(filename, styles["source"]), _p(mapping, styles["source"])])
        widths = [190, CONTENT_W - 190]
    if len(rows) == 1:
        return [_p("No verified source reference was available.", styles["body"])]
    table = LongTable(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PALE, WHITE]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return [table]


def _lead_insights(insights: list[ResearchInsight], company_ids: list[str]
                   ) -> list[ResearchInsight]:
    """Favor a comparison and a material watch item on multi-company covers."""
    selected: list[ResearchInsight] = []
    for title in ("Comparable company difference", "Earnings swing requires explanation"):
        found = next((item for item in insights if item.title == title), None)
        if found and found not in selected:
            selected.append(found)
    if not selected:
        # Include the first distinct issuer signals rather than only the first issuer.
        for company in company_ids:
            found = next((item for item in insights if item.text.startswith(company.title())), None)
            if found and found not in selected:
                selected.append(found)
    for item in insights:
        if len(selected) >= 2:
            break
        if item not in selected:
            selected.append(item)
    return selected[:2]


def _deterministic_conclusion(insights: list[ResearchInsight],
                              company_ids: list[str],
                              explained: dict[str, dict] | None = None
                              ) -> tuple[str, tuple[str, ...]]:
    """Synthesize supported directions without repeating section prose verbatim."""
    selected = []
    for title in ("Earnings swing requires explanation", "Liquidity watch",
                  "Comparable company difference", "Cash generation"):
        found = next((item for item in insights if item.title == title), None)
        if found:
            selected.append(found)
        if len(selected) == 3:
            break
    if not selected:
        selected = [item for item in insights if item.title in
                    {"Revenue momentum", "Operating profitability", "Cash generation"}][:2]
    if not selected:
        return ("The selected validated record does not support a directional financial "
                "conclusion. Additional verified periods or measures are needed.", ())
    explained = explained or {}
    refs = tuple(dict.fromkeys(
        [ref for item in selected for ref in item.source_ids]
        + [ref for finding in explained.values() for ref in finding["source_ids"]]
    ))
    findings = " ".join(
        (item.cover_text or item.text.split(". ", 1)[0].rstrip(".") + ".").replace(
            "the cause remains unverified.",
            "a cited contributing factor is documented in the profitability section."
        ) if item.title == "Earnings swing requires explanation"
        and any(item.text.startswith(company) for company in explained)
        else item.cover_text or item.text.split(". ", 1)[0].rstrip(".") + "."
        for item in selected
    )
    return (findings + " These observed results do not by themselves establish underlying "
            "causes or future performance.", refs)


def _supported_anomaly(ai: dict, company: str, prior_year: int, year: int) -> dict | None:
    """Only commentary that passed exact-quote validation may alter the readout."""
    for finding in ai.get("_supported_anomalies", []):
        if (isinstance(finding, dict) and finding.get("company") == company
                and finding.get("prior_year") == prior_year
                and finding.get("year") == year and finding.get("evidence_quote")
                and finding.get("source_ids")):
            return finding
    return None


def _paired_chart(analysis: AnalysisResponse, request: ReportRequest,
                  measure: str, title: str) -> Drawing | None:
    years = sorted(request.fiscal_years)
    if len(years) < 2:
        return None
    prior_year, year = years[-2:]
    if year != prior_year + 1:
        return None
    if len(request.company_ids) > 1 and not all(
        comparable(analysis, y, measure) for y in (prior_year, year)
    ):
        return None
    rows = []
    for company in request.company_ids:
        prior = metric(analysis, company, prior_year, measure)
        current = metric(analysis, company, year, measure)
        if prior and current and percentage_point_change(current, prior) is not None:
            rows.append((current.company, prior_year, year,
                         displayed_percentage(prior), displayed_percentage(current)))
    return paired_metric_trends(rows, title=title) if rows else None


def _growth_chart(analysis: AnalysisResponse, request: ReportRequest) -> Drawing | None:
    year = max(request.fiscal_years)
    if len(request.company_ids) > 1 and not comparable(analysis, year, "revenue_growth"):
        return None
    rows = []
    for company in request.company_ids:
        growth = metric(analysis, company, year, "revenue_growth")
        current = observation(analysis, company, year, "revenue")
        prior = observation(analysis, company, year - 1, "revenue")
        if growth and current and prior and compatible_periods(current, prior):
            rows.append((growth.company, displayed_percentage(growth)))
    return comparison_bars(rows, title=f"Revenue growth / FY{year} vs FY{year - 1}",
                           unit="%") if len(rows) > 1 else None


def _cash_chart(analysis: AnalysisResponse, request: ReportRequest) -> Drawing | None:
    years = sorted(request.fiscal_years)[-2:]
    items = [observation(analysis, company, year, "operating_cash_flow")
             for company in request.company_ids for year in years]
    items = [item for item in items if item and item.value >= 0]
    if len(items) < 2 or len(items) > 10:
        return None
    if len({(item.currency, item.scale, item.accounting_basis,
             item.consolidation_scope, item.attribution_scope,
             item.fiscal_period.period_type if item.fiscal_period else None)
            for item in items}) != 1:
        return None
    if len(request.company_ids) > 1 and not all(
        comparable(analysis, year, "operating_cash_flow") for year in years
    ):
        return None
    for company in request.company_ids:
        series = [item for item in items if item.company_id == company]
        if len(series) > 1 and not compatible_periods(series[0], series[1]):
            return None
    rows = [(item.company, item.fiscal_year, item.value,
             request.company_ids.index(item.company_id)) for item in items]
    first = items[0]
    compact = first.currency == "EUR" and first.scale == FinancialScale.MILLION
    return cash_flow_columns(rows, title="Operating cash flow / validated statement values",
                             unit="EUR billion" if compact else
                             f"{first.currency or 'currency'} {first.scale.value if first.scale else 'units'}",
                             divisor=Decimal(1000) if compact else Decimal(1))


def render_financial_report(
    path: Path, request: ReportRequest, analysis: AnalysisResponse,
    commentary: str, commentary_source: str, *, generated_at: datetime | None = None,
) -> None:
    """Render a dynamic editorial report; never resolve data or derive ratios."""
    path.parent.mkdir(parents=True, exist_ok=True)
    now = generated_at or datetime.now(UTC)
    styles = _styles()
    ai = _commentary_sections(commentary, commentary_source)
    insights = build_research_insights(request, analysis)
    income_swings = earnings_divergences(request, analysis)
    explained = {swing.company: finding for swing in income_swings
                 if (finding := _supported_anomaly(ai, swing.company,
                                                    swing.prior_year, swing.year))}
    latest = max(request.fiscal_years)
    names = [company_name(analysis, company) for company in request.company_ids]
    compact = len(request.company_ids) == 1 and len(request.fiscal_years) == 1
    lead_items = _lead_insights(insights, request.company_ids)
    lead = " ".join(
        (item.cover_text or item.text).replace(
            "the cause remains unverified.",
            "a source-backed contributing factor is examined in the profitability section; "
            "the complete causal bridge is not established."
        ) if item.title == "Earnings swing requires explanation"
        and any(item.text.startswith(company) for company in explained)
        else item.cover_text or item.text
        for item in lead_items
    )
    if not lead:
        lead = ("This assessment presents available validated results and flags missing or "
                "non-comparable evidence. It does not infer drivers without report support.")
    document = SimpleDocTemplate(str(path), pagesize=(PAGE_W, PAGE_H),
                                 leftMargin=MARGIN, rightMargin=MARGIN,
                                 topMargin=62, bottomMargin=58,
                                 title="FinAgent Financial Research Report")
    content: list = [Spacer(1, 675), PageBreak()]

    _heading(content, "01 / Executive summary", "The year in perspective",
             "Validated indicators, material differences, and research priorities.", styles)
    lead_refs = tuple(dict.fromkeys(
        [ref for item in lead_items for ref in item.source_ids]
        + [ref for company, finding in explained.items() for ref in finding["source_ids"]
           if any(item.title == "Earnings swing requires explanation"
                  and item.text.startswith(company) for item in lead_items)]
    ))
    content.append(_panel(lead, lead_refs,
                          styles, dark=True, heading="Bottom line"))
    content.append(Spacer(1, 17))
    revenue_cards = []
    for company in request.company_ids:
        revenue = observation(analysis, company, latest, "revenue")
        growth = metric(analysis, company, latest, "revenue_growth")
        if revenue:
            growth_note = (f"{_metric_value(growth)} vs FY{latest - 1}  {_refs(growth.source_ids)}"
                           if growth and observation(analysis, company, latest - 1, "revenue") else
                           "Validated revenue " + _refs(revenue.source_ids))
            revenue_cards.append((f"{revenue.company} / FY{latest} revenue",
                                  _amount(revenue, compact=True), growth_note))
    if revenue_cards:
        content.append(_cards(revenue_cards, styles))
        content.append(Spacer(1, 20))
    # In a compact single-year report the scorecard would merely repeat the
    # revenue card and the section-specific profitability callout.
    scorecard = None if compact else _scorecard(request, analysis, styles)
    if scorecard:
        content.append(_p(f"FY{latest} / VALIDATED SCORECARD", styles["eyebrow"]))
        content.append(Spacer(1, 8))
        content.append(scorecard)
        content.append(Spacer(1, 14))
    if not revenue_cards and not scorecard:
        content.append(_p("Selected validated data is insufficient for a numerical executive scorecard.",
                          styles["body"]))

    _heading(content, "02 / Performance", "Growth and operating performance",
             "Trend evidence is shown only where the periods and accounting context are compatible.",
             styles, min_space=210 if compact else 390)
    growth_chart = _growth_chart(analysis, request)
    revenue_chart = (None if growth_chart else
                     _observation_chart(analysis, request, "revenue", "Reported revenue"))
    if growth_chart:
        content.append(growth_chart)
        content.append(Spacer(1, 12))
    if revenue_chart:
        content.append(revenue_chart)
        content.append(Spacer(1, 12))
    revenue_amounts = _amount_table(analysis, request, "revenue", styles)
    if revenue_amounts and not compact:
        content.append(_p("REPORTED REVENUE / SUPPORTING AMOUNTS", styles["eyebrow"]))
        content.append(Spacer(1, 7))
        content.append(revenue_amounts)
        content.append(Spacer(1, 12))
    if not growth_chart and not revenue_chart:
        content.append(_p("No compatible multi-point revenue series is available for a chart.",
                          styles["small"]))
    _section_interpretation(content, "performance", ai, insights, styles,
                            excluded_titles=("Revenue momentum",) if compact else ())

    _heading(content, "03 / Profitability", "Margins and earnings quality",
             "Reported operating performance and owners-attributable earnings are kept distinct.",
             styles, min_space=140 if compact else 390)
    margin_chart = (_paired_chart(analysis, request, "operating_margin",
                                  "Operating margin / percentage-point change") or
                    _metric_chart(analysis, request, "operating_margin", "Operating margin"))
    single_margin = (metric(analysis, request.company_ids[0], latest, "operating_margin")
                     if compact else None)
    if margin_chart:
        content.append(margin_chart)
        content.append(Spacer(1, 12))
    elif single_margin:
        net_margin = metric(analysis, request.company_ids[0], latest, "net_margin")
        text = (f"{single_margin.company}'s validated FY{latest} operating margin was "
                f"{_metric_value(single_margin)}.")
        refs = list(single_margin.source_ids)
        if net_margin:
            text += f" Its owners-attributable net margin was {_metric_value(net_margin)}."
            refs.extend(net_margin.source_ids)
        text += " No year-over-year margin conclusion is drawn without a compatible prior-period measure."
        content.append(_panel(
            text, tuple(dict.fromkeys(refs)), styles, heading="Validated profitability"))
        content.append(Spacer(1, 10))
    for swing in income_swings[:3]:
        item = next(item for item in insights if item.title == "Earnings swing requires explanation"
                    and item.text.startswith(swing.company))
        finding = explained.get(swing.company)
        narrative = item.text
        refs = item.source_ids
        if finding:
            narrative = narrative.replace(
                " The validated figures establish a divergence, not its cause.",
                " A cited report passage identifies a contributing accounting factor; "
                "the figures alone do not establish a complete causal bridge."
            )
            narrative += " Documented factor: " + finding["text"]
            refs = tuple(dict.fromkeys([*refs, *finding["source_ids"]]))
        content.append(_panel(narrative, refs, styles, dark=True,
                              heading="Priority / earnings divergence"))
        content.append(Spacer(1, 10))
        if finding:
            content.append(_p("Supporting report excerpt: " + finding["evidence_quote"],
                              styles["small"]))
            content.append(Spacer(1, 8))
    _section_interpretation(content, "profitability", ai, insights, styles,
                            excluded_titles=("Earnings swing requires explanation",
                                             "Operating profitability") if income_swings else ())
    if not margin_chart and not single_margin and not income_swings:
        content.append(_p("Validated operating-margin comparisons are unavailable for this selection.",
                          styles["small"]))

    _heading(content, "04 / Financial position", "Balance sheet and liquidity",
             "Balance-sheet scale and short-term coverage are not interchangeable measures.",
             styles, min_space=140 if compact else 430)
    balance_cards = []
    for company in request.company_ids:
        assets = observation(analysis, company, latest, "total_assets")
        equity = observation(analysis, company, latest, "total_equity")
        liquidity = metric(analysis, company, latest, "current_ratio")
        if assets:
            note = "FY" + str(latest) + "  " + _refs(assets.source_ids)
            if liquidity:
                note += "  |  current ratio " + _metric_value(liquidity) + " " + _refs(liquidity.source_ids)
            balance_cards.append((f"{assets.company} / total assets", _amount(assets, compact=True),
                                  note))
        elif equity:
            balance_cards.append((f"{equity.company} / total equity", _amount(equity, compact=True),
                                  "FY" + str(latest) + "  " + _refs(equity.source_ids)))
        elif liquidity:
            balance_cards.append((f"{liquidity.company} / current ratio", _metric_value(liquidity),
                                  "FY" + str(latest) + "  " + _refs(liquidity.source_ids)))
    if balance_cards:
        content.append(_cards(balance_cards, styles))
        content.append(Spacer(1, 15))
    equity_cards = []
    if not compact:
        for company in request.company_ids:
            equity = observation(analysis, company, latest, "total_equity")
            if equity:
                equity_cards.append((f"{equity.company} / total equity",
                                     _amount(equity, compact=True),
                                     f"FY{latest}  {_refs(equity.source_ids)}"))
    if equity_cards:
        content.append(_cards(equity_cards, styles))
        content.append(Spacer(1, 13))
    liquidity_items = [metric(analysis, company, latest, "current_ratio")
                       for company in request.company_ids]
    liquidity_rows = [(item.company, item.value.quantize(Decimal("0.01")))
                      for item in liquidity_items if item]
    liquidity_chart = (liquidity_benchmark(liquidity_rows, year=latest)
                       if liquidity_rows and (len(request.company_ids) == 1 or
                       comparable(analysis, latest, "current_ratio")) else None)
    if liquidity_chart:
        content.append(liquidity_chart)
        content.append(Spacer(1, 12))
    _section_interpretation(content, "balance_sheet", ai, insights, styles)
    if not balance_cards and not liquidity_chart:
        content.append(_p("Validated balance-sheet or liquidity data is unavailable.", styles["small"]))

    cash_available = any(
        observation(analysis, company, year, "operating_cash_flow") or
        metric(analysis, company, year, "operating_cash_flow_margin")
        for company in request.company_ids for year in request.fiscal_years
    )
    if cash_available:
        _heading(content, "05 / Cash generation", "Cash flow and conversion",
                 "Operating cash flow and its validated revenue margin are presented separately.",
                 styles, min_space=220 if compact else 525)
        cash_chart = _cash_chart(analysis, request)
        if cash_chart:
            content.append(cash_chart)
            content.append(Spacer(1, 4))
        cash_margin = (_paired_chart(analysis, request, "operating_cash_flow_margin",
                                     "Cash-flow margin / percentage-point change") or
                       (None if cash_chart else _metric_chart(
                           analysis, request, "operating_cash_flow_margin",
                           "Operating cash flow / revenue")))
        if cash_margin:
            content.append(KeepTogether([
                _p("CASH CONVERSION / REVENUE", styles["eyebrow"]),
                Spacer(1, 7), cash_margin, Spacer(1, 12),
            ]))
        _section_interpretation(content, "cash_flow", ai, insights, styles)
        if not cash_chart and not cash_margin:
            content.append(_p("Validated cash-flow amounts are available, but not a "
                              "compatible multi-point series for a chart.", styles["small"]))

    _heading(content, "06 / Conclusions" if cash_available else "05 / Conclusions",
             "A defensible assessment",
             "Supported findings are separated from unanswered research questions.",
             styles, min_space=140 if compact else 360)
    if explained and isinstance(ai.get("conclusion"), dict):
        conclusion = ai["conclusion"]
        sentences = re.split(r"(?<=[.!?])\s+", conclusion.get("text", ""))
        retained = [sentence for sentence in sentences if not any(
            company.casefold() in sentence.casefold()
            and re.search(r"absence of an evidenced driver|drivers? remain unresolved|"
                          r"cause remains unverified|no exact narrative explanation",
                          sentence, re.I)
            for company in explained)]
        if len(retained) != len(sentences):
            conclusion = {**conclusion,
                          "text": " ".join(retained).strip(),
                          "source_ids": list(dict.fromkeys(
                              [*conclusion.get("source_ids", []),
                               *(ref for finding in explained.values()
                                 for ref in finding["source_ids"])]))}
            ai = {**ai, "conclusion": conclusion}
    _section_interpretation(content, "conclusion", ai, insights, styles)
    if not isinstance(ai.get("conclusion"), dict) or not ai["conclusion"].get("text"):
        finding, refs = _deterministic_conclusion(insights, request.company_ids, explained)
        content.append(_panel(finding, refs, styles, heading="Research conclusion"))
    unavailable = [item for item in [*analysis.observations, *analysis.calculated_metrics]
                   if item.company_id in request.company_ids and item.fiscal_year in request.fiscal_years
                   and item.status != DataStatus.AVAILABLE]
    noncomparable = [item for item in analysis.comparisons
                     if item.fiscal_year in request.fiscal_years
                     and item.status != DataStatus.AVAILABLE]
    limitations = []
    if unavailable:
        limitations.append("Some requested measures remain unavailable or require review; "
                           "they are excluded from calculations and charts.")
    if noncomparable:
        limitations.append("Some cross-company comparisons did not pass the existing comparability checks.")
    if not cash_available:
        limitations.append("No verified operating cash-flow measure was available for "
                           "the selected period; cash-generation conclusions are omitted.")
    if ai.get("_validation_notice"):
        limitations.append("Some interpretive commentary was excluded by source validation.")
    if commentary_source != "ai_interpretation":
        limitations.append("AI interpretation was unavailable; only deterministic observations are presented.")
    if limitations:
        content.append(Spacer(1, 12))
        content.append(_p("EVIDENCE & LIMITATIONS", styles["eyebrow"]))
        for line in limitations:
            content.append(_p(line, styles["small"]))
    content.append(Spacer(1, 8))
    content.append(_p("No investment recommendation, forecast, or undocumented causal explanation is asserted.",
                      styles["small"]))

    content.append(CondPageBreak(180))
    content.append(Spacer(1, 17))
    content.append(_p("07 / SOURCE MAP" if cash_available else "06 / SOURCE MAP",
                      styles["eyebrow"]))
    content.append(Spacer(1, 7))
    content.append(_p("Source map", styles["title"]))
    content.append(_p("Each identifier resolves to a report document and page; detailed "
                      "validation remains in Financial Analysis.", styles["deck"]))
    content.extend(_source_map(request, analysis, ai, styles))
    content.append(Spacer(1, 10))
    content.append(HRFlowable(width="100%", color=RULE, thickness=.6))
    content.append(Spacer(1, 7))
    content.append(_p("Amounts may be compacted on cards (EUR million to EUR billion) for reading; "
                      "comparisons and ratios use the original validated values. "
                      "AI text is interpretation, not an authoritative numerical source.", styles["small"]))
    document.build(
        content,
        onFirstPage=lambda canvas, doc: _cover(canvas, doc, names=names,
            years=request.fiscal_years, lead=lead, generated_at=now,
            comparison=request.report_type == ReportType.COMPANY_COMPARISON,
            focus_areas=request.focus_areas),
        onLaterPages=lambda canvas, doc: _body_page(canvas, doc, generated_at=now),
    )
