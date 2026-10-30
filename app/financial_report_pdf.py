"""Professional, source-backed PDF rendering from deterministic Analysis output."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal
from html import escape
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    CondPageBreak, HRFlowable, KeepTogether, LongTable, Paragraph, SimpleDocTemplate,
    Spacer, Table, TableStyle,
)

from app.analysis_models import AnalysisResponse, FinancialObservation, CalculatedMetric
from app.financial_report_models import ReportRequest, ReportType
from app.financial_report_insights import build_report_findings


INK = colors.HexColor("#102439")
TEAL = colors.HexColor("#167d72")
MUTED = colors.HexColor("#556778")
PALE = colors.HexColor("#eaf4f1")
RULE = colors.HexColor("#dce4e8")


def _clean(value: object) -> str:
    """Helvetica-compatible, escaped text; never interpret source text as markup."""
    normalized = str(value).replace("\u2013", "-").replace("\u2014", "-").replace("\u2019", "'")
    return escape(normalized.encode("ascii", "replace").decode("ascii"))


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("CoverTitle", parent=base["Title"], fontName="Helvetica-Bold",
                                fontSize=29, leading=34, textColor=INK, spaceAfter=18),
        "subtitle": ParagraphStyle("CoverSubtitle", parent=base["Normal"], fontSize=13,
                                   leading=20, textColor=MUTED, spaceAfter=12),
        "heading": ParagraphStyle("SectionHead", parent=base["Heading2"], fontSize=14,
                                  leading=18, textColor=INK, spaceBefore=18, spaceAfter=8),
        "body": ParagraphStyle("ReportBody", parent=base["BodyText"], fontSize=9,
                               leading=14, textColor=INK, spaceAfter=7),
        "small": ParagraphStyle("ReportSmall", parent=base["BodyText"], fontSize=7.6,
                                leading=10, textColor=MUTED, spaceAfter=4),
        "cell": ParagraphStyle("ReportCell", parent=base["BodyText"], fontSize=7.5,
                               leading=10, textColor=INK, alignment=TA_LEFT),
        "header": ParagraphStyle("ReportHeader", parent=base["BodyText"], fontName="Helvetica-Bold",
                                 fontSize=7.5, leading=10, textColor=colors.white),
        "kpi": ParagraphStyle("ReportKpi", parent=base["Normal"], fontName="Helvetica-Bold",
                              fontSize=10, leading=13, textColor=INK),
        "eyebrow": ParagraphStyle("ReportEyebrow", parent=base["Normal"], fontName="Helvetica-Bold",
                                  fontSize=9, textColor=TEAL, alignment=TA_CENTER),
    }


def _p(value: object, style: ParagraphStyle) -> Paragraph:
    return Paragraph(_clean(value), style)


def _table(headers: list[str], rows: list[list[str]], widths: list[float], styles: dict) -> LongTable:
    data = [[_p(value, styles["header"]) for value in headers]]
    data.extend([_p(value, styles["cell"]) for value in row] for row in rows)
    table = LongTable(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), INK),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f8f9")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LINEBELOW", (0, -1), (-1, -1), 0.5, RULE),
    ]))
    return table


def _value(item: FinancialObservation | CalculatedMetric) -> str:
    if item.status.value != "available" or item.value is None:
        return f"Unavailable ({item.status.value.replace('_', ' ')})"
    if isinstance(item, FinancialObservation):
        scale = item.scale.value if item.scale else "unit"
        return f"{item.value:,} {item.currency or 'currency unspecified'} ({scale})"
    value = item.value.quantize(Decimal("0.01"))
    unit = "%" if item.unit == "percent" else f" {item.unit}"
    return f"{value:,}{unit} (rounded)"


def _rows(items: list[FinancialObservation | CalculatedMetric]) -> list[list[str]]:
    rows = []
    for item in sorted(items, key=lambda value: (value.company, value.fiscal_year, value.label)):
        notes = list(item.issues[:2])
        if isinstance(item, FinancialObservation) and item.fiscal_period:
            period = item.fiscal_period
            notes.insert(0, (f"As at {period.end_date}" if period.period_type.value == "instant"
                             else f"{period.start_date} to {period.end_date}"))
        rows.append([item.company, str(item.fiscal_year), item.label, _value(item),
                     ", ".join(item.source_ids) or "-", ("; ".join(notes) or "-")[:180]])
    return rows


def _financial_chart(analysis: AnalysisResponse, request: ReportRequest,
                     concept: str, label: str) -> Drawing | None:
    years = set(request.fiscal_years)
    if concept == "revenue" and len(years) == 1:
        year = next(iter(years))
        if any(item.metric_name.value == "revenue_growth" and item.fiscal_year == year
               and item.status.value == "available" for item in analysis.calculated_metrics):
            years.add(year - 1)
    revenues = [item for item in analysis.observations
                if item.concept.value == concept and item.company_id in request.company_ids
                and item.fiscal_year in years and item.status.value == "available"
                and item.normalized_value is not None and item.normalized_value > 0]
    if len(revenues) < 2 or len(revenues) > 10:
        return None
    contexts = {(item.currency, item.scale, item.accounting_basis,
                 item.consolidation_scope, item.attribution_scope,
                 item.fiscal_period.period_type if item.fiscal_period else None)
                for item in revenues}
    if len(contexts) != 1:
        return None
    if len(request.company_ids) > 1 and any(
        sum(item.fiscal_year == year for item in revenues) > 1
        and not any(comparison.measure.value == concept and comparison.fiscal_year == year
                    and comparison.status.value == "available" for comparison in analysis.comparisons)
        for year in {item.fiscal_year for item in revenues}
    ):
        return None
    width, height = 480, 170
    drawing = Drawing(width, height)
    maximum = max(item.normalized_value for item in revenues)
    bar_width = min(42, (width - 55) / max(len(revenues), 1) - 12)
    for index, item in enumerate(sorted(revenues, key=lambda value: (value.company, value.fiscal_year))):
        x = 32 + index * ((width - 45) / len(revenues))
        bar_height = float(item.normalized_value / maximum) * 115
        drawing.add(Rect(x, 34, bar_width, bar_height, fillColor=TEAL, strokeColor=None))
        drawing.add(String(x, 18, f"{item.company[:9]} {item.fiscal_year}", fontSize=6.7,
                           fillColor=INK))
        drawing.add(String(x, 38 + bar_height, f"{item.value:,.0f}", fontSize=7, fillColor=INK))
    drawing.add(String(4, height - 10,
                       f"{label} - {revenues[0].currency} ({revenues[0].scale.value if revenues[0].scale else 'unit'})",
                       fontSize=8, fillColor=MUTED))
    return drawing


def _footer(canvas, document) -> None:
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.line(40, 43, document.pagesize[0] - 40, 43)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(42, 30, "FinAgent  |  Validated financial data and transparent limitations")
    canvas.drawRightString(document.pagesize[0] - 42, 30, str(document.page))
    canvas.restoreState()


def _render_legacy_financial_report(
    path: Path,
    request: ReportRequest,
    analysis: AnalysisResponse,
    commentary: str,
    commentary_source: str,
    *,
    generated_at: datetime | None = None,
) -> None:
    """Build a multipage PDF without deriving or changing any financial value."""
    path.parent.mkdir(parents=True, exist_ok=True)
    styles = _styles()
    now = generated_at or datetime.now(UTC)
    document = SimpleDocTemplate(str(path), pagesize=(595.28, 841.89),
                                 leftMargin=43, rightMargin=43, topMargin=50,
                                 bottomMargin=58, title="FinAgent Financial Report")
    content = []
    names = sorted({item.company for item in analysis.observations}) or request.company_ids
    title = ("Company Comparison" if request.report_type == ReportType.COMPANY_COMPARISON
             else "Company Financial Analysis")
    content.extend([
        _p("FINAGENT RESEARCH  /  FINANCIAL STATEMENT ASSESSMENT", styles["eyebrow"]), Spacer(1, 13),
        _p(title, styles["title"]), _p(" | ".join(names), styles["subtitle"]),
        _p("Financial years: " + ", ".join(map(str, request.fiscal_years)), styles["subtitle"]),
        HRFlowable(width="100%", color=TEAL, thickness=2), Spacer(1, 20),
        _p(f"Generated {now.date().isoformat()}  |  "
           f"{analysis.selection.accounting_basis.value.upper()} "
           f"{analysis.selection.consolidation_scope.value} scope", styles["body"]),
        _p("Only validated compatible values enter calculations. Missing or conflicting "
           "data is explicitly marked unavailable. AI interpretation, if present, "
           "is separate from verified financial facts.", styles["body"]),
    ])

    def section(title: str, text: str | None = None) -> None:
        content.append(CondPageBreak(80))
        content.append(_p(title, styles["heading"]))
        if text:
            content.append(_p(text, styles["body"]))

    findings = build_report_findings(request, analysis)
    if len(request.company_ids) == 1:
        latest = max(request.fiscal_years)
        featured = [item for item in analysis.observations
                    if item.company_id == request.company_ids[0] and item.fiscal_year == latest
                    and item.status.value == "available" and item.concept.value in
                    {"revenue", "operating_profit", "net_income", "operating_cash_flow"}]
        featured.sort(key=lambda item: {"revenue": 0, "operating_profit": 1,
                                        "net_income": 2, "operating_cash_flow": 3}[item.concept.value])
        if featured:
            cards = [Table([[_p(item.label, styles["small"])],
                            [_p(f"{item.value:,} {item.currency} {item.scale.value if item.scale else ''}",
                                styles["kpi"])],
                            [_p(", ".join(item.source_ids), styles["small"])]],
                           colWidths=[119],
                           style=TableStyle([("BACKGROUND", (0, 0), (-1, -1), PALE),
                                             ("TOPPADDING", (0, 0), (-1, -1), 5),
                                             ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
                     for item in featured[:4]]
            card_row = Table([cards], colWidths=[127] * len(cards))
            content.extend([Spacer(1, 7), card_row])
    section("Executive assessment")
    prominent = []
    for company_id in request.company_ids:
        for year in sorted(request.fiscal_years, reverse=True):
            company_items = [item for item in analysis.observations
                             if item.company_id == company_id and item.fiscal_year == year
                             and item.status.value == "available"]
            if not company_items:
                continue
            key_items = [item for item in company_items if item.concept.value in
                         {"revenue", "operating_profit", "net_income", "operating_cash_flow"}]
            if key_items:
                name = company_items[0].company
                details = "; ".join(f"{item.label.lower()} {_value(item)} [{', '.join(item.source_ids)}]"
                                    for item in key_items)
                prominent.append(f"{name} FY{year}: {details}.")
            break
    for statement in prominent:
        content.append(_p(statement, styles["body"]))
    if not prominent:
        content.append(_p("Validated data is insufficient for a substantive assessment.", styles["body"]))
    if len(request.company_ids) == 1 and findings["conclusion"]:
        content.append(_p(findings["conclusion"][-1].text, styles["small"]))
    ai_sections = {}
    retrieved_sources = []
    if commentary_source == "ai_interpretation":
        try:
            ai_sections = json.loads(commentary)
            retrieved_sources = ai_sections.get("_retrieved_sources", [])
        except (TypeError, ValueError):
            ai_sections = {}

    groups = [
        ("Financial performance and growth", "performance", {"revenue"}),
        ("Profitability and margins", "profitability", {"operating_profit", "net_income"}),
        ("Balance sheet and liquidity", "balance_sheet", {"total_assets", "total_equity",
            "equity_attributable_to_owners", "current_assets", "current_liabilities"}),
        ("Cash flow and cash generation", "cash_flow", {"operating_cash_flow"}),
    ]
    for heading, key, concepts in groups:
        rows = [item for item in analysis.observations if item.concept.value in concepts
                and item.fiscal_year in request.fiscal_years and item.company_id in request.company_ids]
        section(heading)
        # The verified figures are already in the executive overview and table.
        # Reserve prose here for deterministic analysis rather than repeating rows.
        row_restatements = ("reported revenue of", "reported operating profit of",
                            "Net income attributable to owners was",
                            "reported total assets of", "reported operating cash flow of")
        for finding in findings[key]:
            if any(marker in finding.text for marker in row_restatements):
                continue
            content.append(_p(finding.text +
                              (f" [{', '.join(finding.source_ids)}]" if finding.source_ids else ""),
                              styles["body"]))
        note = ai_sections.get(key)
        if isinstance(note, dict) and note.get("text"):
            refs = ", ".join(note.get("source_ids", []))
            content.append(_p(f"AI interpretation: {note['text']} [{refs}]", styles["small"]))
            if note.get("evidence_quote"):
                content.append(_p(f"Supporting report excerpt: {note['evidence_quote']} [{refs}]",
                                  styles["small"]))
        if rows:
            content.append(_table(["Company", "FY", "Measure", "Reported value", "Sources", "Notes"],
                                  _rows(rows), [76, 40, 96, 111, 46, 140], styles))
        else:
            content.append(_p("No validated observations were available for this section.", styles["small"]))
        if key in {"performance", "cash_flow"}:
            chart = _financial_chart(analysis, request,
                                     "revenue" if key == "performance" else "operating_cash_flow",
                                     "Revenue" if key == "performance" else "Operating cash flow")
            if chart:
                content.extend([Spacer(1, 14), chart])

    section("Financial ratios and comparisons",
            "Ratios use the existing deterministic formulas. Displayed ratios are rounded to two decimals.")
    ratios = [item for item in analysis.calculated_metrics
              if item.company_id in request.company_ids and item.fiscal_year in request.fiscal_years
              and (item.metric_name.value != "revenue_growth" or any(
                  prior.company_id == item.company_id and prior.fiscal_year == item.fiscal_year - 1
                  and prior.concept.value == "revenue" and prior.status.value == "available"
                  for prior in analysis.observations))]
    if ratios:
        content.append(_table(["Company", "FY", "Measure", "Value", "Sources", "Notes"],
                              _rows(ratios), [76, 40, 96, 111, 46, 140], styles))
    else:
        content.append(_p("No calculated ratios are available.", styles["small"]))
    selected_comparisons = [item for item in analysis.comparisons
                            if item.fiscal_year in request.fiscal_years]
    if selected_comparisons:
        section("Cross-company comparability")
        content.append(_table(["FY", "Measure", "Decision", "Issues"], [
            [str(item.fiscal_year), item.measure.value.replace("_", " ").title(),
             item.status.value.replace("_", " "), "; ".join(item.issues) or "-"]
            for item in selected_comparisons
        ], [38, 132, 85, 254], styles))

    section("Key findings and conclusions")
    note = ai_sections.get("conclusion")
    supported_ai_conclusion = isinstance(note, dict) and bool(note.get("text"))
    latest_year = max(request.fiscal_years)
    for finding in findings["conclusion"]:
        if finding.source_ids and (supported_ai_conclusion or f"FY{latest_year}" not in finding.text):
            continue
        content.append(_p(finding.text, styles["body"]))
    if isinstance(note, dict) and note.get("text"):
        content.append(_p(f"AI interpretation: {note['text']} [{', '.join(note.get('source_ids', []))}]",
                          styles["small"]))
        if note.get("evidence_quote"):
            content.append(_p(f"Supporting report excerpt: {note['evidence_quote']}", styles["small"]))
    if ai_sections.get("_validation_notice"):
        content.append(_p(ai_sections["_validation_notice"], styles["small"]))
    content.append(_p("No investment recommendation, unsupported forecast, or undocumented "
                      "cause is asserted. Unavailable values are not zero.", styles["small"]))
    warnings = [warning for warning in analysis.warnings
                if warning.fiscal_year is None or warning.fiscal_year in request.fiscal_years]
    prioritized = [warning for warning in warnings
                   if warning.code in {"v4_fallback", "knowledge_v4_conflict"}]
    other = [warning for warning in warnings if warning not in prioritized]
    visible_warnings = (prioritized + other)[:12]
    for warning in visible_warnings:
        content.append(_p(f"{warning.code}: {warning.message}", styles["small"]))
    if len(warnings) > len(visible_warnings):
        content.append(_p(f"{len(warnings) - len(visible_warnings)} additional validation notices "
                          "are omitted from this compact PDF; inspect the Financial Analysis view "
                          "for the complete status of each measure.", styles["small"]))
    section("Source references")
    if analysis.sources or retrieved_sources:
        used_ids = {ref for item in [*analysis.observations, *ratios]
                    if item.fiscal_year in request.fiscal_years for ref in item.source_ids}
        used_ids.update(ref for group in findings.values() for finding in group
                        for ref in finding.source_ids)
        grouped: dict[tuple[str, tuple[int, ...], tuple[str, ...]], list[str]] = {}
        for source in analysis.sources:
            if source.source_id in used_ids:
                key = (source.source_filename, tuple(source.page_numbers), tuple(source.section_path))
                grouped.setdefault(key, []).append(source.source_id)
        source_rows = [
            [", ".join(ids), f"{filename} - page(s) {', '.join(map(str, pages))}",
             " / ".join(path) or "-"]
            for (filename, pages, path), ids in grouped.items()
        ]
        source_rows.extend([
            [item["source_id"],
             f"{item['document']} - page(s) {', '.join(map(str, item['pages']))}",
             "Retrieved qualitative passage; interpretation only"]
            for item in retrieved_sources
        ])
        if source_rows:
            content.append(_table(["ID(s)", "Document and pages", "Section"],
                                  source_rows, [70, 210, 229], styles))
    else:
        content.append(_p("No verified source reference was available.", styles["small"]))
    document.build(content, onFirstPage=_footer, onLaterPages=_footer)


# Preserve the established import path while using the editorial renderer.
from app.financial_report_editorial import render_financial_report  # noqa: E402
