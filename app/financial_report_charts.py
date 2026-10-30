"""Small, source-data-only vector charts for the financial report.

Callers supply already validated, comparable values. These components do not
resolve facts, calculate ratios, or infer a financial interpretation.
"""

from __future__ import annotations

from decimal import Decimal
from textwrap import wrap

from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
from reportlab.lib import colors


NAVY = colors.HexColor("#0c2333")
TEAL = colors.HexColor("#008e87")
AMBER = colors.HexColor("#bd6c2d")
PALE = colors.HexColor("#f1f5f6")
MUTED = colors.HexColor("#5d7383")
RULE = colors.HexColor("#dbe4e8")
WIDTH = 507.28
PALETTE = (NAVY, TEAL, colors.HexColor("#667d9b"),
           colors.HexColor("#b28655"), colors.HexColor("#4e7d73"))


def comparison_bars(rows: list[tuple[str, Decimal]], *, title: str,
                    unit: str) -> Drawing | None:
    """Zero-based comparison of compatible positive figures, up to five rows."""
    if not 2 <= len(rows) <= 5 or any(value < 0 for _, value in rows):
        return None
    maximum = max(value for _, value in rows)
    if maximum <= 0:
        return None
    height = 47 + len(rows) * 44
    drawing = Drawing(WIDTH, height)
    drawing.add(Rect(0, 0, WIDTH, height, rx=9, ry=9, fillColor=PALE, strokeColor=None))
    drawing.add(String(16, height - 23, title.upper(), fontName="Helvetica-Bold",
                       fontSize=8.5, fillColor=TEAL))
    drawing.add(String(WIDTH - 16, height - 23, unit, textAnchor="end",
                       fontSize=7.7, fillColor=MUTED))
    for index, (label, value) in enumerate(rows):
        y = height - 51 - index * 44
        drawing.add(String(17, y + 13, label[:32].upper(), fontName="Helvetica-Bold",
                           fontSize=8, fillColor=NAVY))
        drawing.add(String(WIDTH - 17, y + 13, f"{value:,.2f}", textAnchor="end",
                           fontName="Helvetica-Bold", fontSize=9, fillColor=PALETTE[index]))
        drawing.add(Rect(17, y - 1, WIDTH - 34, 8, rx=4, ry=4,
                              fillColor=colors.HexColor("#e0e9ec"), strokeColor=None))
        drawing.add(Rect(17, y - 1, float(value / maximum) * (WIDTH - 34), 8, rx=4, ry=4,
                              fillColor=PALETTE[index], strokeColor=None))
    return drawing


def signed_comparison_bars(rows: list[tuple[str, Decimal]], *, title: str,
                           unit: str) -> Drawing | None:
    """Shared zero axis makes a loss-to-profit reversal visible without distortion."""
    if not 2 <= len(rows) <= 6 or not any(value < 0 for _, value in rows):
        return None
    maximum = max(abs(value) for _, value in rows)
    if maximum == 0:
        return None
    height = 50 + len(rows) * 42
    drawing = Drawing(WIDTH, height)
    drawing.add(Rect(0, 0, WIDTH, height, rx=9, ry=9,
                     fillColor=PALE, strokeColor=None))
    drawing.add(String(16, height - 22, title.upper(), fontName="Helvetica-Bold",
                       fontSize=8.5, fillColor=TEAL))
    drawing.add(String(WIDTH - 16, height - 22, unit, textAnchor="end",
                       fontSize=7.7, fillColor=MUTED))
    axis, half_width = 271, 118
    drawing.add(Line(axis, 12, axis, height - 33, strokeColor=AMBER,
                     strokeWidth=1, strokeDashArray=[2, 3]))
    for index, (label, value) in enumerate(rows):
        y = height - 49 - index * 42
        drawing.add(String(16, y + 5, label[:31], fontName="Helvetica-Bold",
                           fontSize=8, fillColor=NAVY))
        extent = float(abs(value) / maximum) * half_width
        drawing.add(Rect(axis - extent if value < 0 else axis, y, extent, 9,
                         rx=3, ry=3, fillColor=AMBER if value < 0 else TEAL,
                         strokeColor=None))
        drawing.add(String(WIDTH - 16, y + 4, f"{value:+,.2f}",
                           textAnchor="end", fontName="Helvetica-Bold",
                           fontSize=8.5, fillColor=NAVY))
    return drawing


def paired_metric_trends(rows: list[tuple[str, int, int, Decimal, Decimal]],
                         *, title: str) -> Drawing | None:
    """Show two displayed percentages and their signed percentage-point change."""
    if not 1 <= len(rows) <= 5 or any(min(prior, current) < 0
                                       for _, _, _, prior, current in rows):
        return None
    maximum = max(max(prior, current) for _, _, _, prior, current in rows)
    if maximum <= 0:
        return None
    height = 32 + len(rows) * 75
    drawing = Drawing(WIDTH, height)
    drawing.add(String(0, height - 13, title.upper(), fontName="Helvetica-Bold",
                       fontSize=8.5, fillColor=TEAL))
    bar_x, bar_w = 67, WIDTH - 145
    for index, (name, prior_year, year, prior, current) in enumerate(rows):
        top = height - 37 - index * 75
        delta = current - prior
        drawing.add(String(0, top + 6, name.upper(), fontName="Helvetica-Bold",
                           fontSize=8.3, fillColor=NAVY))
        drawing.add(String(WIDTH - 2, top + 6, f"{delta:+.2f} pp", textAnchor="end",
                           fontName="Helvetica-Bold", fontSize=8.5,
                           fillColor=TEAL if delta >= 0 else AMBER))
        for offset, yy, value, fill in ((0, prior_year, prior, NAVY),
                                        (19, year, current, TEAL)):
            y = top - 16 - offset
            drawing.add(String(0, y + 2, str(yy), fontSize=7.6, fillColor=MUTED))
            drawing.add(Rect(bar_x, y, bar_w, 8, rx=4, ry=4,
                                  fillColor=PALE, strokeColor=None))
            drawing.add(Rect(bar_x, y, float(value / maximum) * bar_w, 8, rx=4, ry=4,
                                  fillColor=fill, strokeColor=None))
            drawing.add(String(WIDTH - 2, y + 1, f"{value:.2f}%", textAnchor="end",
                               fontName="Helvetica-Bold", fontSize=7.8, fillColor=NAVY))
        if index < len(rows) - 1:
            drawing.add(Line(0, top - 51, WIDTH, top - 51,
                             strokeColor=RULE, strokeWidth=.7))
    return drawing


def cash_flow_columns(rows: list[tuple[str, int, Decimal, int]], *,
                      title: str, unit: str, divisor: Decimal = Decimal(1)) -> Drawing | None:
    """Common-zero grouped columns; never independently rescale issuers."""
    if not 2 <= len(rows) <= 10 or any(value < 0 for _, _, value, _ in rows):
        return None
    maximum = max(value for _, _, value, _ in rows)
    if maximum <= 0:
        return None
    height = 205
    drawing = Drawing(WIDTH, height)
    drawing.add(String(0, height - 12, title.upper(), fontName="Helvetica-Bold",
                       fontSize=8.5, fillColor=TEAL))
    drawing.add(String(WIDTH, height - 12, unit, textAnchor="end",
                       fontSize=7.5, fillColor=MUTED))
    baseline, chart_height = 37, 120
    drawing.add(Line(17, baseline, WIDTH - 17, baseline,
                     strokeColor=RULE, strokeWidth=1))
    slot = (WIDTH - 34) / len(rows)
    width = min(42, slot * .56)
    for index, (name, year, value, palette_index) in enumerate(rows):
        cx = 17 + slot * (index + .5)
        bar_height = float(value / maximum) * chart_height
        fill = PALETTE[palette_index % len(PALETTE)]
        drawing.add(Rect(cx - width / 2, baseline, width, bar_height, rx=5, ry=5,
                              fillColor=fill, strokeColor=None))
        drawing.add(String(cx, baseline + bar_height + 7,
                           f"{value / divisor:,.2f}", textAnchor="middle",
                           fontName="Helvetica-Bold", fontSize=7.8, fillColor=NAVY))
        drawing.add(String(cx, baseline - 15, f"{name[:7]} {str(year)[-2:]}",
                           textAnchor="middle", fontSize=7.2, fillColor=MUTED))
    return drawing


def liquidity_benchmark(rows: list[tuple[str, Decimal]], *, year: int
                        ) -> Drawing | None:
    """Plot current ratios against a labeled 1x coverage reference."""
    if not 1 <= len(rows) <= 5 or any(value < 0 for _, value in rows):
        return None
    upper = max(Decimal("1.5"), max(value for _, value in rows) * Decimal("1.15"))
    height = 49 + len(rows) * 37
    drawing = Drawing(WIDTH, height)
    drawing.add(String(0, height - 12, f"CURRENT RATIO / FY{year}",
                       fontName="Helvetica-Bold", fontSize=8.5, fillColor=TEAL))
    x0, x1 = 132, WIDTH - 64
    threshold = x0 + float(Decimal(1) / upper) * (x1 - x0)
    drawing.add(Line(threshold, 12, threshold, height - 29,
                     strokeColor=AMBER, strokeWidth=1.2, strokeDashArray=[3, 3]))
    drawing.add(String(threshold + 3, height - 27, "1x reference",
                       fontSize=6.7, fillColor=AMBER))
    for index, (name, value) in enumerate(rows):
        y = height - 48 - index * 37
        x = x0 + float(value / upper) * (x1 - x0)
        drawing.add(String(0, y + 2, name[:20].upper(),
                           fontName="Helvetica-Bold", fontSize=8, fillColor=NAVY))
        drawing.add(Line(x0, y, x1, y, strokeColor=RULE, strokeWidth=4))
        drawing.add(Line(x0, y, x, y, strokeColor=PALETTE[index % len(PALETTE)],
                         strokeWidth=4))
        drawing.add(Circle(x, y, 5, fillColor=PALETTE[index % len(PALETTE)],
                           strokeColor=colors.white, strokeWidth=1))
        drawing.add(String(WIDTH - 1, y + 2, f"{value:.2f}x", textAnchor="end",
                           fontName="Helvetica-Bold", fontSize=8.5, fillColor=NAVY))
    return drawing


def reconciled_waterfall(start: Decimal, changes: list[tuple[str, Decimal]],
                         end: Decimal, *, prior_year: int, current_year: int,
                         title: str, unit: str) -> Drawing | None:
    """Draw an exact source-validated accounting bridge, never a causal claim."""
    if not 2 <= len(changes) <= 5 or start + sum(
            (amount for _, amount in changes), Decimal(0)) != end:
        return None
    levels = [Decimal(0), start, end]
    running = start
    for _, change in changes:
        running += change
        levels.append(running)
    low, high = min(levels), max(levels)
    if low == high:
        return None
    height = 236
    drawing = Drawing(WIDTH, height)
    drawing.add(String(0, height - 12, title.upper(), fontName="Helvetica-Bold",
                       fontSize=8.5, fillColor=TEAL))
    drawing.add(String(WIDTH, height - 12, unit, textAnchor="end",
                       fontSize=7.5, fillColor=MUTED))
    plot_bottom, plot_top = 64, height - 42
    pad = (high - low) * Decimal("0.12")
    lower, upper = low - pad, high + pad
    def y(value: Decimal) -> float:
        return plot_bottom + float((value - lower) / (upper - lower)) * (plot_top - plot_bottom)
    zero = y(Decimal(0))
    drawing.add(Line(11, zero, WIDTH - 11, zero, strokeColor=RULE, strokeWidth=1))
    bars = [(f"FY{prior_year}", Decimal(0), start, NAVY)]
    running = start
    for label, change in changes:
        bars.append((label, running, running + change, TEAL if change >= 0 else AMBER))
        running += change
    bars.append((f"FY{current_year}", Decimal(0), end, NAVY))
    slot = WIDTH / len(bars)
    bar_w = min(44, slot * .56)
    for index, (label, before, after, fill) in enumerate(bars):
        cx = slot * (index + .5)
        y0, y1 = y(before), y(after)
        drawing.add(Rect(cx - bar_w / 2, min(y0, y1), bar_w,
                         max(abs(y1 - y0), 1.3), fillColor=fill, strokeColor=None))
        amount = after if index in {0, len(bars) - 1} else after - before
        drawing.add(String(cx, min(plot_top + 4, max(y0, y1) + 5), f"{amount:+,.0f}",
                           textAnchor="middle", fontName="Helvetica-Bold",
                           fontSize=7.5, fillColor=NAVY))
        lines = wrap(label, width=15, break_long_words=True, break_on_hyphens=False)
        if len(lines) > 3:
            lines = [*lines[:2], " ".join(lines[2:])[:13] + "..."]
        for line_index, line in enumerate(lines[:3]):
            drawing.add(String(cx, 47 - 10 * line_index, line,
                               textAnchor="middle", fontSize=6.9, fillColor=MUTED))
        if index < len(bars) - 1:
            drawing.add(Line(cx + bar_w / 2, y(after), cx + slot - bar_w / 2,
                             y(after), strokeColor=RULE, strokeWidth=.7,
                             strokeDashArray=[2, 2]))
    drawing.add(String(0, 7, "Accounting reconciliation; not evidence of economic causation.",
                       fontSize=7.2, fillColor=MUTED))
    return drawing


def paired_margin_slope(rows: list[tuple[str, int, int, Decimal, Decimal]],
                        *, title: str) -> Drawing | None:
    """Common-scale two-period comparison for distinct validated percentage metrics."""
    if not 2 <= len(rows) <= 4 or any(first < 0 or second < 0
                                       for _, _, _, first, second in rows):
        return None
    maximum = max(max(first, second) for _, _, _, first, second in rows)
    if maximum <= 0:
        return None
    height = 175
    drawing = Drawing(WIDTH, height)
    drawing.add(String(0, height - 12, title.upper(), fontName="Helvetica-Bold",
                       fontSize=8.5, fillColor=TEAL))
    x0, x1 = 130, WIDTH - 105
    bottom, top = 30, height - 39
    def y(value: Decimal) -> float:
        return bottom + float(value / (maximum * Decimal("1.15"))) * (top - bottom)
    drawing.add(Line(x0, bottom, x0, top, strokeColor=RULE, strokeWidth=.7))
    drawing.add(Line(x1, bottom, x1, top, strokeColor=RULE, strokeWidth=.7))
    for index, (label, prior_year, year, prior, current) in enumerate(rows):
        color = PALETTE[index % len(PALETTE)]
        drawing.add(Line(x0, y(prior), x1, y(current), strokeColor=color,
                         strokeWidth=2))
        for x, value in ((x0, prior), (x1, current)):
            drawing.add(Circle(x, y(value), 3.5, fillColor=color, strokeColor=colors.white))
        drawing.add(String(2, y(prior) - 2, label[:21], fontSize=7.6,
                           fillColor=NAVY))
        drawing.add(String(WIDTH - 2, y(current) - 2, f"{current:.2f}%",
                           textAnchor="end", fontName="Helvetica-Bold",
                           fontSize=7.7, fillColor=NAVY))
    drawing.add(String(x0, 11, str(rows[0][1]), textAnchor="middle",
                       fontSize=7.5, fillColor=MUTED))
    drawing.add(String(x1, 11, str(rows[0][2]), textAnchor="middle",
                       fontSize=7.5, fillColor=MUTED))
    return drawing
