# Signal Ledger V2 — FinAgent visual concept

This is a standalone design proposal. It does not load FinAgent APIs, run financial calculations, or change the application. The responsive [HTML concept](concept.html) includes Overview, Financial Analysis, AI Assistant, Financial Reports, Companies, and Documents. The [desktop](desktop-overview.svg) and [mobile](mobile-overview.svg) SVGs are static overview previews, **not browser screenshots**.

## Direction

Signal Ledger V2 keeps FinAgent's marine-and-teal financial identity but moves away from the traditional report/editorial feel. A single dark **coverage signal** is the visual anchor; the rest of the workspace is quiet, dense, and built for investigation. The refined signal now visualizes actual coverage states rather than a decorative trend line. Chart and evidence components have visible data-quality states.

| Role | Token |
| --- | --- |
| Deep marine | `#102b3a` |
| Mineral teal | `#117c82` |
| Signal blue | `#5477c9` |
| Review copper | `#ad6c41` |
| Ice canvas | `#edf3f5` |
| Ink | `#102d3c` |

Typography pairs **Instrument Sans** for interface and reading with **IBM Plex Mono** for tabular numerals and compact financial evidence. Density varies by function: generous breathing room around decisions, tighter spacing for data tables and provenance. Rounded surfaces are selective, not a universal card treatment.

## Interaction intent

- Overview: research continuity, coverage, and direct routes into Documents, Analysis, Assistant, and Reports.
- Analysis: company/year selection, explicit Run Analysis, availability status, comparison visualization, and source-to-metric trail. The implemented version would retain resolve-missing-data and statement/ratio views.
- Assistant: persistent conversations, model and reasoning settings, cited Markdown answer, tool trace, and source rail.
- Reports: analytical brief, scope and model settings, background generation, resumable jobs, and download.
- Documents and Companies: indexing and validated-knowledge readiness remain separate; missing coverage is not shown as zero.

All chart lines and bar lengths in this concept are **illustrative**, not Airbus/Safran financial values. Known coverage counts appear solely to show how real states could be presented. Any implementation must bind charts and figures to the existing validated API data and retain unavailable/non-comparable states.

The refined mockup adds a responsive coverage matrix, illustrative chart modes, citation-to-source highlighting, an expandable analysis trace, report readiness preview, and a mobile bottom navigation. Buttons for production actions show a prototype notice; they never call an API.

Open `concept.html` locally in a browser to review the responsive layout and click the six navigation items. The prototype is static; its controls demonstrate placement and visual behavior rather than executing production workflows. Automated browser screenshots could not be captured in this environment because the browser's local-file URL policy denied the preview. The static SVGs are provided for review, but should not be mistaken for browser verification.
