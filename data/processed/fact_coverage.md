# FinAgent financial fact coverage

Generated for the Phase 1 data-readiness audit on 2026-10-09.

## Scope and review standard

- Corpora: Airbus 2024, Airbus 2025, and Safran 2025.
- Extraction rules: `financial-fact-extraction-v2`.
- Retrieval window: 10 results per targeted query.
- Target facts: revenue, net income attributable to owners of the parent,
  total assets, and total equity.
- All persisted facts passed the deterministic candidate checks and were then
  reviewed against the complete table header and row in the cited source chunk.
- Exact number matching alone was not treated as proof. Review checked the year
  column order, currency and scale, IFRS/consolidated scope, fiscal period, and
  attribution.
- Any future cache regeneration, source-hash change, extraction-rule change, or
  conflicting candidate requires a new review. `verified` is a pipeline status,
  not a permanent blanket approval.

## Coverage summary

| Corpus | Retrieved chunks | Verified target facts | Ambiguous | Conflicts | Missing target facts |
|---|---:|---:|---:|---:|---:|
| Airbus 2024 | 18 | 4 | 0 | 0 | 0 |
| Airbus 2025 | 28 | 4 | 0 | 0 | 0 |
| Safran 2025 | 30 | 4 | 0 | 0 | 0 |
| **Total** | **76** | **12** | **0** | **0** | **0** |

## Reviewed facts

All values below are IFRS consolidated figures in EUR millions.

| Company | Fiscal year | Concept | Value | Attribution | PDF page(s) | Chunk | Reviewed table interpretation |
|---|---:|---|---:|---|---|---|---|
| Airbus | 2024 | Revenue | 69,230 | Not applicable | 6 | `airbus-2024-airbus-fy-2024-financial-statements-0007` | Header is 2024, 2023; selected first value from `Revenue 12 69,230 65,446`. |
| Airbus | 2024 | Net income | 4,232 | Owners of parent | 6 | `airbus-2024-airbus-fy-2024-financial-statements-0007` | Header is 2024, 2023; selected first value from the owners-of-parent net-income row. |
| Airbus | 2024 | Total assets | 129,213 | Total | 8 | `airbus-2024-airbus-fy-2024-financial-statements-0009` | Header is 2024, 2023; selected first value from the total-assets row. |
| Airbus | 2024 | Total equity | 19,696 | Total | 9 | `airbus-2024-airbus-fy-2024-financial-statements-0010` | Header is 2024, 2023; selected first value from `Total equity`, not owners-only equity. |
| Airbus | 2025 | Revenue | 73,420 | Not applicable | 4–6 | `airbus-2025-airbus-fy-2025-financial-statements-0004` | Header is 2025, 2024; selected first value from `Revenue 12 73,420 69,230`. |
| Airbus | 2025 | Net income | 5,221 | Owners of parent | 4–6 | `airbus-2025-airbus-fy-2025-financial-statements-0004` | Header is 2025, 2024; selected first value from the owners-of-parent net-income row. |
| Airbus | 2025 | Total assets | 134,939 | Total | 6–7 | `airbus-2025-airbus-fy-2025-financial-statements-0005` | Header is 2025, 2024; selected first value from the total-assets row. |
| Airbus | 2025 | Total equity | 26,184 | Total | 6–7 | `airbus-2025-airbus-fy-2025-financial-statements-0005` | Header is 2025, 2024; selected first value from `Total equity`, not owners-only equity. |
| Safran | 2025 | Revenue | 31,189 | Not applicable | 201–202 | `safran-2025-safran-2025-universal-registration-document-0328` | Header is **2024, 2025**; selected the second value from `Revenue 5.1 27,716 31,189`. |
| Safran | 2025 | Net income | 7,177 | Owners of parent | 201–202 | `safran-2025-safran-2025-universal-registration-document-0328` | Header is **2024, 2025**; selected the second value from the owners-of-parent row. |
| Safran | 2025 | Total assets | 61,814 | Total | 202–204 | `safran-2025-safran-2025-universal-registration-document-0330` | Header is **Dec. 31, 2024, Dec. 31, 2025**; selected the second value. |
| Safran | 2025 | Total equity | 15,461 | Total | 202–204 | `safran-2025-safran-2025-universal-registration-document-0330` | Header is **Dec. 31, 2024, Dec. 31, 2025**; selected the second total-equity value. |

## Metric readiness

| Metric | Current status | Reason |
|---|---|---|
| Airbus 2025 revenue growth | Available | Comparable Airbus 2024 and 2025 IFRS consolidated revenue is present. |
| Net margin | Available for Airbus 2024, Airbus 2025, and Safran 2025 | Revenue and owners-of-parent net income are present for the same period, currency, basis, and scope. Safran's IFRS result includes a material foreign-exchange gain, so it must not be described as an adjusted or recurring operating margin. |
| Operating margin | Missing | `operating_profit` is not yet an extraction target. |
| ROA | Not comparable with current facts | Extracted net income is attributable to owners, while extracted total assets have total attribution. The metric engine correctly returns `attribution_scope_mismatch`. |
| ROE | Not comparable with current facts | Extracted net income is attributable to owners, while extracted equity is total equity. Owners-attributable opening and closing equity is required. |
| Debt ratio | Missing | `total_debt` is not yet an extraction target. |
| Debt-to-equity | Missing | `total_debt` is not yet an extraction target. |
| Safran revenue growth / average-balance returns | Missing | Safran 2024 facts are not in the current corpus. |

## Quality findings and blockers

1. The initial five-result extraction window missed the Airbus 2025 balance
   sheet and Safran primary statement tables. No values were manually injected;
   the final caches were regenerated with a ten-result window.
2. The initial prompt allowed incorrect attribution and instant-period dates.
   Those candidates remained ambiguous. Version 2 now states concept-specific
   attribution, instant-date, primary-statement, and table-column rules.
3. The final target-fact set contains no unresolved candidate conflicts, but the
   current JSONL schema records pipeline verification rather than a durable
   reviewer identity. A formal approval field or separate review manifest is a
   remaining requirement before a production dashboard consumes facts without
   an accompanying audit.
4. These reports contain mojibake for some extracted currency and bullet glyphs.
   It does not affect the audited numeric values, but should be normalized in a
   later presentation-quality pass rather than altering canonical source text.
