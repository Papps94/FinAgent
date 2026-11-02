import type {
  AnalysisMeasure,
  CalculatedMetric,
  DataStatus,
  FinancialObservation,
} from "../../types";

export type AnalysisDatum = FinancialObservation | CalculatedMetric;

export const metricOrder: AnalysisMeasure[] = [
  "revenue",
  "operating_profit",
  "net_income",
  "total_assets",
  "total_equity",
  "equity_attributable_to_owners",
  "revenue_growth",
  "operating_margin",
  "net_margin",
  "current_assets",
  "current_liabilities",
  "operating_cash_flow",
  "current_ratio",
  "operating_cash_flow_margin",
];

export const metricLabels: Record<AnalysisMeasure, string> = {
  revenue: "Revenue",
  operating_profit: "Operating profit",
  net_income: "Net income",
  total_assets: "Total assets",
  total_equity: "Total equity",
  equity_attributable_to_owners: "Equity attributable to owners",
  revenue_growth: "Revenue growth",
  operating_margin: "Operating margin",
  net_margin: "Net margin",
  current_assets: "Current assets",
  current_liabilities: "Current liabilities",
  operating_cash_flow: "Operating cash flow",
  current_ratio: "Current ratio",
  operating_cash_flow_margin: "Operating cash flow margin",
};

export function datumMeasure(datum: AnalysisDatum): AnalysisMeasure {
  return "concept" in datum ? datum.concept : datum.metric_name;
}

export function datumKey(companyId: string, year: number, measure: AnalysisMeasure) {
  return `${companyId}|${year}|${measure}`;
}

export function statusLabel(status: DataStatus): string {
  const labels: Record<DataStatus, string> = {
    available: "Available",
    missing: "Missing",
    ambiguous: "Needs review",
    invalid: "Invalid",
    not_comparable: "Not comparable",
  };
  return labels[status];
}

export function statusClasses(status: DataStatus): string {
  if (status === "available") return "bg-emerald-50 text-emerald-700";
  if (status === "not_comparable") return "bg-violet-50 text-violet-700";
  if (status === "ambiguous") return "bg-amber-50 text-amber-700";
  return "bg-slate-100 text-slate-600";
}

export function readableIssue(issue: string): string {
  return issue.replace(/^[a-z_]+:\s*/, "").replaceAll("_", " ");
}

function decimal(value: string, maximumFractionDigits: number): string {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return value;
  return new Intl.NumberFormat("en-GB", {
    maximumFractionDigits,
    minimumFractionDigits: 0,
  }).format(parsed);
}

export function formatDatum(datum: AnalysisDatum): string {
  if (datum.status !== "available" || datum.value === null) return "Unavailable";
  if (!("concept" in datum)) return `${decimal(datum.value, 2)}${datum.unit === "ratio" ? "x" : "%"}`;
  const suffix = { unit: "", thousand: "k", million: "m", billion: "bn" }[
    datum.scale ?? "unit"
  ];
  return `${datum.currency ?? ""} ${decimal(datum.value, 2)}${suffix}`.trim();
}

export function chartValue(datum: AnalysisDatum): number | null {
  if (datum.status !== "available" || datum.value === null) return null;
  const parsed = Number(datum.value);
  if (!Number.isFinite(parsed)) return null;
  if (!("concept" in datum)) return parsed;
  if (datum.normalized_value === null) return null;
  const normalized = Number(datum.normalized_value);
  return Number.isFinite(normalized) ? normalized / 1_000_000 : null;
}

export function chartUnit(measure: AnalysisMeasure): string {
  if (measure === "current_ratio") return "x";
  return measure === "revenue_growth" ||
    measure === "operating_margin" ||
    measure === "net_margin" ||
    measure === "operating_cash_flow_margin"
    ? "%"
    : "currency, millions";
}
