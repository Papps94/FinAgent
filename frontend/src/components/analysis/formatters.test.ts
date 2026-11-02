import { describe, expect, it } from "vitest";

import type { CalculatedMetric, FinancialObservation } from "../../types";
import { chartUnit, formatDatum, metricLabels, metricOrder, readableIssue } from "./formatters";

const operatingProfit: FinancialObservation = {
  observation_id: "airbus-2025-operating-profit",
  company_id: "airbus",
  company: "Airbus",
  fiscal_year: 2025,
  concept: "operating_profit",
  label: "Operating profit",
  status: "available",
  value: "6082",
  normalized_value: "6082000000",
  currency: "EUR",
  scale: "million",
  accounting_basis: "ifrs",
  consolidation_scope: "consolidated",
  attribution_scope: "not_applicable",
  fiscal_period: null,
  fact_id: "fact-operating-profit",
  verification_status: "verified",
  source_ids: ["S1"],
  issues: [],
};

const operatingMargin: CalculatedMetric = {
  metric_id: "airbus-2025-operating-margin",
  company_id: "airbus",
  company: "Airbus",
  fiscal_year: 2025,
  metric_name: "operating_margin",
  label: "Operating margin",
  accounting_basis: "ifrs",
  consolidation_scope: "consolidated",
  status: "available",
  value: "8.284",
  unit: "percent",
  formula: "operating profit / revenue * 100",
  formula_version: "1.0",
  input_fact_ids: ["fact-operating-profit", "fact-revenue"],
  source_ids: ["S1", "S2"],
  issues: [],
};

describe("analysis formatters", () => {
  it("orders and labels the optional operating measures", () => {
    expect(metricOrder).toContain("operating_profit");
    expect(metricOrder).toContain("equity_attributable_to_owners");
    expect(metricOrder).toContain("operating_margin");
    expect(metricLabels.equity_attributable_to_owners).toBe(
      "Equity attributable to owners",
    );
    expect(metricOrder).toContain("current_ratio");
    expect(metricOrder).toContain("operating_cash_flow_margin");
  });

  it("formats operating facts as currency and operating margin as percent", () => {
    expect(formatDatum(operatingProfit)).toBe("EUR 6,082m");
    expect(formatDatum(operatingMargin)).toBe("8.28%");
    expect(chartUnit("operating_margin")).toBe("%");
    expect(formatDatum({ ...operatingMargin, metric_name: "current_ratio", unit: "ratio", value: "1.5" })).toBe("1.5x");
    expect(chartUnit("current_ratio")).toBe("x");
  });

  it("presents validation issues without changing the underlying status or source data", () => {
    expect(readableIssue("missing_input: required input 'prior_revenue' is missing")).toBe(
      "required input 'prior revenue' is missing",
    );
    expect(readableIssue("No matching persisted fact")).toBe("No matching persisted fact");
  });
});
