import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { getAnalysisStatements } from "../../api";
import { StatementExplorer, formatReportedDecimal } from "./StatementExplorer";
import type { StatementView } from "../../types";

vi.mock("../../api", () => ({ getAnalysisStatements: vi.fn() }));
afterEach(cleanup);
it("formats decimal source values without rounding or grouping fractional digits", () => {
  expect(formatReportedDecimal("123456789012345678.123456")).toBe("123,456,789,012,345,678.123456");
  expect(formatReportedDecimal("-1234.50")).toBe("-1,234.50");
});
const statement: StatementView = {
  statement_id: "one", company: "Example", reporting_year: 2025, source_filename: "report.pdf",
  statement_type: "consolidated_income_statement", statement_title: "Consolidated income statement",
  accounting_basis: "unknown", consolidation_scope: "consolidated", validation_status: "review_required",
  validation_issues: ["accounting_basis_unverified"], default_currency: "EUR", default_scale: "millions",
  coverage: { extracted_numeric_rows: 1, candidate_numeric_rows: 2, omitted_rows: ["Omitted source row"] },
  evidence_spans: [{ evidence_span_id: "e1", page_start: 2, page_end: 2, exact_text: "Income 210 190", chunk_id: "chunk-one" }],
  measures: [{ reported_measure_id: "m1", original_label: "Income", row_order: 1, presentation: "reported", attribution: "owners", unit_label: null, validation_status: "validated", validation_issues: [], values: [
    { fiscal_year: 2025, column_index: 0, parsed_decimal: "210", currency: "EUR", scale: "millions", validation_status: "validated", validation_issues: [], evidence_span_id: "e1" },
    { fiscal_year: 2024, column_index: 1, parsed_decimal: "190", currency: "EUR", scale: "millions", validation_status: "review_required", validation_issues: ["column_ambiguous"], evidence_span_id: "e1" },
  ] }],
};
const props = { companies: [{ id: "example", name: "Example" }], years: [2025] };
it("shows only validated values, exact provenance, comparative columns and review details", async () => {
  vi.mocked(getAnalysisStatements).mockResolvedValue({ statements: [statement] });
  render(<StatementExplorer {...props} />);
  expect(await screen.findByText("210")).toBeTruthy();
  expect(screen.queryByText("190")).toBeNull();
  expect(screen.getByText("Needs review")).toBeTruthy();
  expect(screen.getByText("Income 210 190")).toBeTruthy();
  expect(screen.getByText("How to read these statements")).toBeTruthy();
  expect(screen.getByRole("region", { name: "Consolidated income statement table" })).toBeTruthy();
  expect(screen.getByText("Pages 2–2")).toBeTruthy();
  expect(screen.getByText("accounting_basis_unverified")).toBeTruthy();
  expect(screen.getAllByRole("columnheader").map(node => node.textContent)).toEqual(["Reported measure", "2025", "2024", "Evidence"]);
  fireEvent.click(screen.getByRole("button", { name: "Balance sheet" }));
  expect(screen.getByText(/No stored statement/)).toBeTruthy();
  expect(getAnalysisStatements).toHaveBeenCalledWith("example", 2025);
});
it("has an independent read-only retry on load failure", async () => {
  vi.mocked(getAnalysisStatements).mockRejectedValueOnce(new Error("failure")).mockResolvedValue({ statements: [] });
  render(<StatementExplorer {...props} />);
  expect(await screen.findByRole("alert")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Retry statements" }));
  expect(await screen.findByText(/No stored statement/)).toBeTruthy();
});
