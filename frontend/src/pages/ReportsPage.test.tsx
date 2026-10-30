import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  createFinancialReport, getAnalysisOptions, getFinancialReport, getFinancialReports, getCompanyCatalog,
  getModelCatalog, retryFinancialReport,
} from "../api";
import type { AnalysisOptionsResponse, FinancialReportJob } from "../types";
import { ReportsPage } from "./ReportsPage";

vi.mock("../api", () => ({
  createFinancialReport: vi.fn(), getAnalysisOptions: vi.fn(),
  getFinancialReport: vi.fn(), getModelCatalog: vi.fn(), retryFinancialReport: vi.fn(),
  getFinancialReports: vi.fn().mockResolvedValue([]),
  getCompanyCatalog: vi.fn().mockResolvedValue([]),
  financialReportDownloadUrl: (id: string) => `/api/reports/${id}/download`,
}));

const options: AnalysisOptionsResponse = {
  companies: [
    { company_id: "airbus", name: "Airbus", fiscal_years: [2024, 2025] },
    { company_id: "safran", name: "Safran", fiscal_years: [2025] },
  ],
  metrics: [], accounting_bases: ["ifrs"], consolidation_scopes: ["consolidated"],
};

const queued: FinancialReportJob = {
  report_id: "11111111-1111-4111-8111-111111111111",
  request: { report_type: "single_company", company_ids: ["airbus"], fiscal_years: [2025] },
  status: "queued", attempt_count: 0, max_attempts: 3,
  created_at: "2025-01-01T00:00:00Z", updated_at: "2025-01-01T00:00:00Z",
  commentary_source: null, error_code: null, error_message: null, download_url: null,
  commentary_attempted: null, commentary_accepted: null, commentary_fallback_reason: null,
};

beforeEach(() => {
  vi.mocked(getFinancialReports).mockResolvedValue([]);
  vi.mocked(getCompanyCatalog).mockResolvedValue([]);
  vi.mocked(getAnalysisOptions).mockResolvedValue(options);
  vi.mocked(getModelCatalog).mockResolvedValue({
    models: [{ id: "gpt-6-sol", label: "GPT-6 Sol", verified: true,
      reasoning_efforts: ["low", "medium", "high", "xhigh"] }],
    default_model: "gpt-6-sol", report_model: null, report_reasoning_effort: null,
    verification_available: true,
  });
  vi.mocked(createFinancialReport).mockResolvedValue(queued);
  vi.mocked(getFinancialReport).mockResolvedValue({ ...queued, status: "completed", attempt_count: 1,
    download_url: `/reports/${queued.report_id}/download` });
});
afterEach(() => { cleanup(); vi.resetAllMocks(); });

describe("Financial Reports page", () => {
  it("reopens a completed job from durable recent history after a page mount", async () => {
    vi.mocked(getFinancialReports).mockResolvedValue([{ ...queued, status: "completed", attempt_count: 1,
      download_url: `/reports/${queued.report_id}/download` }]);
    render(<ReportsPage />);
    expect(await screen.findByRole("link", { name: "Download PDF" })).toBeTruthy();
    expect(screen.getByRole("button", { name: /airbus · FY 2025/ })).toBeTruthy();
    expect(getFinancialReport).not.toHaveBeenCalled();
  });
  it("generates a single-company report and offers a PDF download", async () => {
    render(<ReportsPage />);
    await screen.findByLabelText("Research model");
    fireEvent.click(await screen.findByRole("button", { name: "Generate Report" }));
    await waitFor(() => expect(createFinancialReport).toHaveBeenCalledWith({
      report_type: "single_company", company_ids: ["airbus"], fiscal_years: [2025],
      analytical_brief: "", model: "gpt-6-sol", reasoning_effort: "medium",
    }));
    const link = await screen.findByRole("link", { name: "Download PDF" });
    expect(link.getAttribute("href")).toBe(`/api/reports/${queued.report_id}/download`);
  });

  it("requires two companies in comparison mode and permits multiple years", async () => {
    render(<ReportsPage />);
    await screen.findByText("Airbus");
    await screen.findByLabelText("Research model");
    fireEvent.click(screen.getByLabelText("Company comparison"));
    expect((screen.getByRole("button", { name: "Generate Report" }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(screen.getByLabelText("Safran"));
    fireEvent.click(screen.getByLabelText("2024"));
    fireEvent.click(screen.getByRole("button", { name: "Generate Report" }));
    await waitFor(() => expect(createFinancialReport).toHaveBeenCalledWith({
      report_type: "company_comparison", company_ids: ["airbus", "safran"], fiscal_years: [2024, 2025],
      analytical_brief: "", model: "gpt-6-sol", reasoning_effort: "medium",
    }));
  });

  it("shows a failure and supports an explicit retry", async () => {
    vi.mocked(getFinancialReport).mockResolvedValue({ ...queued, status: "failed",
      error_message: "The report could not be generated safely.", attempt_count: 1 });
    vi.mocked(retryFinancialReport).mockResolvedValue({ ...queued, status: "queued", attempt_count: 1 });
    render(<ReportsPage />);
    fireEvent.click(await screen.findByRole("button", { name: "Generate Report" }));
    expect((await screen.findByRole("alert")).textContent).toContain("could not be generated safely");
    vi.mocked(getFinancialReport).mockResolvedValue({ ...queued, status: "completed", attempt_count: 2,
      download_url: `/reports/${queued.report_id}/download` });
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() => expect(retryFinancialReport).toHaveBeenCalledWith(queued.report_id));
  });

  it("shows accepted AI commentary provenance", async () => {
    vi.mocked(getFinancialReport).mockResolvedValue({ ...queued, status: "completed",
      commentary_source: "ai_interpretation", commentary_attempted: true,
      commentary_accepted: true, commentary_fallback_reason: null });
    render(<ReportsPage />);
    fireEvent.click(await screen.findByRole("button", { name: "Generate Report" }));
    expect((await screen.findByLabelText("Commentary provenance")).textContent)
      .toContain("AI interpretation accepted after validation");
  });

  it("shows a safe deterministic fallback reason", async () => {
    vi.mocked(getFinancialReport).mockResolvedValue({ ...queued, status: "completed",
      commentary_source: "deterministic_fallback", commentary_attempted: false,
      commentary_accepted: false, commentary_fallback_reason: "item_limit" });
    render(<ReportsPage />);
    fireEvent.click(await screen.findByRole("button", { name: "Generate Report" }));
    expect((await screen.findByLabelText("Commentary provenance")).textContent)
      .toContain("exceeded the commentary item limit");
  });

  it("sends the analytical brief and selected model settings to report generation", async () => {
    render(<ReportsPage />);
    await screen.findByLabelText("Research model");
    fireEvent.change(screen.getByLabelText("Analytical brief"), {
      target: { value: "Investigate cash conversion and the earnings reversal." },
    });
    fireEvent.change(screen.getByLabelText("Reasoning effort"), {
      target: { value: "high" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Generate Report" }));
    await waitFor(() => expect(createFinancialReport).toHaveBeenCalledWith(
      expect.objectContaining({
        analytical_brief: "Investigate cash conversion and the earnings reversal.",
        model: "gpt-6-sol", reasoning_effort: "high",
      }),
    ));
  });
});
