import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { financialReportDownloadUrl, getFinancialReport, retryFinancialReport } from "../api";
import type { FinancialReportJob } from "../types";
import { ChatReportCard } from "./ChatReportCard";

vi.mock("../api", () => ({
  getFinancialReport: vi.fn(), retryFinancialReport: vi.fn(),
  financialReportDownloadUrl: vi.fn((id: string) => `/api/reports/${id}/download`),
}));

const queued: FinancialReportJob = {
  report_id: "report-1", request: { report_type: "company_comparison",
    company_ids: ["airbus", "safran"], fiscal_years: [2024, 2025],
    focus_areas: ["profitability", "cash_flow"] },
  status: "queued", attempt_count: 0, max_attempts: 3,
  created_at: "2025-01-01", updated_at: "2025-01-01", commentary_source: null,
  error_code: null, error_message: null, download_url: null,
};

describe("ChatReportCard", () => {
  afterEach(cleanup);
  beforeEach(() => {
    vi.mocked(getFinancialReport).mockReset();
    vi.mocked(retryFinancialReport).mockReset();
    vi.mocked(financialReportDownloadUrl).mockClear();
  });

  it("shows selection and polls until the PDF is downloadable", async () => {
    vi.mocked(getFinancialReport).mockResolvedValue({ ...queued, status: "completed",
      commentary_source: "ai_interpretation", report_mode: "gpt_directed", model_used: "gpt-5-mini",
      download_url: "/reports/report-1/download" });
    render(<ChatReportCard initialJob={queued} />);
    expect(screen.getByText(/Airbus & Safran/)).toBeTruthy();
    expect(screen.getByText(/Focus: profitability, cash flow/)).toBeTruthy();
    expect(screen.getByText(/Checking the latest status/)).toBeTruthy();
    expect(screen.queryByText("Queued")).toBeNull();
    await waitFor(() => expect(screen.getByRole("link", { name: "Download PDF" })).toBeTruthy(), { timeout: 2500 });
    expect(screen.getByText("Your financial report is ready. Download the PDF below.")).toBeTruthy();
    expect(screen.getByText(/Model: gpt-5-mini/)).toBeTruthy();
    expect(screen.getByText(/GPT-directed research · validated financial data/)).toBeTruthy();
    expect(screen.queryByText("Queued")).toBeNull();
    expect(screen.queryByText(/being prepared/)).toBeNull();
    expect(screen.getByRole("link", { name: "Download PDF" }).getAttribute("href"))
      .toBe("/api/reports/report-1/download");
  });

  it("shows safe failure and can retry the existing job", async () => {
    const failed: FinancialReportJob = { ...queued, status: "failed", attempt_count: 1,
      error_code: "report_failed", error_message: "Report generation failed." };
    vi.mocked(retryFinancialReport).mockResolvedValue({ ...queued, attempt_count: 1 });
    vi.mocked(getFinancialReport).mockResolvedValueOnce(failed).mockResolvedValue({ ...queued,
      status: "completed", download_url: "/reports/report-1/download" });
    render(<ChatReportCard initialJob={failed} />);
    await waitFor(() => expect(screen.getByText("Report generation failed.")).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Retry report" }));
    await waitFor(() => expect(retryFinancialReport).toHaveBeenCalledWith("report-1"));
    await waitFor(() => expect(screen.getByRole("link", { name: "Download PDF" })).toBeTruthy(), { timeout: 2500 });
    expect(screen.queryByText("Report generation failed.")).toBeNull();
  });

  it("keeps the explanation and badge in step as a queued job completes", async () => {
    vi.mocked(getFinancialReport).mockResolvedValueOnce(queued).mockResolvedValue({ ...queued,
      status: "completed", download_url: "/reports/report-1/download" });
    render(<ChatReportCard initialJob={queued} />);
    await waitFor(() => expect(screen.getByRole("status").textContent).toBe("Queued"));
    expect(screen.getByText(/being prepared/)).toBeTruthy();
    expect(screen.queryByRole("link", { name: "Download PDF" })).toBeNull();
    await waitFor(() => expect(screen.getByRole("status").textContent).toBe("Ready to download"), { timeout: 2500 });
    expect(screen.getByText("Your financial report is ready. Download the PDF below.")).toBeTruthy();
    expect(screen.queryByText(/being prepared/)).toBeNull();
  });
});
