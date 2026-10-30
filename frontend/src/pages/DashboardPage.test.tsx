import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { getCompanyCatalog, getFinancialReports } from "../api";
import type { CompanyCatalogEntry, FinancialReportJob, YearCoverage } from "../types";
import { DashboardPage } from "./DashboardPage";

vi.mock("../api", () => ({
  getCompanyCatalog: vi.fn(),
  getFinancialReports: vi.fn(),
}));

function coverage(year: number, overrides: Partial<YearCoverage> = {}): YearCoverage {
  return {
    fiscal_year: year, document_ids: [], indexed_document_count: 0,
    verified_fact_count: 0, validated_knowledge_fact_count: 0,
    cached_statement_types: [], readiness: "no_indexed_report", ...overrides,
  };
}

const companies: CompanyCatalogEntry[] = [{
  company_id: "airbus", name: "Airbus", has_profile: true,
  industry: null, headquarters: null, description: null,
  years: [
    coverage(2025, { indexed_document_count: 1, validated_knowledge_fact_count: 13, readiness: "validated_knowledge" }),
    coverage(2024, { validated_knowledge_fact_count: 8, readiness: "validated_knowledge" }),
  ],
}, {
  company_id: "safran", name: "Safran", has_profile: true,
  industry: null, headquarters: null, description: null,
  years: [coverage(2025, { indexed_document_count: 1, readiness: "indexed_only" })],
}];

const report: FinancialReportJob = {
  report_id: "report-1", request: { report_type: "single_company", company_ids: ["airbus"], fiscal_years: [2025] },
  status: "completed", attempt_count: 1, max_attempts: 3,
  created_at: "2026-10-30T08:30:00Z", updated_at: "2026-10-30T08:35:00Z",
  commentary_source: null, error_code: null, error_message: null, download_url: "/reports/report-1/download",
};

function renderPage(initialCompanies: CompanyCatalogEntry[] = companies) {
  return render(<MemoryRouter><DashboardPage companies={initialCompanies} documents={[]}
    backendStatus="online" loading={false} /></MemoryRouter>);
}

describe("Dashboard research desk", () => {
  beforeEach(() => {
    vi.mocked(getCompanyCatalog).mockResolvedValue(companies);
    vi.mocked(getFinancialReports).mockResolvedValue([report]);
  });
  afterEach(() => { cleanup(); vi.resetAllMocks(); });

  it("separates validated comparative data from standalone PDF coverage", async () => {
    renderPage();
    expect(await screen.findByRole("table", { name: "Company and fiscal-year coverage" })).toBeTruthy();
    const comparisonLinks = screen.getAllByRole("link", { name: /Airbus FY2024: Validated data/ });
    expect(comparisonLinks[0].getAttribute("href")).toBe("/analysis?company=airbus&year=2024");
    expect(comparisonLinks[0].getAttribute("aria-label")).toContain("no standalone PDF");
    expect(screen.getByLabelText("Research coverage summary").textContent).toContain("2 indexed reports");
  });

  it("directs indexed-only periods to validation without claiming facts are verified", async () => {
    renderPage();
    const indexedLinks = await screen.findAllByRole("link", { name: /Safran FY2025: PDF indexed/ });
    expect(indexedLinks[0].getAttribute("href")).toBe("/analysis?company=safran&year=2025");
    expect(screen.getByRole("heading", { name: "Ready for validation" })).toBeTruthy();
    expect(screen.getByLabelText("Research coverage summary").textContent).toContain("2 company-years with validated data");
  });

  it("refreshes coverage when reopened and shows durable recent reports", async () => {
    renderPage([]);
    await waitFor(() => expect(screen.getByRole("heading", { name: "Safran" })).toBeTruthy());
    expect(getCompanyCatalog).toHaveBeenCalledOnce();
    expect(await screen.findByRole("heading", { name: "Recent reports" })).toBeTruthy();
    await waitFor(() => expect(screen.getByText("FY 2025", { selector: "p" })).toBeTruthy());
    expect(screen.getByRole("link", { name: "View all" }).getAttribute("href")).toBe("/reports");
  });

  it("offers a clear empty state and keeps workflow navigation", async () => {
    vi.mocked(getCompanyCatalog).mockResolvedValue([]);
    vi.mocked(getFinancialReports).mockResolvedValue([]);
    renderPage([]);
    expect(await screen.findByText("No reports in the research desk yet.")).toBeTruthy();
    expect(screen.getByRole("link", { name: "Go to Documents" }).getAttribute("href")).toBe("/documents");
    expect(screen.getByRole("navigation", { name: "Research workflow" })).toBeTruthy();
  });
});
