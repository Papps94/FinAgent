import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";

import { createAnalysisRun, getAnalysisOptions, getAnalysisRun, retryAnalysisRun, getAnalysisStatements } from "../api";
import type {
  AnalysisMeasure,
  AnalysisOptionsResponse,
  AnalysisResponse,
  DataStatus,
} from "../types";
import { AnalysisPage } from "./AnalysisPage";

vi.mock("../api", async (importOriginal) => ({
  ApiError: (await importOriginal<typeof import("../api")>()).ApiError,
  createAnalysisRun: vi.fn(),
  getAnalysisRun: vi.fn(),
  getAnalysisOptions: vi.fn(),
  getCompanyCatalog: vi.fn().mockResolvedValue([]),
  getDocuments: vi.fn().mockResolvedValue([]),
  retryAnalysisRun: vi.fn(),
  getAnalysisStatements: vi.fn(),
}));

const options: AnalysisOptionsResponse = {
  companies: [
    { company_id: "airbus", name: "Airbus", fiscal_years: [2024, 2025] },
    { company_id: "safran", name: "Safran", fiscal_years: [2025] },
  ],
  metrics: [
    { key: "revenue", label: "Revenue", kind: "fact", unit: "currency" },
    { key: "operating_profit", label: "Operating profit", kind: "fact", unit: "currency" },
    { key: "net_income", label: "Net income", kind: "fact", unit: "currency" },
    { key: "total_assets", label: "Total assets", kind: "fact", unit: "currency" },
    { key: "total_equity", label: "Total equity", kind: "fact", unit: "currency" },
    {
      key: "equity_attributable_to_owners",
      label: "Equity attributable to owners",
      kind: "fact",
      unit: "currency",
    },
    { key: "revenue_growth", label: "Revenue growth", kind: "calculated", unit: "percent" },
    { key: "operating_margin", label: "Operating margin", kind: "calculated", unit: "percent" },
    { key: "net_margin", label: "Net margin", kind: "calculated", unit: "percent" },
    { key: "current_assets", label: "Current assets", kind: "fact", unit: "currency" },
    { key: "current_liabilities", label: "Current liabilities", kind: "fact", unit: "currency" },
    { key: "operating_cash_flow", label: "Operating cash flow", kind: "fact", unit: "currency" },
    { key: "current_ratio", label: "Current ratio", kind: "calculated", unit: "ratio" },
    { key: "operating_cash_flow_margin", label: "Operating cash flow margin", kind: "calculated", unit: "percent" },
  ],
  accounting_bases: ["ifrs"],
  consolidation_scopes: ["consolidated"],
};

const defaultMeasures: AnalysisMeasure[] = [
  "revenue",
  "net_income",
  "total_assets",
  "total_equity",
  "revenue_growth",
  "net_margin",
];

function response(netIncomeStatus: DataStatus = "available"): AnalysisResponse {
  const facts = [
    ["revenue", "Revenue", "73420", "73420000000", "A1"],
    ["net_income", "Net income attributable to owners", netIncomeStatus === "available" ? "4232" : null, netIncomeStatus === "available" ? "4232000000" : null, "A2"],
    ["total_assets", "Total assets", "129000", "129000000000", "A3"],
    ["total_equity", "Total equity", "19000", "19000000000", "A4"],
  ] as const;
  return {
    status: netIncomeStatus === "available" ? "complete" : "partial",
    selection: {
      company_ids: ["airbus", "safran"],
      fiscal_years: [2025],
      metrics: defaultMeasures,
      accounting_basis: "ifrs",
      consolidation_scope: "consolidated",
    },
    observations: facts.flatMap(([concept, label, value, normalizedValue, suffix]) =>
      ["airbus", "safran"].map((companyId) => ({
        observation_id: `${companyId}-${concept}`,
        company_id: companyId,
        company: companyId === "airbus" ? "Airbus" : "Safran",
        fiscal_year: 2025,
        concept,
        label,
        status: concept === "net_income" ? netIncomeStatus : "available",
        value,
        normalized_value: normalizedValue,
        currency: "EUR",
        scale: "million",
        accounting_basis: "ifrs",
        consolidation_scope: "consolidated",
        attribution_scope: concept === "net_income" ? "owners_of_parent" : "not_applicable",
        fiscal_period: null,
        fact_id: value ? `fact-${companyId}-${concept}` : null,
        verification_status: value ? "verified" : null,
        source_ids: value ? [`S${suffix}`] : [],
        issues: value ? [] : ["No reviewed fact is available for this selection."],
      })),
    ),
    calculated_metrics: ["airbus", "safran"].flatMap((companyId) => [
      {
        metric_id: `${companyId}-growth`,
        company_id: companyId,
        company: companyId === "airbus" ? "Airbus" : "Safran",
        fiscal_year: 2025,
        metric_name: "revenue_growth" as const,
        label: "Revenue growth",
        accounting_basis: "ifrs",
        consolidation_scope: "consolidated",
        status: "missing" as const,
        value: null,
        unit: "percent",
        formula: "(current - prior) / prior * 100",
        formula_version: "1",
        input_fact_ids: [],
        source_ids: [],
        issues: ["Prior period revenue is unavailable."],
      },
      {
        metric_id: `${companyId}-margin`,
        company_id: companyId,
        company: companyId === "airbus" ? "Airbus" : "Safran",
        fiscal_year: 2025,
        metric_name: "net_margin" as const,
        label: "Net margin",
        accounting_basis: "ifrs",
        consolidation_scope: "consolidated",
        status: netIncomeStatus,
        value: netIncomeStatus === "available" ? "5.7641" : null,
        unit: "percent",
        formula: "net income / revenue * 100",
        formula_version: "1",
        input_fact_ids: [],
        source_ids: netIncomeStatus === "available" ? ["SA2", "SA1"] : [],
        issues: netIncomeStatus === "available" ? [] : ["Net income is unavailable."],
      },
    ]),
    comparisons: [],
    sources: [
      {
        source_id: "SA1",
        chunk_id: "airbus-2025-001",
        source_filename: "airbus-fy-2025.pdf",
        page_numbers: [15],
        section_path: ["Consolidated financial statements", "Income statement"],
        evidence_text: "Revenue 73,420",
      },
      {
        source_id: "SA2",
        chunk_id: "airbus-2025-002",
        source_filename: "airbus-fy-2025.pdf",
        page_numbers: [16],
        section_path: ["Consolidated financial statements", "Income statement"],
        evidence_text: "Net income attributable to owners 4,232",
      },
    ],
    warnings: netIncomeStatus === "available" ? [] : [{
      code: "missing_fact",
      message: "Safran net income requires review.",
      company_id: "safran",
      fiscal_year: 2025,
      measure: "net_income",
    }],
  };
}

function completedRun(result: AnalysisResponse = response(), cacheHit = false) {
  return {
    run_id: "run-1",
    status: "completed" as const,
    request: result.selection,
    attempt_count: 1,
    max_attempts: 3,
    cache_hit: cacheHit,
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:01Z",
    result,
    error_code: null,
    error_message: null,
  };
}

beforeAll(() => {
  class ResizeObserverMock {
    observe() {}
    unobserve() {}
    disconnect() {}
  }
  vi.stubGlobal("ResizeObserver", ResizeObserverMock);
  Element.prototype.scrollIntoView = vi.fn();
});

afterEach(cleanup);

describe("AnalysisPage", () => {
  beforeEach(() => {
    window.localStorage.clear();
    vi.clearAllMocks();
    vi.mocked(getAnalysisStatements).mockResolvedValue({ statements: [] });
    vi.mocked(getAnalysisOptions).mockResolvedValue(options);
    vi.mocked(createAnalysisRun).mockResolvedValue(completedRun());
    vi.mocked(getAnalysisRun).mockResolvedValue(completedRun());
    vi.mocked(retryAnalysisRun).mockResolvedValue(completedRun());
  });

  it("separates dashboard views without rerunning analysis", async () => {
    render(<AnalysisPage />);
    fireEvent.click(await screen.findByRole("button", { name: "Run analysis" }));
    await screen.findByText("Key performance indicators");
    const calls = vi.mocked(createAnalysisRun).mock.calls.length;
    fireEvent.click(screen.getByRole("button", { name: "Ratios" }));
    expect(screen.getByText("Ratios & performance")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Financial statements" }));
    expect(await screen.findByText(/No stored statement/)).toBeTruthy();
    expect(createAnalysisRun).toHaveBeenCalledTimes(calls);
    fireEvent.click(screen.getByRole("button", { name: "Sources & validation" }));
    expect(screen.getByText("Validation & calculation eligibility")).toBeTruthy();
  });

  it("loads API options and renders source-backed financial data", async () => {
    render(<AnalysisPage />);

    expect(await screen.findByRole("button", { name: "Run analysis" })).toBeTruthy();
    expect(screen.queryByText("Key performance indicators")).toBeNull();
    expect(screen.getByRole("button", { name: "Airbus" }).getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByRole("button", { name: "Safran" }).getAttribute("aria-pressed")).toBe("true");
    fireEvent.click(screen.getByRole("button", { name: "Run analysis" }));
    expect(await screen.findByText("Key performance indicators")).toBeTruthy();
    expect(screen.getAllByText("EUR 73,420m").length).toBeGreaterThan(0);
    expect(screen.getByRole("region", { name: "Scrollable financial comparison" })).toBeTruthy();
    expect(screen.getByText("Scroll sideways to inspect all selected measures.")).toBeTruthy();

    expect(createAnalysisRun).toHaveBeenCalledWith(
      expect.objectContaining({
        company_ids: ["airbus", "safran"],
        fiscal_years: [2025],
        metrics: defaultMeasures,
      }),
    );

    fireEvent.click(screen.getAllByRole("button", { name: "Open source SA1" })[0]);
    expect((await screen.findAllByText("airbus-fy-2025.pdf")).length).toBe(2);
    expect(screen.getByText("Revenue 73,420")).toBeTruthy();
  });

  it("keeps new measures opt-in and sends them when selected", async () => {
    const view = render(<AnalysisPage />);
    const page = within(view.container);

    const measuresLegend = await page.findByText("Measures");
    const measures = within(measuresLegend.parentElement!);
    const operatingProfit = measures.getByRole("button", { name: "Operating profit" });
    const ownersEquity = measures.getByRole("button", {
      name: "Equity attributable to owners",
    });
    const operatingMargin = measures.getByRole("button", { name: "Operating margin" });

    expect(measures.getByText("Reported figures")).toBeTruthy();
    expect(measures.getByText("Calculated metrics")).toBeTruthy();
    expect(measures.getByRole("status").textContent).toBe("6 of 14 selected");

    expect(operatingProfit.getAttribute("aria-pressed")).toBe("false");
    expect(ownersEquity.getAttribute("aria-pressed")).toBe("false");
    expect(operatingMargin.getAttribute("aria-pressed")).toBe("false");

    fireEvent.click(operatingProfit);
    fireEvent.click(ownersEquity);
    fireEvent.click(operatingMargin);
    expect(measures.getByRole("status").textContent).toBe("9 of 14 selected");
    expect(operatingProfit.getAttribute("aria-pressed")).toBe("true");
    expect(operatingMargin.getAttribute("aria-pressed")).toBe("true");
    fireEvent.click(page.getByRole("button", { name: "Run analysis" }));

    await waitFor(() =>
      expect(createAnalysisRun).toHaveBeenLastCalledWith(
        expect.objectContaining({
          metrics: [
            ...defaultMeasures,
            "operating_profit",
            "equity_attributable_to_owners",
            "operating_margin",
          ],
        }),
      ),
    );
  });

  it("keeps balance and cash-flow measures opt-in", async () => {
    const view = render(<AnalysisPage />);
    const measures = within((await within(view.container).findByText("Measures")).parentElement!);
    const currentRatio = measures.getByRole("button", { name: "Current ratio" });
    const cashMargin = measures.getByRole("button", { name: "Operating cash flow margin" });
    expect(currentRatio.getAttribute("aria-pressed")).toBe("false");
    expect(cashMargin.getAttribute("aria-pressed")).toBe("false");
    fireEvent.click(currentRatio);
    fireEvent.click(cashMargin);
    fireEvent.click(within(view.container).getByRole("button", { name: "Run analysis" }));
    await waitFor(() => expect(createAnalysisRun).toHaveBeenLastCalledWith(
      expect.objectContaining({ metrics: [...defaultMeasures, "current_ratio", "operating_cash_flow_margin"] }),
    ));
  });

  it("shows missing values as unavailable instead of zero", async () => {
    vi.mocked(createAnalysisRun).mockResolvedValue(completedRun(response("missing")));
    render(<AnalysisPage />);

    fireEvent.click(await screen.findByRole("button", { name: "Run analysis" }));

    expect(await screen.findByText("Data quality notes")).toBeTruthy();
    expect(screen.getAllByText("Unavailable").length).toBeGreaterThan(0);
    expect(screen.getByText("Safran net income requires review.")).toBeTruthy();
    expect(screen.queryByText(/^0(?:\.0+)?%?$/)).toBeNull();
  });

  it("runs extraction only after Run analysis and shows a success state", async () => {
    vi.mocked(createAnalysisRun).mockResolvedValue(completedRun(response(), true));
    render(<AnalysisPage />);

    expect(createAnalysisRun).not.toHaveBeenCalled();
    fireEvent.click(await screen.findByRole("button", { name: "Run analysis" }));

    expect(await screen.findByText("Loaded cached financial knowledge.")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Resolve missing data" })).toBeNull();
  });

  it("shows a safe error and keeps the existing Run analysis retry action", async () => {
    const failed = {
      ...completedRun(),
      status: "failed" as const,
      result: null,
      error_code: "analysis_failed",
      error_message: "Analysis service unavailable.",
    };
    vi.mocked(createAnalysisRun).mockResolvedValueOnce(failed);
    render(<AnalysisPage />);
    fireEvent.click(await screen.findByRole("button", { name: "Run analysis" }));

    expect(await screen.findByText("Analysis service unavailable.")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Run analysis" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /Retry/ }));
    await waitFor(() => expect(retryAnalysisRun).toHaveBeenCalledWith("run-1"));
  });

  it("shows partial results and retries failed statement stages explicitly", async () => {
    const incomplete = response();
    incomplete.status = "partial";
    incomplete.warnings = [{
      code: "knowledge_statement_stage_failed",
      message: "consolidated_balance_sheet: mapping did not complete.",
      company_id: "airbus", fiscal_year: 2025, measure: null,
    }];
    const partial = {
      ...completedRun(incomplete), status: "partial" as const,
      error_code: "statement_stage_failed",
      error_message: "Some financial statement stages could not complete. Review the warnings and retry this analysis.",
    };
    vi.mocked(createAnalysisRun).mockResolvedValueOnce(partial);
    vi.mocked(retryAnalysisRun).mockResolvedValueOnce(completedRun());
    render(<AnalysisPage />);
    fireEvent.click(await screen.findByRole("button", { name: "Run analysis" }));
    expect(await screen.findByText("Key performance indicators")).toBeTruthy();
    expect(screen.getByText(/Some financial statement stages could not complete/)).toBeTruthy();
    expect(screen.queryByText("Financial knowledge is ready and the analysis was refreshed.")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Retry incomplete stages" }));
    await waitFor(() => expect(retryAnalysisRun).toHaveBeenCalledWith("run-1"));
    expect(await screen.findByText("Financial knowledge is ready and the analysis was refreshed.")).toBeTruthy();
  });

  it("does not render a peer chart when the API marks values non-comparable", async () => {
    const result = response();
    result.comparisons = [{
      comparison_id: "revenue-2025",
      comparison_type: "cross_company",
      measure: "revenue",
      fiscal_year: 2025,
      status: "not_comparable",
      member_ids: ["airbus-revenue", "safran-revenue"],
      issues: ["Currencies are not comparable."],
    }];
    vi.mocked(createAnalysisRun).mockResolvedValue(completedRun(result));
    render(<AnalysisPage />);

    fireEvent.click(await screen.findByRole("button", { name: "Run analysis" }));

    expect(await screen.findByText("Currencies are not comparable.")).toBeTruthy();
  });

  it("shows a safe retry state when options cannot be loaded", async () => {
    vi.mocked(getAnalysisOptions).mockRejectedValueOnce(new Error("Backend is offline."));
    render(<AnalysisPage />);

    expect(await screen.findByRole("alert")).toBeTruthy();
    expect(screen.getByText("Backend is offline.")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /Retry/ }));
    await waitFor(() => expect(getAnalysisOptions).toHaveBeenCalledTimes(2));
  });

  it("recovers an active run after a reload without submitting another job", async () => {
    const id = "12345678-1234-4123-8123-123456789abc";
    const queued = { ...completedRun(), run_id: id, status: "mapping" as const, result: null };
    window.localStorage.setItem("finagent.analysis.last_run.v1", id);
    vi.mocked(getAnalysisRun).mockResolvedValueOnce(queued).mockResolvedValueOnce({ ...completedRun(), run_id: id });
    const view = render(<AnalysisPage />);
    expect(await screen.findByText(/Resuming saved run.*Mapping reported measures/)).toBeTruthy();
    expect(await screen.findByText("Key performance indicators", {}, { timeout: 3000 })).toBeTruthy();
    expect(createAnalysisRun).not.toHaveBeenCalled();
    expect(window.localStorage.getItem("finagent.analysis.last_run.v1")).toBe(id);
    view.unmount();
    render(<AnalysisPage />);
    expect(await screen.findByText("Key performance indicators")).toBeTruthy();
    expect(createAnalysisRun).not.toHaveBeenCalled();
  });

  it("keeps a saved run for reconnect after a progress request fails", async () => {
    const id = "12345678-1234-4123-8123-123456789abc";
    window.localStorage.setItem("finagent.analysis.last_run.v1", id);
    vi.mocked(getAnalysisRun).mockRejectedValueOnce(new Error("Network unavailable"))
      .mockResolvedValueOnce({ ...completedRun(), run_id: id });
    render(<AnalysisPage />);
    expect(await screen.findByText("Network unavailable")).toBeTruthy();
    expect(window.localStorage.getItem("finagent.analysis.last_run.v1")).toBe(id);
    fireEvent.click(screen.getByRole("button", { name: /Retry/ }));
    expect(await screen.findByText("Key performance indicators")).toBeTruthy();
    expect(createAnalysisRun).not.toHaveBeenCalled();
  });

  it("clears a deleted saved run without starting another analysis", async () => {
    window.localStorage.setItem("finagent.analysis.last_run.v1", "12345678-1234-4123-8123-123456789abc");
    vi.mocked(getAnalysisRun).mockRejectedValueOnce(new Error("Analysis run not found"));
    render(<AnalysisPage />);
    expect(await screen.findByText("Analysis run not found")).toBeTruthy();
    expect(window.localStorage.getItem("finagent.analysis.last_run.v1")).toBeNull();
    expect(createAnalysisRun).not.toHaveBeenCalled();
  });
});
