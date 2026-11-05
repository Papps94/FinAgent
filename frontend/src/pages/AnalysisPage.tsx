import {
  AlertTriangle,
  CheckCircle2,
  Database,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import {
  ApiError,
  createAnalysisRun,
  getAnalysisOptions,
  getCompanyCatalog,
  getAnalysisRun,
  retryAnalysisRun,
} from "../api";
import { AnalysisFilters } from "../components/analysis/AnalysisFilters";
import { ComparisonTable } from "../components/analysis/ComparisonTable";
import { FinancialCharts } from "../components/analysis/FinancialCharts";
import { KpiGrid } from "../components/analysis/KpiGrid";
import { ProvenancePanel } from "../components/analysis/ProvenancePanel";
import { StatementExplorer } from "../components/analysis/StatementExplorer";
import { formatDatum, readableIssue, statusLabel } from "../components/analysis/formatters";
import { metricOrder, type AnalysisDatum } from "../components/analysis/formatters";
import { PageHeader } from "../components/PageHeader";
import { CoveragePreview } from "../components/CoveragePreview";
import "./analysis-control-craft.css";
import type {
  AnalysisMeasure,
  AnalysisOptionsResponse,
  AnalysisResponse,
  AnalysisRun,
  CompanyCatalogEntry,
} from "../types";

const DEFAULT_ANALYSIS_MEASURES: AnalysisMeasure[] = [
  "revenue",
  "net_income",
  "total_assets",
  "total_equity",
  "revenue_growth",
  "net_margin",
];
const LAST_RUN_KEY = "finagent.analysis.last_run.v1";
const POLL_INTERVAL_MS = 1200;

function savedRunId(): string | null {
  try {
    const id = window.localStorage.getItem(LAST_RUN_KEY);
    return id && /^[0-9a-f]{8}-[0-9a-f-]{27,}$/i.test(id) ? id : null;
  } catch {
    return null;
  }
}

function saveRunId(id: string | null) {
  try {
    if (id) window.localStorage.setItem(LAST_RUN_KEY, id);
    else window.localStorage.removeItem(LAST_RUN_KEY);
  } catch { /* Storage may be disabled; the current run still works. */ }
}

export function AnalysisPage() {
  const query = window.location.search;
  const searchParams = useMemo(() => new URLSearchParams(query), [query]);
  const [options, setOptions] = useState<AnalysisOptionsResponse | null>(null);
  const [coverage, setCoverage] = useState<CompanyCatalogEntry[]>([]);
  const [coverageStatus, setCoverageStatus] = useState<"loading" | "ready" | "error">("loading");
  const [selectedCompanies, setSelectedCompanies] = useState<string[]>([]);
  const [selectedYears, setSelectedYears] = useState<number[]>([]);
  const [selectedMeasures, setSelectedMeasures] = useState<AnalysisMeasure[]>(
    DEFAULT_ANALYSIS_MEASURES,
  );
  const [analysis, setAnalysis] = useState<AnalysisResponse | null>(null);
  const [optionsLoading, setOptionsLoading] = useState(true);
  const [analysisLoading, setAnalysisLoading] = useState(false);
  const [activeRun, setActiveRun] = useState<AnalysisRun | null>(null);
  const [runNotice, setRunNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sourcesOpen, setSourcesOpen] = useState(false);
  const [highlightedSource, setHighlightedSource] = useState<string | null>(null);
  const [view, setView] = useState("Overview");
  const [pollNotice, setPollNotice] = useState<string | null>(null);
  const [resumingRun, setResumingRun] = useState(false);
  const pollGeneration = useRef(0);
  const recoveryStarted = useRef(false);

  useEffect(() => () => { pollGeneration.current += 1; }, []);

  const finishRun = useCallback(async (initial: AnalysisRun, generation: number) => {
    let run = initial;
    saveRunId(run.run_id);
    if (generation !== pollGeneration.current) return;
    setActiveRun(run);
    let failures = 0;
    while (run.status !== "completed" && run.status !== "partial" && run.status !== "failed") {
      await new Promise((resolve) => window.setTimeout(resolve, POLL_INTERVAL_MS * Math.min(4, 2 ** failures)));
      if (generation !== pollGeneration.current) return;
      try {
        run = await getAnalysisRun(run.run_id);
        failures = 0;
        setPollNotice(null);
      } catch (caught) {
        if (generation !== pollGeneration.current) return;
        if (caught instanceof ApiError && caught.status === 404) {
          saveRunId(null);
          setActiveRun(null);
          throw new Error("This analysis run is no longer available. Run Analysis to start a new one.");
        }
        failures += 1;
        setPollNotice("Connection interrupted. Retrying this analysis run without starting another one.");
        if (failures >= 3) throw new Error("Could not check analysis progress. Retry to reconnect to this same run.");
        continue;
      }
      if (generation !== pollGeneration.current) return;
      setActiveRun(run);
    }
    if (generation !== pollGeneration.current) return;
    setPollNotice(null);
    if (run.status === "failed" || !run.result) {
      throw new Error(run.error_message || "Could not generate the analysis safely.");
    }
    setAnalysis(run.result);
    setView("Overview");
    setRunNotice(run.status === "partial" ? null : run.cache_hit
      ? "Loaded cached financial knowledge."
      : "Financial knowledge is ready and the analysis was refreshed.");
  }, []);

  const runAnalysis = useCallback(async (
    companyIds: string[],
    fiscalYears: number[],
    measures: AnalysisMeasure[],
  ) => {
    if (companyIds.length === 0 || fiscalYears.length === 0 || measures.length === 0) return;
    setAnalysisLoading(true);
    const generation = ++pollGeneration.current;
    setResumingRun(false);
    setPollNotice(null);
    setError(null);
    setRunNotice(null);
    try {
      const run = await createAnalysisRun({
        company_ids: companyIds,
        fiscal_years: fiscalYears,
        metrics: measures,
        accounting_basis: "ifrs",
        consolidation_scope: "consolidated",
      });
      await finishRun(run, generation);
    } catch (caught) {
      if (generation === pollGeneration.current) setError(caught instanceof Error ? caught.message : "Could not generate the analysis.");
    } finally {
      if (generation === pollGeneration.current) setAnalysisLoading(false);
    }
  }, [finishRun]);

  const retryIncompleteRun = useCallback(async () => {
    if (!activeRun || !["failed", "partial"].includes(activeRun.status)) return;
    setAnalysisLoading(true);
    const generation = ++pollGeneration.current;
    setResumingRun(false);
    setPollNotice(null);
    setError(null);
    setRunNotice(null);
    try {
      await finishRun(await retryAnalysisRun(activeRun.run_id), generation);
    } catch (caught) {
      if (generation === pollGeneration.current) setError(caught instanceof Error ? caught.message : "Could not retry the analysis.");
    } finally {
      if (generation === pollGeneration.current) setAnalysisLoading(false);
    }
  }, [activeRun, finishRun]);

  const reconnectRun = useCallback(async (runId: string, recovered = false) => {
    const generation = ++pollGeneration.current;
    setAnalysisLoading(true);
    setResumingRun(recovered);
    setError(null);
    setPollNotice(null);
    try {
      const run = await getAnalysisRun(runId);
      if (generation !== pollGeneration.current) return;
      setSelectedCompanies(run.request.company_ids);
      setSelectedYears(run.request.fiscal_years);
      setSelectedMeasures(run.request.metrics ?? DEFAULT_ANALYSIS_MEASURES);
      await finishRun(run, generation);
    } catch (caught) {
      if (generation !== pollGeneration.current) return;
      const message = caught instanceof Error ? caught.message : "Could not restore the analysis run.";
      if ((caught instanceof ApiError && caught.status === 404) || message.toLowerCase().includes("not found")) {
        saveRunId(null);
        setActiveRun(null);
      }
      setError(message);
    } finally {
      if (generation === pollGeneration.current) {
        setAnalysisLoading(false);
        setResumingRun(false);
      }
    }
  }, [finishRun]);

  const loadOptions = useCallback(async () => {
    setOptionsLoading(true);
    setError(null);
    try {
      const result = await getAnalysisOptions();
      setOptions(result);
      const companies = result.companies.map((company) => company.company_id);
      const allYears = result.companies.flatMap((company) => company.fiscal_years);
      const latestYear = Math.max(...allYears);
      const years = Number.isFinite(latestYear) ? [latestYear] : [];
      const availableMeasures = new Set(result.metrics.map((metric) => metric.key));
      const defaultMeasures = DEFAULT_ANALYSIS_MEASURES.filter((measure) =>
        availableMeasures.has(measure),
      );
      const requestedCompany = searchParams.get("company");
      const requestedYear = Number(searchParams.get("year"));
      setSelectedCompanies(requestedCompany && companies.includes(requestedCompany) ? [requestedCompany] : companies);
      setSelectedYears(Number.isInteger(requestedYear) && requestedYear >= 1900 && requestedYear <= 2200 ? [requestedYear] : years);
      setSelectedMeasures(defaultMeasures);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not load analysis options.");
    } finally {
      setOptionsLoading(false);
    }
  }, [searchParams]);

  useEffect(() => {
    void loadOptions();
  }, [loadOptions]);
  useEffect(() => {
    if (!options || recoveryStarted.current) return;
    recoveryStarted.current = true;
    const id = savedRunId();
    if (id) void reconnectRun(id, true);
  }, [options, reconnectRun]);
  useEffect(() => { void getCompanyCatalog().then((items) => { setCoverage(items); setCoverageStatus("ready"); })
    .catch(() => setCoverageStatus("error")); }, []);

  const data = useMemo<AnalysisDatum[]>(
    () => (analysis ? [...analysis.observations, ...analysis.calculated_metrics] : []),
    [analysis],
  );
  const unavailableData = data.filter((item) => item.status !== "available");
  const displayedMeasures = analysis
    ? metricOrder.filter((measure) => analysis.selection.metrics.includes(measure))
    : [];
  const latestYear = analysis ? Math.max(...analysis.selection.fiscal_years) : null;
  const selectedCompanyOptions = (options?.companies ?? []).filter((company) =>
    analysis?.selection.company_ids.includes(company.company_id),
  );
  const companyNames = Object.fromEntries(
    (options?.companies ?? []).map((company) => [company.company_id, company.name]),
  );

  const openSource = (sourceId: string) => {
    setHighlightedSource(sourceId);
    setSourcesOpen(true);
    window.setTimeout(() => {
      document.getElementById(`analysis-source-${sourceId}`)?.scrollIntoView({
        behavior: "smooth",
        block: "center",
      });
    }, 50);
  };

  return (
    <div className="analysis-workspace mx-auto max-w-[1600px] px-4 py-8 sm:px-6 lg:px-10 lg:py-10">
      <PageHeader
        eyebrow="Financial intelligence"
        title="Financial analysis"
        description="Compare verified financial observations and deterministic metrics with a direct audit trail back to the annual reports."
        action={
          analysis && (
            <div className="flex flex-wrap items-center justify-end gap-2">
              <div className="flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-600 shadow-sm">
                <ShieldCheck size={15} className="text-mint-600" />
                {analysis.status === "complete" ? "Complete dataset" : analysis.status === "unavailable" ? "Unavailable dataset" : "Partial dataset"}
              </div>
            </div>
          )
        }
      />

      <div className="mt-7 space-y-7">
        {optionsLoading && !options ? (
          <LoadingState label="Loading analysis coverage" />
        ) : options ? (
          <AnalysisFilters
            companies={options.companies}
            metrics={options.metrics}
            selectedCompanies={selectedCompanies}
            selectedYears={selectedYears}
            selectedMeasures={selectedMeasures}
            onCompaniesChange={setSelectedCompanies}
            onYearsChange={setSelectedYears}
            onMeasuresChange={setSelectedMeasures}
            onRun={() => void runAnalysis(selectedCompanies, selectedYears, selectedMeasures)}
            loading={analysisLoading}
          />
        ) : null}

        {coverageStatus === "ready"
          ? <CoveragePreview catalog={coverage} companyIds={selectedCompanies} years={selectedYears} mode="analysis" />
          : <p className="rounded-xl bg-slate-50 px-4 py-3 text-sm text-slate-600">{coverageStatus === "loading" ? "Checking financial data availability…" : "Data availability preview is unavailable; analysis validation will still run."}</p>}

        <nav aria-label="Continue research" className="flex flex-wrap gap-3 text-xs font-semibold">
          <a href={`/assistant?question=${encodeURIComponent(`Analyze ${selectedCompanies.join(" and ")} for ${selectedYears.join(" and ")} using validated financial data.`)}`} className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-mint-700">Ask the Assistant →</a>
          <a href={`/reports?company=${encodeURIComponent(selectedCompanies[0] || "")}&year=${selectedYears[0] || ""}`} className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-mint-700">Prepare a PDF report →</a>
        </nav>

        {error && (
          <div role="alert" className="flex flex-col justify-between gap-4 rounded-2xl border border-rose-200 bg-rose-50 p-5 sm:flex-row sm:items-center">
            <div className="flex gap-3">
              <AlertTriangle size={20} className="mt-0.5 shrink-0 text-rose-600" />
              <div>
                <p className="text-sm font-semibold text-rose-900">Analysis unavailable</p>
                <p className="mt-1 text-sm text-rose-700">{error}</p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => (
                activeRun?.status === "failed" || activeRun?.status === "partial"
                  ? void retryIncompleteRun()
                  : savedRunId()
                  ? void reconnectRun(savedRunId()!)
                  : options
                  ? void runAnalysis(selectedCompanies, selectedYears, selectedMeasures)
                  : void loadOptions()
              )}
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-white px-4 py-2 text-sm font-semibold text-rose-700 shadow-sm"
            >
              <RefreshCw size={15} /> Retry
            </button>
          </div>
        )}

        {analysisLoading && activeRun && (
          <ResolutionState
            kind="loading"
            message={`${resumingRun ? "Resuming saved run. " : ""}${analysisRunMessage(activeRun.status)}`}
          />
        )}
        {analysisLoading && pollNotice && <ResolutionState kind="unavailable" message={pollNotice} />}
        {runNotice && !analysisLoading && (
          <ResolutionState kind="success" message={runNotice} />
        )}
        {activeRun?.status === "partial" && !analysisLoading && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-amber-300 bg-amber-50 p-4 text-sm text-amber-900" role="status">
            <span>{activeRun.error_message || "Some statement stages did not complete. Available figures are shown with warnings."}</span>
            {activeRun.attempt_count < activeRun.max_attempts && (
              <button type="button" onClick={() => void retryIncompleteRun()}
                className="rounded-xl bg-white px-4 py-2 font-semibold shadow-sm">Retry incomplete stages</button>
            )}
          </div>
        )}

        {analysisLoading && !analysis && <LoadingState label="Building source-grounded analysis" />}

        {analysis && latestYear !== null && (
          <>
            <section className="analysis-results-header overflow-hidden rounded-2xl bg-ink-950 p-6 text-white sm:p-8">
              <p className="text-xs font-semibold uppercase tracking-[0.2em] text-mint-400">Research workspace / financial analysis</p>
              <div className="mt-3 flex flex-wrap items-end justify-between gap-6">
                <div><h2 className="text-2xl font-semibold tracking-tight sm:text-3xl">{selectedCompanyOptions.map(company => company.name).join(" · ")}</h2>
                  <p className="mt-2 text-sm text-slate-300">Fiscal years {analysis.selection.fiscal_years.join(", ")} · Consolidated reporting</p></div>
                <div className="flex gap-8"><div><p className="text-2xl font-semibold tabular-nums">{data.filter(item => item.status === "available").length}<span className="text-base text-slate-400"> / {data.length}</span></p><p className="mt-1 text-xs text-slate-300">Available observations & metrics</p></div><div><p className="text-2xl font-semibold">{analysis.sources.length}</p><p className="mt-1 text-xs text-slate-300">Source references</p></div></div>
              </div>
            </section>
            {JSON.stringify([...selectedCompanies].sort()) !== JSON.stringify([...analysis.selection.company_ids].sort()) || JSON.stringify([...selectedYears].sort()) !== JSON.stringify([...analysis.selection.fiscal_years].sort()) || JSON.stringify([...selectedMeasures].sort()) !== JSON.stringify([...analysis.selection.metrics].sort()) ? <p role="status" className="rounded-xl border border-sky-200 bg-sky-50 p-3 text-sm text-sky-800">Selection changed. The results below reflect the last completed analysis. Run Analysis to refresh.</p> : null}
            {analysisLoading && <p className="text-sm text-slate-500">Showing the last available analysis while the new run is processing.</p>}
            <nav aria-label="Analysis views" className="analysis-view-tabs flex gap-1 overflow-x-auto rounded-xl border border-slate-200 bg-white p-1.5 shadow-sm">
              {["Overview", "Financial statements", "Ratios", "Sources & validation"].map(tab => <button key={tab} aria-pressed={view === tab} onClick={() => { setView(tab); if (tab === "Sources & validation") setSourcesOpen(true); }} className={`whitespace-nowrap rounded-lg px-5 py-2.5 text-sm font-semibold transition ${view === tab ? "bg-ink-950 text-white" : "text-slate-500 hover:bg-fog-100"}`}>{tab}</button>)}
            </nav>
            {analysis.warnings.length > 0 && (
              <div className="analysis-quality-note rounded-2xl border border-amber-200 bg-amber-50/70 p-4">
                <div className="flex items-center gap-2 text-sm font-semibold text-amber-900">
                  <AlertTriangle size={16} /> Data quality notes
                </div>
                <details open={view === "Sources & validation"}><summary className="mt-2 cursor-pointer text-xs text-amber-800">{analysis.warnings.length} warnings, including any fallback or evidence limitations</summary><ul className="mt-2 space-y-1 pl-6 text-xs leading-5 text-amber-800 list-disc">
                  {analysis.warnings.map((warning, index) => (
                    <li key={`${warning.code}-${index}`}>{warning.message}</li>
                  ))}
                </ul></details>
              </div>
            )}

            {view === "Overview" && <><KpiGrid
              data={data}
              measures={displayedMeasures}
              latestYear={latestYear}
              onSourceClick={openSource}
            />
            <FinancialCharts
              data={data}
              measures={displayedMeasures}
              companyNames={companyNames}
              years={analysis.selection.fiscal_years}
              comparisons={analysis.comparisons}
            />
            <ComparisonTable
              data={data}
              measures={displayedMeasures}
              companies={selectedCompanyOptions.map((company) => ({
                id: company.company_id,
                name: company.name,
              }))}
              years={analysis.selection.fiscal_years}
              onSourceClick={openSource}
            />
            </>}
            {view === "Financial statements" && <StatementExplorer key={activeRun?.run_id} companies={selectedCompanyOptions.map(company => ({ id: company.company_id, name: company.name }))} years={analysis.selection.fiscal_years} />}
            {view === "Ratios" && <section className="analysis-ratios space-y-5"><div><h2 className="text-xl font-semibold text-ink-950">Ratios & performance</h2><p className="mt-1 text-sm text-slate-500">Deterministic calculations from compatible, verified inputs. Select additional ratios above and Run Analysis to include them.</p></div>
              <div className="analysis-ratio-grid grid gap-4 md:grid-cols-2 xl:grid-cols-3">{analysis.calculated_metrics.map(metric => <article key={metric.metric_id} className="analysis-ratio-card rounded-2xl border border-slate-200 bg-white p-5 shadow-sm"><p className="analysis-ratio-company text-xs text-slate-500">{metric.company} · FY {metric.fiscal_year}</p><h3 className="mt-2 font-semibold text-ink-900">{metric.label}</h3><p className="analysis-ratio-value my-4 text-3xl font-semibold tabular-nums text-ink-950">{formatDatum(metric)}</p><p className="analysis-ratio-formula rounded-lg bg-fog-50 p-3 font-mono text-xs text-slate-600">{metric.formula}</p><p className="analysis-ratio-status mt-3 text-xs text-slate-500">{statusLabel(metric.status)}{metric.issues.length > 0 ? ` · ${[...new Set(metric.issues.map(readableIssue))].join(" · ")}` : ""}</p><div className="analysis-citation-list mt-3 flex flex-wrap gap-2">{metric.source_ids.map(id => <button key={id} onClick={() => openSource(id)} aria-label={`Open source ${id}`} className="analysis-citation text-xs font-semibold text-mint-600">{id}</button>)}</div></article>)}</div>
              {analysis.calculated_metrics.length === 0 && <p className="rounded-xl bg-white p-6 text-sm text-slate-500">No ratios selected for this run.</p>}
            </section>}
            {view === "Sources & validation" && <section className="analysis-validation-panel rounded-2xl border border-slate-200 bg-white p-5"><h2 className="text-xl font-semibold text-ink-950">Validation & calculation eligibility</h2><p className="mt-2 text-sm text-slate-500">Only available observations enter calculations. Statement row validation, semantic mapping, accounting basis and comparability are separate checks. Review-required data remains unavailable.</p><p className="analysis-validation-count">{unavailableData.length} unavailable {unavailableData.length === 1 ? "item" : "items"}</p><div className="analysis-validation-list">{unavailableData.map((item, index) => <article key={`${item.company_id}-${item.fiscal_year}-${item.label}-${index}`} className="analysis-validation-item"><div><strong>{item.company} · FY {item.fiscal_year}</strong><span>{item.label}</span></div><p><b>{statusLabel(item.status)}</b>{item.issues.length > 0 ? ` · ${[...new Set(item.issues.map(readableIssue))].join(" · ")}` : ""}</p></article>)}{unavailableData.length === 0 && <p className="analysis-validation-empty">All selected observations and calculations are available.</p>}</div></section>}
            <ProvenancePanel
              sources={analysis.sources}
              open={sourcesOpen}
              highlightedSourceId={highlightedSource}
              onToggle={() => setSourcesOpen((current) => !current)}
            />
          </>
        )}

        {!optionsLoading && options && options.companies.length === 0 && (
          <div className="grid min-h-64 place-items-center rounded-2xl border border-dashed border-slate-300 bg-white p-8 text-center">
            <div>
              <Database size={30} className="mx-auto text-slate-300" />
              <p className="mt-3 text-sm font-semibold text-ink-700">No analysis datasets available</p>
              <p className="mt-1 text-xs text-slate-500">Persist reviewed financial facts before running analysis.</p>
            </div>
          </div>
        )}
        {!analysis && !analysisLoading && options && options.companies.length > 0 && <section className="rounded-2xl border border-dashed border-slate-300 bg-white px-6 py-12 text-center"><Database className="mx-auto text-mint-600" size={32} /><h2 className="mt-4 text-xl font-semibold text-ink-950">From reported evidence to financial insight</h2><p className="mx-auto mt-2 max-w-xl text-sm leading-6 text-slate-500">Select companies, periods and measures, then Run Analysis. Explore financial performance, original statements, deterministic ratios and the evidence behind every available figure.</p><div className="mt-6 flex flex-wrap justify-center gap-3 text-xs font-semibold text-slate-500">{["Income statement", "Balance sheet", "Cash flow", "Validated ratios"].map(label => <span key={label} className="rounded-full bg-fog-100 px-4 py-2">{label}</span>)}</div></section>}
      </div>
    </div>
  );
}

function ResolutionState({
  kind,
  message,
}: {
  kind: "success" | "unavailable" | "error" | "loading";
  message: string;
}) {
  const styles = {
    loading: "border-sky-200 bg-sky-50 text-sky-800",
    success: "border-emerald-200 bg-emerald-50 text-emerald-800",
    unavailable: "border-amber-200 bg-amber-50 text-amber-800",
    error: "border-rose-200 bg-rose-50 text-rose-800",
  }[kind];
  const Icon = kind === "loading" ? RefreshCw : kind === "success" ? CheckCircle2 : AlertTriangle;

  return (
    <div role="status" className={`flex items-center gap-3 rounded-2xl border p-4 text-sm ${styles}`}>
      <Icon size={18} className={kind === "loading" ? "animate-spin" : ""} />
      <span>{message}</span>
    </div>
  );
}

function analysisRunMessage(status: AnalysisRun["status"]): string {
  return {
    queued: "Analysis queued. Preparing the selected reports.",
    extracting: "Reading the consolidated statements and validating source evidence.",
    mapping: "Mapping reported measures to standardized financial concepts.",
    calculating: "Calculating deterministic metrics and comparisons.",
    completed: "Financial analysis completed.",
    partial: "Some statement stages did not complete; review the available results and retry.",
    failed: "Financial analysis failed safely.",
  }[status];
}

function LoadingState({ label }: { label: string }) {
  return (
    <div aria-live="polite" className="flex min-h-40 items-center justify-center rounded-2xl border border-slate-200 bg-white">
      <div className="text-center">
        <RefreshCw size={22} className="mx-auto animate-spin text-mint-500" />
        <p className="mt-3 text-sm font-medium text-slate-500">{label}</p>
      </div>
    </div>
  );
}
