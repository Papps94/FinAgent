import { AlertCircle, Download, FileText, LoaderCircle, RefreshCw, ShieldCheck } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";

import {
  createFinancialReport, financialReportDownloadUrl, getAnalysisOptions,
  getFinancialReport, getFinancialReports, getCompanyCatalog, getModelCatalog, retryFinancialReport,
} from "../api";
import { CoveragePreview } from "../components/CoveragePreview";
import { PageHeader } from "../components/PageHeader";
import "./remaining-pages-craft.css";
import type { AnalysisOptionsResponse, CompanyCatalogEntry, FinancialReportJob, FinancialReportType, ModelCatalog } from "../types";

const stages: Record<FinancialReportJob["status"], string> = {
  queued: "Queued",
  preparing: "Preparing validated data",
  commentary: "Writing commentary",
  rendering: "Rendering PDF",
  completed: "Ready to download",
  failed: "Generation failed",
};

const commentaryReasons: Record<string, string> = {
  missing_credentials: "OpenAI credentials were not available.",
  item_limit: "The validated report context exceeded the commentary item limit.",
  context_limit: "The validated report context exceeded the commentary size limit.",
  provider_error: "The OpenAI commentary request did not complete.",
  resource_limit: "The AI budget was reached. This report uses verified data and deterministic commentary.",
  empty_response: "OpenAI returned no commentary.",
  response_limit: "The commentary response exceeded the size limit.",
  invalid_json: "OpenAI returned an unreadable commentary response.",
  invalid_structure: "OpenAI did not return the required commentary sections.",
  invalid_citation: "Commentary citations could not be verified.",
  unsupported_numeric_claim: "Commentary included a figure not supported by the validated data.",
  evidence_quote_not_found: "A quoted explanation was not found in its cited passage.",
  unsupported_causal_claim: "A document-specific explanation lacked supporting report evidence.",
  empty_analysis: "OpenAI did not provide a supported analysis.",
};

export function ReportsPage() {
  const query = window.location.search;
  const searchParams = useMemo(() => new URLSearchParams(query), [query]);
  const [options, setOptions] = useState<AnalysisOptionsResponse | null>(null);
  const [coverage, setCoverage] = useState<CompanyCatalogEntry[]>([]);
  const [coverageStatus, setCoverageStatus] = useState<"loading" | "ready" | "error">("loading");
  const [selectedCompanies, setSelectedCompanies] = useState<string[]>([]);
  const [selectedYears, setSelectedYears] = useState<number[]>([]);
  const [reportType, setReportType] = useState<FinancialReportType>("single_company");
  const [catalog, setCatalog] = useState<ModelCatalog | null>(null);
  const [model, setModel] = useState("");
  const [effort, setEffort] = useState("medium");
  const [brief, setBrief] = useState("");
  const [job, setJob] = useState<FinancialReportJob | null>(null);
  const [recentJobs, setRecentJobs] = useState<FinancialReportJob[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadOptions = useCallback(async () => {
    setError(null);
    try {
      const result = await getAnalysisOptions();
      setOptions(result);
      const requestedCompany = searchParams.get("company");
      const matchedCompany = result.companies.find((item) => item.company_id === requestedCompany);
      setSelectedCompanies(matchedCompany ? [matchedCompany.company_id] : result.companies[0] ? [result.companies[0].company_id] : []);
      const latest = Math.max(...result.companies.flatMap((company) => company.fiscal_years));
      const requestedYear = Number(searchParams.get("year"));
      setSelectedYears(Number.isInteger(requestedYear) && requestedYear >= 1900 && requestedYear <= 2200 ? [requestedYear] : Number.isFinite(latest) ? [latest] : []);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not load report options.");
    }
  }, [searchParams]);

  useEffect(() => { void loadOptions(); }, [loadOptions]);
  useEffect(() => {
    void getCompanyCatalog().then((items) => { setCoverage(items); setCoverageStatus("ready"); })
      .catch(() => setCoverageStatus("error"));
    void getFinancialReports().then((items) => { setRecentJobs(items); setJob((current) => current ?? items[0] ?? null); })
      .catch(() => undefined);
  }, []);
  useEffect(() => {
    void getModelCatalog().then((result) => {
      setCatalog(result);
      const initial = result.report_model || result.default_model;
      setModel(initial);
      setEffort(result.report_reasoning_effort || "medium");
    }).catch(() => setCatalog(null));
  }, []);

  const modelEfforts = catalog?.models.find((item) => item.id === model)?.reasoning_efforts ?? [];

  const availableYears = useMemo(() => [...new Set(
    (options?.companies ?? []).filter((company) => selectedCompanies.includes(company.company_id))
      .flatMap((company) => company.fiscal_years),
  )].sort((a, b) => b - a), [options, selectedCompanies]);

  const rememberJob = useCallback((updated: FinancialReportJob) => {
    setJob(updated);
    setRecentJobs((current) => [updated, ...current.filter((item) => item.report_id !== updated.report_id)].slice(0, 30));
  }, []);

  useEffect(() => {
    const active = recentJobs.filter((item) => item.status !== "completed" && item.status !== "failed");
    if (!active.length) return;
    const interval = window.setInterval(() => {
      void Promise.all(active.map((item) => getFinancialReport(item.report_id))).then((updates) => {
        setRecentJobs((current) => current.map((item) => updates.find((updated) => updated.report_id === item.report_id) ?? item));
        setJob((current) => current ? updates.find((updated) => updated.report_id === current.report_id) ?? current : current);
        const failed = updates.find((item) => item.report_id === job?.report_id && item.status === "failed");
        if (failed) setError(failed.error_message || "The report could not be generated safely.");
      }).catch(() => setError("Could not refresh report status. Retry or reload to resume polling."));
    }, 700);
    return () => window.clearInterval(interval);
  }, [job?.report_id, recentJobs.map((item) => `${item.report_id}:${item.status}`).join("|")]);

  const generate = useCallback(async () => {
    setBusy(true); setError(null);
    try {
      rememberJob(await createFinancialReport({
        report_type: reportType, company_ids: selectedCompanies,
        fiscal_years: selectedYears, analytical_brief: brief,
        ...(catalog && model ? { model, reasoning_effort: effort } : {}),
      }));
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not generate the report.");
    } finally { setBusy(false); }
  }, [rememberJob, reportType, selectedCompanies, selectedYears, brief, catalog, model, effort]);

  const retry = useCallback(async () => {
    if (!job) return;
    setBusy(true); setError(null);
    try { rememberJob(await retryFinancialReport(job.report_id)); }
    catch (caught) { setError(caught instanceof Error ? caught.message : "Could not retry the report."); }
    finally { setBusy(false); }
  }, [job, rememberJob]);

  const valid = selectedYears.length > 0 && (reportType === "single_company"
    ? selectedCompanies.length === 1 : selectedCompanies.length >= 2);

  return <div className="reports-workspace mx-auto max-w-7xl space-y-8 px-4 py-8 sm:px-6 lg:px-10">
    <PageHeader eyebrow="Research deliverables" title="Financial Reports"
      description="Generate a polished PDF from validated financial knowledge, deterministic ratios, and traceable source evidence." />

    <div className="grid gap-6 lg:grid-cols-[minmax(0,1.6fr)_minmax(300px,1fr)]">
      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm" aria-label="Report setup">
        <h2 className="mb-5 flex items-center gap-2 text-lg font-semibold text-ink-950"><FileText size={19} /> Configure report</h2>
        <fieldset className="mb-6">
          <legend className="mb-3 text-sm font-semibold text-ink-800">Report type</legend>
          <div className="flex flex-wrap gap-3">
            {(["single_company", "company_comparison"] as const).map((type) =>
              <label key={type} className="flex cursor-pointer items-center gap-2 rounded-xl border border-slate-200 px-4 py-3 text-sm">
                <input type="radio" name="report-type" checked={reportType === type}
                  onChange={() => { setReportType(type); setSelectedCompanies(type === "single_company" ? selectedCompanies.slice(0, 1) : selectedCompanies); }} />
                {type === "single_company" ? "Single company" : "Company comparison"}
              </label>,
            )}
          </div>
        </fieldset>

        <fieldset className="mb-6">
          <legend className="mb-3 text-sm font-semibold text-ink-800">Companies</legend>
          <div className="grid gap-2 sm:grid-cols-2">
            {(options?.companies ?? []).map((company) => <label key={company.company_id}
              className="flex items-center gap-3 rounded-xl border border-slate-200 px-4 py-3 text-sm">
              <input type={reportType === "single_company" ? "radio" : "checkbox"} name="company"
                checked={selectedCompanies.includes(company.company_id)}
                onChange={() => setSelectedCompanies((current) => reportType === "single_company"
                  ? [company.company_id]
                  : current.includes(company.company_id) ? current.filter((id) => id !== company.company_id)
                    : [...current, company.company_id])} />
              <span>{company.name}</span>
            </label>)}
          </div>
          {options && options.companies.length === 0 && <p className="text-sm text-slate-500">No indexed financial data is available yet.</p>}
        </fieldset>

        <fieldset className="mb-6">
          <legend className="mb-3 text-sm font-semibold text-ink-800">Financial years</legend>
          <div className="flex flex-wrap gap-2">
            {availableYears.map((year) => <label key={year}
              className="flex items-center gap-2 rounded-xl border border-slate-200 px-4 py-2 text-sm">
              <input type="checkbox" checked={selectedYears.includes(year)}
                onChange={() => setSelectedYears((current) => current.includes(year)
                  ? current.filter((item) => item !== year) : [...current, year].sort())} /> {year}
            </label>)}
          </div>
        </fieldset>
        <div className="mb-6">{coverageStatus === "ready"
          ? <CoveragePreview catalog={coverage} companyIds={selectedCompanies} years={selectedYears} mode="report" />
          : <p className="rounded-xl bg-slate-50 px-4 py-3 text-sm text-slate-600">{coverageStatus === "loading" ? "Checking financial data availability…" : "Data availability preview is unavailable; report validation will still run."}</p>}</div>
        <label className="mb-5 block text-sm font-semibold text-ink-800" htmlFor="report-brief">Analytical brief
          <textarea id="report-brief" maxLength={2000} rows={3} value={brief}
            onChange={(event) => setBrief(event.target.value)}
            placeholder="What should the research investigate? For example, compare profitability, cash conversion and the drivers of unusual movements."
            className="mt-2 w-full rounded-xl border border-slate-200 p-3 font-normal leading-6 text-ink-950 focus:border-mint-500 focus:outline-none" />
        </label>
        {catalog && <div className="mb-6 grid gap-4 sm:grid-cols-2">
          <label className="text-sm font-semibold text-ink-800" htmlFor="report-model">Research model
            <select id="report-model" value={model} onChange={(event) => {
              const next = event.target.value;
              setModel(next);
              const levels = catalog.models.find((item) => item.id === next)?.reasoning_efforts ?? [];
              setEffort(levels.includes(effort) ? effort : levels.includes("medium") ? "medium" : levels[0] || "");
            }} className="mt-2 w-full rounded-xl border border-slate-200 bg-white p-3 font-normal">
              {catalog.models.filter((item) => item.verified || item.id === model).map((item) =>
                <option key={item.id} value={item.id}>{item.label}{item.verified ? "" : " (configured)"}</option>)}
            </select>
          </label>
          <label className="text-sm font-semibold text-ink-800" htmlFor="report-effort">Reasoning effort
            <select id="report-effort" value={effort} onChange={(event) => setEffort(event.target.value)}
              className="mt-2 w-full rounded-xl border border-slate-200 bg-white p-3 font-normal">
              {modelEfforts.map((level) => <option key={level} value={level}>{level === "xhigh" ? "Extra High" : level[0].toUpperCase() + level.slice(1)}</option>)}
            </select>
          </label>
        </div>}
        <button type="button" onClick={() => void generate()} disabled={!valid || busy || !options}
          className="rounded-xl bg-ink-950 px-5 py-3 text-sm font-semibold text-white transition hover:bg-ink-800 disabled:cursor-not-allowed disabled:opacity-50">
          {busy ? "Generating report..." : "Generate Report"}
        </button>
      </section>

      <div className="space-y-5">
        <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm" aria-live="polite">
          <h2 className="mb-4 text-lg font-semibold text-ink-950">Report status</h2>
          {!job && <p className="text-sm leading-6 text-slate-500">Choose your scope and generate a PDF. Jobs are saved and can be resumed after navigation or reload.</p>}
          {job && <div className="space-y-4">
            <p className="text-sm font-semibold text-ink-950">{job.request.company_ids.join(" / ")} · FY {job.request.fiscal_years.join(", ")}</p>
            <div className="flex items-center gap-3 text-sm font-medium text-ink-800">
              {job.status !== "completed" && job.status !== "failed" ? <LoaderCircle className="animate-spin" size={18} /> : <ShieldCheck size={18} className="text-mint-600" />}
              {stages[job.status]}
            </div>
            <p className="text-xs text-slate-500">Attempt {job.attempt_count} of {job.max_attempts}</p>
            {(job.model_used || job.model_requested) && <p className="text-xs text-slate-500">
              {job.status === "completed" && job.model_used ? "Generated with" : "Requested model"}: {job.model_used || job.model_requested}
              {(job.reasoning_effort_used || job.reasoning_effort_requested)
                ? ` · ${job.reasoning_effort_used || job.reasoning_effort_requested} reasoning` : ""}
            </p>}
            {job.status === "completed" && job.commentary_source &&
              <div className="rounded-xl bg-slate-50 px-4 py-3 text-sm text-slate-700" aria-label="Commentary provenance">
                <p className="font-medium">{job.commentary_source === "ai_interpretation"
                  ? job.report_mode === "gpt_directed"
                    ? "GPT-directed research and composition accepted after validation"
                    : "AI interpretation accepted after validation"
                  : "Deterministic commentary used"}</p>
                {job.commentary_source === "deterministic_fallback" && <p className="mt-1 text-xs text-slate-600">
                  {job.commentary_fallback_reason
                    ? commentaryReasons[job.commentary_fallback_reason] ?? "AI commentary did not pass validation."
                    : "Commentary provenance was not recorded for this earlier report."}
                </p>}
              </div>}
            {job.status === "completed" && <a href={financialReportDownloadUrl(job.report_id)}
              className="inline-flex items-center gap-2 rounded-xl bg-mint-500 px-4 py-2.5 text-sm font-semibold text-ink-950 hover:bg-mint-400">
              <Download size={17} /> Download PDF
            </a>}
            {job.status === "failed" && job.attempt_count < job.max_attempts &&
              <button type="button" onClick={() => void retry()} disabled={busy}
                className="inline-flex items-center gap-2 rounded-xl border border-slate-200 px-4 py-2 text-sm font-medium"><RefreshCw size={16} /> Retry</button>}
          </div>}
          {error && <p role="alert" className="mt-4 flex items-start gap-2 text-sm text-rose-700"><AlertCircle size={17} />{error}</p>}
        </section>
        <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm" aria-label="Recent report jobs">
          <h2 className="text-lg font-semibold text-ink-950">Recent reports</h2>
          <p className="mt-1 text-xs text-slate-500">Saved jobs from Reports and chat. Active jobs resume status updates here.</p>
          <div className="mt-4 max-h-80 space-y-2 overflow-y-auto">{recentJobs.map((item) => <button key={item.report_id} type="button" onClick={() => { setJob(item); setError(null); }} className={`w-full rounded-xl border p-3 text-left text-xs ${job?.report_id === item.report_id ? "border-mint-500 bg-emerald-50" : "border-slate-200"}`}>
            <span className="block font-semibold text-ink-950">{item.request.company_ids.join(" / ")} · FY {item.request.fiscal_years.join(", ")}</span>
            <span className="mt-1 block text-slate-500">{stages[item.status]} · {new Date(item.created_at).toLocaleString()}</span>
          </button>)}{recentJobs.length === 0 && <p className="text-xs text-slate-500">No reports generated yet.</p>}</div>
        </section>
        <section className="rounded-2xl border border-mint-200 bg-mint-50 p-6">
          <h3 className="mb-2 text-sm font-semibold text-ink-950">Validation first</h3>
          <p className="text-sm leading-6 text-slate-600">Missing and non-comparable data stay unavailable. PDF figures come from cached validated knowledge and existing formulas; optional AI text is labeled as interpretation.</p>
        </section>
      </div>
    </div>
  </div>;
}
