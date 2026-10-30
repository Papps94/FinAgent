import { Download, FileText, LoaderCircle, RefreshCw } from "lucide-react";
import { useEffect, useState } from "react";

import { financialReportDownloadUrl, getFinancialReport, retryFinancialReport } from "../api";
import type { FinancialReportJob } from "../types";

const stages: Record<FinancialReportJob["status"], string> = {
  queued: "Queued", preparing: "Preparing validated data", commentary: "Writing commentary",
  rendering: "Rendering PDF", completed: "Ready to download", failed: "Generation failed",
};

export function ChatReportCard({ initialJob }: { initialJob: FinancialReportJob }) {
  const [job, setJob] = useState<FinancialReportJob | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [retrying, setRetrying] = useState(false);
  const [refreshKey, setRefreshKey] = useState(0);

  useEffect(() => {
    let active = true;
    let timer: number | undefined;
    // Saved conversations contain the job snapshot from when /ask returned.
    // Check the current job before displaying any status, including on reload.
    setJob(null);
    setError(null);

    async function refresh() {
      try {
        const updated = await getFinancialReport(initialJob.report_id);
        if (!active) return;
        setJob(updated);
        setError(null);
        if (updated.status !== "completed" && updated.status !== "failed") {
          timer = window.setTimeout(() => void refresh(), 1000);
        }
      } catch {
        if (!active) return;
        setError("Could not refresh report status. Retry status check below.");
        timer = window.setTimeout(() => void refresh(), 3000);
      }
    }

    void refresh();
    return () => { active = false; if (timer !== undefined) window.clearTimeout(timer); };
  }, [initialJob.report_id, refreshKey]);

  async function retry() {
    if (!job || job.status !== "failed") return;
    setRetrying(true);
    setError(null);
    try {
      await retryFinancialReport(job.report_id);
      setRefreshKey((current) => current + 1);
    } catch {
      setError("The report could not be retried. Please try again.");
    } finally {
      setRetrying(false);
    }
  }

  const request = job?.request ?? initialJob.request;
  const companies = request.company_ids.map((id) => id.charAt(0).toUpperCase() + id.slice(1)).join(" & ");
  const years = request.fiscal_years.join("–");
  const status = error ? "unavailable" : job?.status ?? "checking";
  const running = status === "checking" || ["queued", "preparing", "commentary", "rendering"].includes(status);
  const explanation = status === "completed"
    ? "Your financial report is ready. Download the PDF below."
    : status === "failed"
      ? "The report could not be completed. You can retry the same job below."
      : status === "unavailable"
        ? "The latest report status is temporarily unavailable. We will check again automatically."
        : status === "checking"
          ? "Checking the latest status of your financial report…"
          : "Your financial report is being prepared. This card will update automatically.";
  return <div>
  <p className="text-sm leading-6 text-ink-800" aria-live="polite">{explanation}</p>
  <section className="mt-4 rounded-2xl border border-emerald-200 bg-gradient-to-br from-emerald-50 to-white p-5 shadow-sm" aria-label="Financial report job">
    <div className="flex flex-wrap items-start justify-between gap-3">
      <div className="flex items-start gap-3">
        <div className="grid size-10 shrink-0 place-items-center rounded-xl bg-emerald-100 text-mint-600"><FileText size={19} /></div>
        <div>
          <p className="text-xs font-semibold uppercase tracking-widest text-mint-600">Financial research report</p>
          <h3 className="mt-1 text-base font-semibold text-ink-950">{companies} · FY {years}</h3>
          <p className="mt-1 text-xs text-slate-600">{request.report_type === "company_comparison" ? "Company comparison" : "Company analysis"}
            {request.focus_areas?.length ? ` · Focus: ${request.focus_areas.map((area) => area.replace("_", " ")).join(", ")}` : ""}</p>
        </div>
      </div>
      <span role="status" className="inline-flex items-center gap-1.5 rounded-full bg-white px-3 py-1.5 text-xs font-medium text-ink-800 ring-1 ring-slate-200">
        {running && <LoaderCircle size={13} className="animate-spin" />}
        {status === "checking" ? "Checking status" : status === "unavailable" ? "Status unavailable" : stages[status]}
      </span>
    </div>
    {status === "completed" && job && <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-emerald-100 pt-4">
        <p className="text-xs text-slate-600">{job.report_mode === "gpt_directed" ? "GPT-directed research · validated financial data" : "Commentary: " + (job.commentary_source === "ai_interpretation" ? "source-checked AI interpretation" : "deterministic financial observations")}
          {job.model_used ? ` · Model: ${job.model_used}` : ""}
          {job.reasoning_effort_used ? ` · Reasoning: ${job.reasoning_effort_used === "xhigh" ? "Extra High" : job.reasoning_effort_used.charAt(0).toUpperCase() + job.reasoning_effort_used.slice(1)}` : ""}</p>
      <a href={financialReportDownloadUrl(job.report_id)} download className="inline-flex items-center gap-2 rounded-lg bg-ink-950 px-4 py-2 text-sm font-medium text-white hover:bg-ink-800"><Download size={15} /> Download PDF</a>
    </div>}
    {status === "failed" && job && <div className="mt-4 border-t border-rose-100 pt-4 text-sm text-rose-700">
      <p>{job.error_message || "The report could not be generated safely."}</p>
      <button type="button" disabled={retrying || job.attempt_count >= job.max_attempts} onClick={() => void retry()} className="mt-2 inline-flex items-center gap-2 font-semibold disabled:opacity-50"><RefreshCw size={14} /> Retry report</button>
    </div>}
    {error && <div className="mt-4 text-sm text-rose-700">{error} <button type="button" onClick={() => setRefreshKey((current) => current + 1)} className="font-semibold underline">Check status</button></div>}
  </section></div>;
}
