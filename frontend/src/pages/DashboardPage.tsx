import { ArrowUpRight, MessageSquareText } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";

import { getCompanyCatalog, getFinancialReports } from "../api";
import type { CompanyCatalogEntry, DiscoveredDocument, FinancialReportJob, YearCoverage } from "../types";
import "./remaining-pages-craft.css";

interface DashboardPageProps {
  companies: CompanyCatalogEntry[];
  documents: DiscoveredDocument[];
  backendStatus: "checking" | "online" | "offline";
  loading: boolean;
}

type CoverageTone = "validated" | "pending" | "missing";

function coverageState(company: CompanyCatalogEntry, year: YearCoverage | undefined) {
  const analysisUrl = `/analysis?company=${encodeURIComponent(company.company_id)}&year=${year?.fiscal_year ?? ""}`;
  const documentsUrl = `/documents?company=${encodeURIComponent(company.company_id)}&year=${year?.fiscal_year ?? ""}`;
  if (!year) return { title: "No coverage", detail: "", tone: "missing" as CoverageTone, href: documentsUrl };
  if (year.validated_knowledge_fact_count > 0) return {
    title: "Validated data", detail: `${year.validated_knowledge_fact_count} financial facts`,
    note: year.indexed_document_count ? "" : "Comparative data; no standalone PDF",
    tone: "validated" as CoverageTone, href: analysisUrl,
  };
  if (year.verified_fact_count > 0) return {
    title: "Verified facts", detail: `${year.verified_fact_count} financial facts`,
    note: year.indexed_document_count ? "" : "Comparative data; no standalone PDF",
    tone: "validated" as CoverageTone, href: analysisUrl,
  };
  if (year.cached_statement_types.length > 0) return {
    title: "Statements cached", detail: "Validation not complete", note: "",
    tone: "pending" as CoverageTone, href: analysisUrl,
  };
  if (year.indexed_document_count > 0) return {
    title: "PDF indexed", detail: "Run Analysis to validate", note: "",
    tone: "pending" as CoverageTone, href: analysisUrl,
  };
  return { title: "No indexed PDF", detail: "View documents", note: "", tone: "missing" as CoverageTone, href: documentsUrl };
}

const toneStyles: Record<CoverageTone, string> = {
  validated: "bg-mint-500",
  pending: "bg-amber-500",
  missing: "bg-slate-300",
};

function CoverageLink({ company, year, compact = false }: {
  company: CompanyCatalogEntry;
  year: YearCoverage | undefined;
  compact?: boolean;
}) {
  const state = coverageState(company, year);
  if (!year) return <span className="text-sm text-slate-400" aria-label={`${company.name}: no coverage`}>—</span>;
  return <Link to={state.href}
    aria-label={`${company.name} FY${year.fiscal_year}: ${state.title}. ${state.detail}${state.note ? `. ${state.note}` : ""}`}
    className={`group block rounded-lg p-2 -m-2 outline-none focus-visible:ring-2 focus-visible:ring-mint-500 ${compact ? "min-w-0" : "min-w-[142px]"}`}>
    <span className="flex items-center gap-2 text-sm font-semibold leading-5 text-ink-950 group-hover:text-mint-600">
      <span className={`size-2 shrink-0 rounded-full ${toneStyles[state.tone]}`} aria-hidden="true" />
      {state.title}
    </span>
    <span className="mt-1 block text-xs leading-4 text-slate-600">{state.detail}</span>
    {state.note && <span className="mt-1 block text-[11px] leading-4 text-slate-500">{state.note}</span>}
  </Link>;
}

function ReportStatus({ status }: { status: FinancialReportJob["status"] }) {
  const label = status === "completed" ? "Ready" : status === "failed" ? "Needs attention" : "In progress";
  return <span className={`text-xs font-semibold ${status === "completed" ? "text-mint-600" : status === "failed" ? "text-rose-600" : "text-amber-700"}`}>{label}</span>;
}

export function DashboardPage({ companies, backendStatus, loading }: DashboardPageProps) {
  const [refreshedCatalog, setRefreshedCatalog] = useState<CompanyCatalogEntry[] | null>(null);
  const [catalogError, setCatalogError] = useState(false);
  const [recentReports, setRecentReports] = useState<FinancialReportJob[]>([]);
  const [reportsLoading, setReportsLoading] = useState(true);
  const [reportsError, setReportsError] = useState(false);

  useEffect(() => {
    let active = true;
    void getCompanyCatalog().then((items) => { if (active) setRefreshedCatalog(items); })
      .catch(() => { if (active) setCatalogError(true); });
    void getFinancialReports().then((items) => { if (active) setRecentReports(items.slice(0, 3)); })
      .catch(() => { if (active) setReportsError(true); })
      .finally(() => { if (active) setReportsLoading(false); });
    return () => { active = false; };
  }, []);

  const catalog = refreshedCatalog ?? companies;
  const isLoading = loading && refreshedCatalog === null;
  const years = useMemo(() => [...new Set(catalog.flatMap((company) => company.years.map((year) => year.fiscal_year)))].sort((a, b) => b - a), [catalog]);
  const allCoverage = catalog.flatMap((company) => company.years);
  const indexed = allCoverage.reduce((total, year) => total + year.indexed_document_count, 0);
  const validated = allCoverage.filter((year) => year.verified_fact_count > 0 || year.validated_knowledge_fact_count > 0).length;
  const pending = catalog.flatMap((company) => company.years
    .filter((year) => year.indexed_document_count > 0 && year.verified_fact_count === 0 && year.validated_knowledge_fact_count === 0)
    .map((year) => ({ company, year })));
  const names = Object.fromEntries(catalog.map((company) => [company.company_id, company.name]));

  return <div className="dashboard-workspace min-h-screen bg-fog-50 px-4 py-8 sm:px-7 lg:px-10 lg:py-10 xl:px-12">
    <div className="mx-auto max-w-[1480px] space-y-8">
      <header className="flex flex-col gap-5 border-b border-slate-200 pb-7 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <h1 className="text-[2rem] font-semibold leading-[1.08] tracking-[-0.045em] text-ink-950 sm:text-[2.65rem]">Your financial research desk</h1>
          <p className="mt-3 max-w-2xl text-sm leading-6 text-slate-600 sm:text-base">See which reports are indexed, which periods have validated financial data, and where to investigate next.</p>
        </div>
        <Link to="/assistant" className="inline-flex w-fit shrink-0 items-center gap-3 rounded-xl bg-ink-950 px-5 py-3 text-sm font-semibold text-white outline-none hover:bg-ink-800 focus-visible:ring-2 focus-visible:ring-mint-500 focus-visible:ring-offset-2">
          <MessageSquareText size={17} /> Ask the Assistant
        </Link>
      </header>

      {(backendStatus === "offline" || catalogError) && <p role="alert" className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-900">
        {backendStatus === "offline" ? "The API is offline. Coverage may be out of date." : "Coverage could not be refreshed. Showing the most recent available data."}
      </p>}

      <section aria-label="Research coverage summary" className="flex flex-wrap gap-x-7 gap-y-2 border-b border-slate-200 pb-6 text-sm text-slate-600">
        <span><strong className="mr-1 font-semibold tabular-nums text-ink-950">{isLoading ? "—" : catalog.length}</strong> companies</span>
        <span><strong className="mr-1 font-semibold tabular-nums text-ink-950">{isLoading ? "—" : indexed}</strong> indexed reports</span>
        <span><strong className="mr-1 font-semibold tabular-nums text-ink-950">{isLoading ? "—" : validated}</strong> company-years with validated data</span>
      </section>

      <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1fr)_310px]">
        <section aria-labelledby="coverage-title" className="overflow-hidden rounded-[24px] border border-slate-200 bg-white shadow-[0_12px_36px_rgba(7,17,31,0.045)]">
          <div className="flex flex-wrap items-end justify-between gap-4 bg-ink-950 px-5 py-6 text-white sm:px-7">
            <div>
              <h2 id="coverage-title" className="text-xl font-semibold tracking-[-0.025em] sm:text-2xl">Coverage ledger</h2>
              <p className="mt-2 max-w-xl text-sm leading-5 text-slate-300">Financial data and original PDF coverage are tracked separately. Open a period to investigate it.</p>
            </div>
            <Link to="/companies" className="text-xs font-semibold text-mint-400 outline-none hover:underline focus-visible:ring-2 focus-visible:ring-mint-400">Full company catalog</Link>
          </div>
          {isLoading ? <p className="px-7 py-12 text-sm text-slate-600">Loading company coverage…</p>
            : catalog.length === 0 ? <div className="px-7 py-12"><p className="font-semibold text-ink-950">No reports in the research desk yet.</p><p className="mt-2 text-sm text-slate-600">Upload a financial report to begin building coverage.</p><Link to="/documents" className="mt-4 inline-block text-sm font-semibold text-mint-600">Go to Documents</Link></div>
              : <>
                <div className="hidden overflow-x-auto md:block">
                  <table className="w-full min-w-[650px] border-collapse text-left" aria-label="Company and fiscal-year coverage">
                    <thead><tr className="border-b border-slate-200 bg-slate-50/80 text-xs font-semibold text-slate-600">
                      <th scope="col" className="w-40 px-7 py-4">Company</th>
                      {years.map((year) => <th scope="col" key={year} className="px-5 py-4 tabular-nums">FY {year}</th>)}
                    </tr></thead>
                    <tbody>{catalog.map((company) => <tr key={company.company_id} className="border-b border-slate-100 last:border-0">
                      <th scope="row" className="px-7 py-6 align-top text-base font-semibold text-ink-950">{company.name}</th>
                      {years.map((year) => <td key={year} className="px-5 py-6 align-top"><CoverageLink company={company} year={company.years.find((item) => item.fiscal_year === year)} /></td>)}
                    </tr>)}</tbody>
                  </table>
                </div>
                <div className="divide-y divide-slate-100 md:hidden">
                  {catalog.map((company) => <div key={company.company_id} className="px-5 py-5">
                    <h3 className="mb-4 text-base font-semibold text-ink-950">{company.name}</h3>
                    {company.years.length ? <div className="space-y-0 divide-y divide-slate-100">
                      {company.years.map((year) => <div key={year.fiscal_year} className="grid grid-cols-[70px_minmax(0,1fr)] gap-3 py-3 first:pt-0 last:pb-0">
                        <span className="text-sm font-semibold tabular-nums text-slate-600">FY {year.fiscal_year}</span>
                        <CoverageLink company={company} year={year} compact />
                      </div>)}
                    </div> : <Link to={`/documents?company=${encodeURIComponent(company.company_id)}`} className="text-sm font-medium text-mint-600">No reports yet. Open Documents</Link>}
                  </div>)}
                </div>
              </>}
          <div className="border-t border-slate-200 bg-slate-50/80 px-5 py-4 text-xs leading-5 text-slate-600 sm:px-7">
            Validated data does not mean every metric is available. Comparative years can come from a later report without a separate PDF.
          </div>
        </section>

        <aside className="space-y-6">
          {pending.length > 0 && <section aria-labelledby="next-step-title" className="rounded-[20px] border border-amber-200 bg-amber-50/65 px-5 py-5">
            <h2 id="next-step-title" className="text-sm font-semibold text-ink-950">Ready for validation</h2>
            <p className="mt-2 text-sm leading-5 text-slate-700">{pending.length} indexed {pending.length === 1 ? "period needs" : "periods need"} financial analysis before figures can be treated as validated.</p>
            <Link to={`/analysis?company=${encodeURIComponent(pending[0].company.company_id)}&year=${pending[0].year.fiscal_year}`}
              className="mt-4 inline-flex items-center gap-1.5 text-sm font-semibold text-ink-950 outline-none hover:underline focus-visible:ring-2 focus-visible:ring-mint-500">Run Analysis for {pending[0].company.name} FY{pending[0].year.fiscal_year}<ArrowUpRight size={15} /></Link>
          </section>}
          <section aria-labelledby="recent-title" className="rounded-[20px] border border-slate-200 bg-white px-5 py-5">
            <div className="flex items-baseline justify-between gap-3"><h2 id="recent-title" className="text-base font-semibold text-ink-950">Recent reports</h2><Link to="/reports" className="text-xs font-semibold text-mint-600 hover:underline">View all</Link></div>
            {reportsLoading ? <p className="mt-5 text-sm text-slate-600">Loading recent work…</p>
              : reportsError ? <p className="mt-5 text-sm text-slate-600">Recent reports could not be loaded. Open Reports to retry.</p>
                : recentReports.length ? <div className="mt-4 divide-y divide-slate-100">{recentReports.map((job) => <div key={job.report_id} className="py-3 first:pt-0 last:pb-0">
                  <p className="text-sm font-semibold leading-5 text-ink-950">{job.request.company_ids.map((id) => names[id] ?? id).join(" and ")}</p>
                  <p className="mt-1 text-xs text-slate-600">FY {job.request.fiscal_years.join(", ")} <span className="mx-1 text-slate-300">/</span> <ReportStatus status={job.status} /></p>
                  <p className="mt-1 text-[11px] text-slate-500">{new Date(job.created_at).toLocaleString(undefined, { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" })}</p>
                </div>)}</div>
                  : <p className="mt-5 text-sm leading-5 text-slate-600">No reports yet. Create one from validated data when you are ready.</p>}
          </section>
        </aside>
      </div>

      <nav aria-label="Research workflow" className="grid gap-3 border-t border-slate-200 pt-6 sm:grid-cols-3">
        {[
          { to: "/documents", title: "Documents", detail: "Inspect indexed PDFs and processing status" },
          { to: "/analysis", title: "Financial Analysis", detail: "Validate statements and compare periods" },
          { to: "/reports", title: "Financial Reports", detail: "Build PDFs and revisit completed work" },
        ].map((item) => <Link key={item.to} to={item.to} className="group flex items-start justify-between gap-3 rounded-xl px-3 py-3 outline-none hover:bg-white focus-visible:ring-2 focus-visible:ring-mint-500">
          <span><span className="block text-sm font-semibold text-ink-950">{item.title}</span><span className="mt-1 block text-xs leading-5 text-slate-600">{item.detail}</span></span>
          <ArrowUpRight size={16} className="mt-0.5 shrink-0 text-slate-400 group-hover:text-mint-600" />
        </Link>)}
      </nav>
    </div>
  </div>;
}
