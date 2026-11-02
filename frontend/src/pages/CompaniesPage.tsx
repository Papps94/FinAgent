import { RefreshCw } from "lucide-react";
import { Link } from "react-router-dom";
import { PageHeader } from "../components/PageHeader";
import type { CompanyCatalogEntry, YearCoverage } from "../types";
import "./remaining-pages-craft.css";

interface CompaniesPageProps {
  companies: CompanyCatalogEntry[];
  loading: boolean;
  error: string | null;
  onRetry: () => void;
}

function coverageLabel(year: YearCoverage) {
  if (year.validated_knowledge_fact_count) return `${year.validated_knowledge_fact_count} validated knowledge facts${year.indexed_document_count ? "" : " · comparative year; no standalone indexed PDF"}`;
  if (year.verified_fact_count) return `${year.verified_fact_count} verified facts`;
  if (year.cached_statement_types.length) return `${year.cached_statement_types.length} cached statement ${year.cached_statement_types.length === 1 ? "type" : "types"}; no verified legacy facts`;
  if (year.indexed_document_count) return "Indexed; run analysis for financial knowledge";
  return "Verified facts; original indexed PDF unavailable";
}

export function CompaniesPage({ companies, loading, error, onRetry }: CompaniesPageProps) {
  return <div className="companies-workspace min-h-screen px-4 py-8 sm:px-7 lg:px-10 lg:py-10 xl:px-12"><div className="mx-auto max-w-[1440px]">
    <PageHeader eyebrow="Company universe" title="Companies" description="Profiles, indexed reports, and verified facts in one catalog. Coverage varies by company and fiscal year." />
    {loading && <div className="mt-8 grid gap-5 md:grid-cols-2">{[0, 1].map((item) => <div key={item} className="h-64 animate-pulse rounded-3xl bg-slate-200/60" />)}</div>}
    {error && !loading && <div className="mt-8 rounded-2xl border border-rose-200 bg-rose-50 p-5 text-sm text-rose-700"><p>{error}</p><button onClick={onRetry} className="mt-3 inline-flex items-center gap-2 font-semibold"><RefreshCw size={14} /> Retry</button></div>}
    {!loading && !error && <section className="mt-8 grid gap-5 lg:grid-cols-2">{companies.map((company) => <article key={company.company_id} className="rounded-3xl border border-slate-200 bg-white p-6 shadow-sm sm:p-7">
      <div className="flex items-start gap-4"><span aria-hidden="true" className="company-monogram grid size-12 shrink-0 place-items-center rounded-2xl bg-ink-950 text-white">{company.name.slice(0, 1)}</span><div><h2 className="text-2xl font-semibold text-ink-950">{company.name}</h2><p className="text-xs text-slate-500">{company.has_profile ? `${company.industry} · ${company.headquarters}` : "Discovered from financial data · profile not yet provided"}</p></div></div>
      {company.description && <p className="mt-4 text-sm leading-6 text-slate-600">{company.description}</p>}
      <div className="mt-5 space-y-2 border-t border-slate-100 pt-4">{company.years.length ? company.years.map((year) => <div key={year.fiscal_year} className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-fog-50 p-3 text-sm"><div><span className="font-semibold text-ink-900">FY {year.fiscal_year}</span><p className="text-xs text-slate-500">{coverageLabel(year)}</p></div><div className="flex gap-3 text-xs font-semibold"><Link to={`/documents?company=${encodeURIComponent(company.company_id)}&year=${year.fiscal_year}`} className="text-slate-600">Documents</Link><Link to={`/analysis?company=${encodeURIComponent(company.company_id)}&year=${year.fiscal_year}`} className="text-mint-700">Analysis →</Link></div></div>) : <p className="text-sm text-slate-500">No indexed report or verified facts yet.</p>}</div>
      <Link to={`/reports?company=${encodeURIComponent(company.company_id)}`} className="mt-4 inline-block text-xs font-semibold text-mint-700">Prepare a report →</Link>
    </article>)}{companies.length === 0 && <p className="text-sm text-slate-500">No companies found. Upload a report to begin.</p>}</section>}
  </div></div>;
}
