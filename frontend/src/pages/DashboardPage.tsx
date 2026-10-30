import { ArrowRight, Building2, FileText, LineChart, MessageSquareText } from "lucide-react";
import { Link } from "react-router-dom";
import { PageHeader } from "../components/PageHeader";
import type { CompanyCatalogEntry, DiscoveredDocument } from "../types";

interface DashboardPageProps {
  companies: CompanyCatalogEntry[];
  documents: DiscoveredDocument[];
  backendStatus: "checking" | "online" | "offline";
  loading: boolean;
}

export function DashboardPage({ companies, backendStatus, loading }: DashboardPageProps) {
  const years = companies.flatMap((company) => company.years);
  const indexed = years.reduce((total, year) => total + year.indexed_document_count, 0);
  const withFacts = years.filter((year) => year.verified_fact_count > 0 || year.validated_knowledge_fact_count > 0).length;
  const counts = [
    { label: "Companies discovered", value: companies.length, icon: Building2 },
    { label: "Indexed reports", value: indexed, icon: FileText },
    { label: "Company-years with verified facts", value: withFacts, icon: LineChart },
  ];
  return <div className="soft-grid min-h-screen px-4 py-8 sm:px-7 lg:px-10 lg:py-10 xl:px-12">
    <div className="mx-auto max-w-[1440px] space-y-7">
      <PageHeader eyebrow="Research command center" title="Financial intelligence, grounded in evidence."
        description="Move from indexed documents to validated analysis, source-backed research, and downloadable reports."
        action={<Link to="/assistant" className="inline-flex items-center gap-2 rounded-xl bg-ink-950 px-4 py-3 text-sm font-semibold text-white">Open AI Assistant <ArrowRight size={16} /></Link>} />
      {backendStatus === "offline" && <p role="alert" className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700">The API is offline. Coverage cannot be refreshed.</p>}
      <section className="grid gap-4 md:grid-cols-3" aria-label="Live coverage">
        {counts.map(({ label, value, icon: Icon }) => <article key={label} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <Icon size={19} className="text-mint-600" /><p className="mt-4 text-3xl font-semibold tabular-nums text-ink-950">{loading ? "—" : value}</p>
          <p className="mt-1 text-sm text-slate-500">{label}</p>
        </article>)}
      </section>
      <section className="rounded-3xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3"><div><h2 className="text-xl font-semibold text-ink-950">Coverage by company</h2><p className="mt-1 text-sm text-slate-500">Indexing and verified financial facts are separate stages.</p></div><Link to="/companies" className="text-sm font-semibold text-mint-700">View company catalog →</Link></div>
        <div className="mt-5 grid gap-3 md:grid-cols-2 xl:grid-cols-3">
          {companies.map((company) => <article key={company.company_id} className="rounded-2xl border border-slate-200 p-4">
            <h3 className="font-semibold text-ink-950">{company.name}</h3>
            <p className="mt-1 text-xs text-slate-500">{company.years.length ? company.years.map((year) => year.fiscal_year).join(" · ") : "No indexed years"}</p>
            <div className="mt-4 flex flex-wrap gap-2">{company.years.map((year) => <span key={year.fiscal_year} className={`rounded-lg px-2 py-1 text-xs ${year.validated_knowledge_fact_count || year.verified_fact_count ? "bg-emerald-50 text-emerald-800" : "bg-amber-50 text-amber-800"}`}>FY{year.fiscal_year}: {year.validated_knowledge_fact_count ? `${year.validated_knowledge_fact_count} knowledge facts` : year.verified_fact_count ? `${year.verified_fact_count} verified legacy facts` : year.indexed_document_count ? "index only" : "no indexed PDF"}</span>)}</div>
            <div className="mt-4 flex gap-4 text-xs font-semibold"><Link to={`/analysis?company=${encodeURIComponent(company.company_id)}`} className="text-mint-700">Analyze →</Link><Link to={`/documents?company=${encodeURIComponent(company.company_id)}`} className="text-slate-600">Documents →</Link></div>
          </article>)}
          {!loading && companies.length === 0 && <p className="text-sm text-slate-500">No company coverage is available yet. Upload a financial report to begin.</p>}
        </div>
      </section>
      <section className="grid gap-4 md:grid-cols-3">
        {[
          { to: "/documents", icon: FileText, title: "Documents", detail: "Upload, index and inspect original reports." },
          { to: "/analysis", icon: LineChart, title: "Financial Analysis", detail: "Run validated statement analysis and inspect coverage." },
          { to: "/reports", icon: MessageSquareText, title: "Financial Reports", detail: "Generate PDFs and return to recent jobs." },
        ].map(({ to, icon: Icon, title, detail }) => <Link key={to} to={to} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm transition hover:border-mint-400"><Icon size={20} className="text-mint-600" /><h3 className="mt-4 font-semibold text-ink-950">{title}</h3><p className="mt-1 text-sm text-slate-500">{detail}</p><span className="mt-4 inline-block text-xs font-semibold text-mint-700">Open →</span></Link>)}
      </section>
    </div>
  </div>;
}
