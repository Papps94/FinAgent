import type { CompanyCatalogEntry } from "../types";

interface CoveragePreviewProps {
  catalog: CompanyCatalogEntry[];
  companyIds: string[];
  years: number[];
  mode: "analysis" | "report";
}

export function CoveragePreview({ catalog, companyIds, years, mode }: CoveragePreviewProps) {
  if (!companyIds.length || !years.length) return null;
  const rows = companyIds.flatMap((companyId) => years.map((year) => {
    const company = catalog.find((item) => item.company_id === companyId);
    return { companyId, name: company?.name ?? companyId, year,
      coverage: company?.years.find((item) => item.fiscal_year === year) };
  }));
  return <section aria-label="Financial data availability" className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
    <h2 className="text-sm font-semibold text-ink-950">Financial data availability</h2>
    <p className="mt-1 text-xs leading-5 text-slate-500">Indexed PDF, validated knowledge, and verified legacy facts are distinct. Comparative-year facts may come from a later report; individual measures are confirmed in Analysis.</p>
    <div className="mt-4 grid gap-2 sm:grid-cols-2 xl:grid-cols-3">{rows.map(({ companyId, name, year, coverage }) => {
      const label = !coverage ? "No report or verified facts" : coverage.validated_knowledge_fact_count
        ? `${coverage.validated_knowledge_fact_count} validated knowledge facts${coverage.indexed_document_count ? "" : " (comparative year)"}`
        : coverage.verified_fact_count
        ? `${coverage.verified_fact_count} verified legacy facts`
        : coverage.cached_statement_types.length ? `${coverage.cached_statement_types.length} cached statement types`
        : coverage.indexed_document_count ? "PDF indexed; analysis needed" : "No indexed PDF";
      return <div key={`${companyId}-${year}`} className="rounded-xl border border-slate-200 bg-fog-50 p-3 text-xs">
        <p className="font-semibold text-ink-950">{name} · FY {year}</p><p className="mt-1 text-slate-600">{label}</p>
        {mode === "report" && (!coverage || (!coverage.validated_knowledge_fact_count && !coverage.verified_fact_count && !coverage.cached_statement_types.length)) && <a href={`/analysis?company=${encodeURIComponent(companyId)}&year=${year}`} className="mt-2 inline-block font-semibold text-mint-700">Run Analysis →</a>}
        {mode === "analysis" && coverage?.indexed_document_count === 0 && <a href={`/documents?company=${encodeURIComponent(companyId)}&year=${year}`} className="mt-2 inline-block font-semibold text-mint-700">Check documents →</a>}
      </div>;
    })}</div>
  </section>;
}
