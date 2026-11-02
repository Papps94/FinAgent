import { FileSearch } from "lucide-react";

import type { AnalysisMeasure } from "../../types";
import type { AnalysisDatum } from "./formatters";
import {
  datumKey,
  datumMeasure,
  formatDatum,
  metricLabels,
  statusClasses,
  statusLabel,
} from "./formatters";

interface ComparisonTableProps {
  data: AnalysisDatum[];
  measures: AnalysisMeasure[];
  companies: { id: string; name: string }[];
  years: number[];
  onSourceClick: (sourceId: string) => void;
}

export function ComparisonTable({
  data,
  measures,
  companies,
  years,
  onSourceClick,
}: ComparisonTableProps) {
  const byKey = new Map(
    data.map((datum) => [datumKey(datum.company_id, datum.fiscal_year, datumMeasure(datum)), datum]),
  );

  return (
    <section className="analysis-comparison rounded-2xl border border-slate-200 bg-white shadow-[0_8px_32px_rgba(20,35,56,0.045)]">
      <div className="analysis-comparison-heading flex flex-col justify-between gap-2 border-b border-slate-200 px-5 py-4 sm:flex-row sm:items-center">
        <div>
          <p className="text-[10px] font-semibold uppercase tracking-[0.16em] text-mint-600">Detail</p>
          <h2 className="mt-1 text-lg font-semibold text-ink-950">Financial comparison</h2>
        </div>
        <p className="text-xs text-slate-500">Validated values · evidence per figure</p>
      </div>
      <p className="analysis-table-hint">Scroll sideways to inspect all selected measures.</p>
      <div className="analysis-comparison-scroll overflow-x-auto scrollbar-subtle" role="region" aria-label="Scrollable financial comparison" tabIndex={0}>
        <table className="analysis-comparison-table w-full min-w-[980px] border-collapse text-left">
          <thead>
            <tr className="border-b border-slate-200 bg-fog-50/70">
              <th className="sticky left-0 z-10 bg-fog-50 px-5 py-3 text-xs font-semibold text-slate-500">Company</th>
              <th className="px-4 py-3 text-xs font-semibold text-slate-500">Year</th>
              {measures.map((measure) => (
                <th key={measure} className="px-4 py-3 text-right text-xs font-semibold text-slate-500">
                  {metricLabels[measure]}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {companies.flatMap((company) =>
              [...years]
                .sort((left, right) => right - left)
                .map((year) => (
                  <tr key={`${company.id}-${year}`} className="analysis-comparison-row border-b border-slate-100 last:border-0">
                    <td className="sticky left-0 bg-white px-5 py-4 text-sm font-semibold text-ink-900">
                      {company.name}
                    </td>
                    <td className="px-4 py-4 text-sm font-medium tabular-nums text-slate-500">{year}</td>
                    {measures.map((measure) => (
                      <MetricCell
                        key={measure}
                        datum={byKey.get(datumKey(company.id, year, measure))}
                        measure={measure}
                        onSourceClick={onSourceClick}
                      />
                    ))}
                  </tr>
                )),
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function MetricCell({
  datum,
  measure: _measure,
  onSourceClick,
}: {
  datum?: AnalysisDatum;
  measure: AnalysisMeasure;
  onSourceClick: (sourceId: string) => void;
}) {
  if (!datum) {
    return <td className="px-4 py-4 text-right text-sm text-slate-400">—</td>;
  }
  return (
    <td className="px-4 py-4 text-right align-top">
      <p className={`text-sm font-semibold tabular-nums ${datum.status === "available" ? "text-ink-900" : "text-slate-400"}`}>
        {formatDatum(datum)}
      </p>
      {datum.status !== "available" && (
        <span className={`mt-1 inline-flex rounded-full px-2 py-0.5 text-[10px] font-semibold ${statusClasses(datum.status)}`}>
          {statusLabel(datum.status)}
        </span>
      )}
      {datum.source_ids.length > 0 && (
        <div className="analysis-citation-list mt-2 flex flex-wrap justify-end gap-1">
          {datum.source_ids.map((sourceId) => (
            <button
              key={sourceId}
              type="button"
              onClick={() => onSourceClick(sourceId)}
              className="analysis-citation inline-flex items-center gap-1 rounded-md bg-fog-100 px-1.5 py-0.5 text-[10px] font-bold text-slate-600 hover:bg-mint-400/15 hover:text-mint-600"
              aria-label={`Open source ${sourceId}`}
            >
              <FileSearch size={10} />
              {sourceId}
            </button>
          ))}
        </div>
      )}
    </td>
  );
}
