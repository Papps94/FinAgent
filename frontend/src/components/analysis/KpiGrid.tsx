import { AlertCircle, Minus } from "lucide-react";

import type { AnalysisMeasure } from "../../types";
import type { AnalysisDatum } from "./formatters";
import {
  datumMeasure,
  formatDatum,
  metricLabels,
  readableIssue,
  statusClasses,
  statusLabel,
} from "./formatters";

interface KpiGridProps {
  data: AnalysisDatum[];
  measures: AnalysisMeasure[];
  latestYear: number;
  onSourceClick: (sourceId: string) => void;
}

export function KpiGrid({ data, measures, latestYear, onSourceClick }: KpiGridProps) {
  return (
    <section className="analysis-results-kpi" aria-labelledby="kpi-heading">
      <div className="analysis-section-heading mb-4 flex items-center justify-between gap-3">
        <div>
          <p className="analysis-section-kicker text-xs font-semibold uppercase tracking-[0.16em] text-mint-600">Verified snapshot</p>
          <h2 id="kpi-heading" className="mt-1 text-xl font-semibold text-ink-950">
            Key performance indicators
          </h2>
        </div>
        <span className="analysis-period-badge rounded-lg bg-fog-100 px-3 py-1.5 text-xs font-semibold text-slate-500">
          FY {latestYear}
        </span>
      </div>
      <div className="analysis-kpi-grid grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
        {measures.map((measure) => {
          const rows = data.filter(
            (datum) => datum.fiscal_year === latestYear && datumMeasure(datum) === measure,
          );
          return (
            <article
              key={measure}
              className="analysis-kpi-card rounded-2xl border border-slate-200 bg-white p-5 shadow-[0_8px_32px_rgba(20,35,56,0.045)]"
            >
              <div className="analysis-kpi-card-heading mb-4 flex items-center justify-between">
                <h3 className="text-sm font-semibold text-ink-800">{metricLabels[measure]}</h3>
                <span aria-hidden="true" className="analysis-kpi-card-mark" />
              </div>
              <div className="analysis-kpi-rows space-y-4">
                {rows.length === 0 ? (
                  <EmptyKpi />
                ) : (
                  rows.map((datum) => (
                    <div key={`${datum.company_id}-${measure}`} className="analysis-kpi-row">
                      <div className="flex items-start justify-between gap-3">
                        <div>
                          <p className="analysis-kpi-company text-xs font-medium text-slate-500">{datum.company}</p>
                          <p className="analysis-kpi-value mt-1 text-[1.35rem] font-semibold tracking-[-0.03em] text-ink-950 tabular-nums">
                            {formatDatum(datum)}
                          </p>
                        </div>
                        <span className={`analysis-kpi-status rounded-full px-2 py-1 text-[10px] font-semibold ${statusClasses(datum.status)}`}>
                          {statusLabel(datum.status)}
                        </span>
                      </div>
                      {datum.issues[0] && (
                        <p className="mt-2 line-clamp-2 text-xs leading-5 text-slate-500">{readableIssue(datum.issues[0])}</p>
                      )}
                      {datum.source_ids.length > 0 && (
                        <div className="analysis-citation-list mt-2 flex flex-wrap gap-1">
                          {datum.source_ids.map((sourceId) => (
                            <button
                              key={sourceId}
                              type="button"
                              onClick={() => onSourceClick(sourceId)}
                              className="analysis-citation rounded-md bg-mint-400/10 px-1.5 py-0.5 text-[10px] font-bold text-mint-600 hover:bg-mint-400/20"
                              aria-label={`Open source ${sourceId}`}
                            >
                              {sourceId}
                            </button>
                          ))}
                        </div>
                      )}
                    </div>
                  ))
                )}
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}

function EmptyKpi() {
  return (
    <div className="flex items-center gap-2 text-sm text-slate-400">
      <Minus size={16} />
      <span>No observation returned</span>
      <AlertCircle size={14} />
    </div>
  );
}
