import { BarChart3, Check, RefreshCw } from "lucide-react";

import type {
  AnalysisCompanyOption,
  AnalysisMeasure,
  AnalysisMetricOption,
} from "../../types";

interface AnalysisFiltersProps {
  companies: AnalysisCompanyOption[];
  metrics: AnalysisMetricOption[];
  selectedCompanies: string[];
  selectedYears: number[];
  selectedMeasures: AnalysisMeasure[];
  onCompaniesChange: (value: string[]) => void;
  onYearsChange: (value: number[]) => void;
  onMeasuresChange: (value: AnalysisMeasure[]) => void;
  onRun: () => void;
  loading: boolean;
}

export function AnalysisFilters({
  companies,
  metrics,
  selectedCompanies,
  selectedYears,
  selectedMeasures,
  onCompaniesChange,
  onYearsChange,
  onMeasuresChange,
  onRun,
  loading,
}: AnalysisFiltersProps) {
  const years = [...new Set(companies.flatMap((company) => company.fiscal_years))].sort(
    (left, right) => right - left,
  );

  const toggle = <T extends string | number>(current: T[], item: T): T[] =>
    current.includes(item) ? current.filter((value) => value !== item) : [...current, item];

  return (
    <section className="analysis-scope rounded-2xl border border-slate-200 bg-white p-5 shadow-[0_12px_40px_rgba(20,35,56,0.05)]">
      <div className="grid gap-5 xl:grid-cols-[1.1fr_0.9fr_auto] xl:items-end">
        <fieldset>
          <legend className="mb-2.5 text-xs font-semibold uppercase tracking-[0.14em] text-slate-500">
            Companies
          </legend>
          <div className="flex flex-wrap gap-2">
            {companies.map((company) => {
              const selected = selectedCompanies.includes(company.company_id);
              return (
                <button
                  key={company.company_id}
                  type="button"
                  aria-pressed={selected}
                  onClick={() =>
                    onCompaniesChange(toggle(selectedCompanies, company.company_id))
                  }
                  className={`inline-flex items-center gap-2 rounded-xl border px-3.5 py-2 text-sm font-medium transition ${
                    selected
                      ? "border-ink-800 bg-ink-950 text-white"
                      : "border-slate-200 bg-white text-slate-600 hover:border-slate-300 hover:bg-fog-50"
                  }`}
                >
                  {selected && <Check size={14} />}
                  {company.name}
                </button>
              );
            })}
          </div>
        </fieldset>

        <fieldset>
          <legend className="mb-2.5 text-xs font-semibold uppercase tracking-[0.14em] text-slate-500">
            Fiscal years
          </legend>
          <div className="flex flex-wrap gap-2">
            {years.map((year) => {
              const selected = selectedYears.includes(year);
              const supported = companies.some(
                (company) =>
                  selectedCompanies.includes(company.company_id) &&
                  company.fiscal_years.includes(year),
              );
              return (
                <button
                  key={year}
                  type="button"
                  aria-pressed={selected}
                  onClick={() => onYearsChange(toggle(selectedYears, year))}
                  className={`rounded-xl border px-3.5 py-2 text-sm font-semibold tabular-nums transition ${
                    selected
                      ? "border-mint-500 bg-mint-400/12 text-mint-600"
                      : "border-slate-200 bg-white text-slate-600 hover:border-slate-300"
                  } ${supported ? "" : "opacity-55"}`}
                  title={supported ? undefined : "No selected company has this reporting year"}
                >
                  {year}
                </button>
              );
            })}
          </div>
        </fieldset>

        <button
          type="button"
          onClick={onRun}
          disabled={
            loading ||
            selectedCompanies.length === 0 ||
            selectedYears.length === 0 ||
            selectedMeasures.length === 0
          }
          className="inline-flex min-h-10 items-center justify-center gap-2 rounded-xl bg-mint-500 px-5 py-2.5 text-sm font-semibold text-ink-950 shadow-[0_8px_22px_rgba(31,189,137,0.2)] transition hover:bg-mint-400 disabled:cursor-not-allowed disabled:opacity-45"
        >
          {loading ? <RefreshCw size={17} className="animate-spin" /> : <BarChart3 size={17} />}
          {loading ? "Analyzing" : "Run analysis"}
        </button>
      </div>

      <fieldset className="mt-5 border-t border-slate-100 pt-5">
        <legend className="mb-2.5 text-xs font-semibold uppercase tracking-[0.14em] text-slate-500">
          Measures
        </legend>
        <div className="flex flex-wrap gap-2">
          {metrics.map((metric) => {
            const selected = selectedMeasures.includes(metric.key);
            return (
              <button
                key={metric.key}
                type="button"
                aria-pressed={selected}
                onClick={() => onMeasuresChange(toggle(selectedMeasures, metric.key))}
                className={`inline-flex items-center gap-2 rounded-xl border px-3 py-2 text-xs font-semibold transition ${
                  selected
                    ? "border-mint-500 bg-mint-400/12 text-mint-700"
                    : "border-slate-200 bg-white text-slate-500 hover:border-slate-300"
                }`}
              >
                {selected && <Check size={13} />}
                {metric.label}
              </button>
            );
          })}
        </div>
      </fieldset>
    </section>
  );
}
