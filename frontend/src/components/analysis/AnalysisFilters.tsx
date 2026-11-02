import { ArrowUpRight, BarChart3, Check, RefreshCw } from "lucide-react";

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
  const groups = [
    { kind: "fact", title: "Reported figures", description: "Validated values from financial statements" },
    { kind: "calculated", title: "Calculated metrics", description: "Ratios and changes from compatible inputs" },
  ] as const;

  return (
    <section className="analysis-scope analysis-control-panel rounded-2xl border border-slate-200 bg-white p-5 shadow-[0_12px_40px_rgba(20,35,56,0.05)]">
      <div className="grid gap-5 xl:grid-cols-[1.1fr_0.9fr_auto] xl:items-end">
        <fieldset>
          <legend className="analysis-control-label mb-2.5 text-xs font-semibold uppercase tracking-[0.14em] text-slate-500">
            Companies
          </legend>
          <div className="analysis-company-controls flex flex-wrap gap-2">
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
                  className="analysis-company-toggle"
                >
                  <span className="analysis-company-initial" aria-hidden="true">{company.name.slice(0, 1)}</span>
                  <span>{company.name}</span>
                  <Check size={14} className="analysis-company-check" aria-hidden="true" />
                </button>
              );
            })}
          </div>
        </fieldset>

        <fieldset>
          <legend className="analysis-control-label mb-2.5 text-xs font-semibold uppercase tracking-[0.14em] text-slate-500">
            Fiscal years
          </legend>
          <div className="analysis-year-controls flex flex-wrap gap-2">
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
                  aria-label={String(year)}
                  onClick={() => onYearsChange(toggle(selectedYears, year))}
                  className={`analysis-year-toggle ${supported ? "" : "analysis-year-unsupported"}`}
                  title={supported ? undefined : "No selected company has this reporting year"}
                >
                  <span aria-hidden="true">FY</span><strong>{year}</strong>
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
          className="analysis-run-command"
        >
          <span className="analysis-run-icon">{loading ? <RefreshCw size={17} className="animate-spin" /> : <BarChart3 size={17} />}</span>
          <span>{loading ? "Analyzing" : "Run analysis"}</span>
          <ArrowUpRight size={16} className="analysis-run-arrow" aria-hidden="true" />
        </button>
      </div>

      <fieldset className="analysis-measure-fieldset mt-5 border-t border-slate-100 pt-5">
        <legend className="analysis-control-label mb-2.5 text-xs font-semibold uppercase tracking-[0.14em] text-slate-500">
          Measures
        </legend>
        <p className="analysis-measure-count" role="status">{selectedMeasures.length} of {metrics.length} selected</p>
        <div className="analysis-measure-groups">
          {groups.map((group) => {
            const items = metrics.filter((metric) => metric.kind === group.kind);
            if (!items.length) return null;
            return <div className="analysis-measure-group" key={group.kind}>
              <div className="analysis-measure-group-heading"><strong>{group.title}</strong><span>{group.description}</span></div>
              <div className="analysis-measure-grid">{items.map((metric) => {
                const selected = selectedMeasures.includes(metric.key);
                return <button
                  key={metric.key}
                  type="button"
                  aria-label={metric.label}
                  aria-pressed={selected}
                  onClick={() => onMeasuresChange(toggle(selectedMeasures, metric.key))}
                  className="analysis-measure-toggle"
                >
                  <span className="analysis-measure-name">{metric.label}</span>
                  <span className="analysis-measure-bottom"><span aria-hidden="true">{metric.unit === "currency" ? "Currency" : metric.unit === "percent" ? "Percent" : "Ratio"}</span><span className="analysis-measure-check" aria-hidden="true"><Check size={13} /></span></span>
                </button>;
              })}</div>
            </div>;
          })}
        </div>
      </fieldset>
    </section>
  );
}
