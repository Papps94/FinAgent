import { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import type { AnalysisComparison, AnalysisMeasure } from "../../types";
import type { AnalysisDatum } from "./formatters";
import { chartUnit, chartValue, datumMeasure, metricLabels } from "./formatters";

interface FinancialChartsProps {
  data: AnalysisDatum[];
  measures: AnalysisMeasure[];
  companyNames: Record<string, string>;
  years: number[];
  comparisons: AnalysisComparison[];
}

const colors = ["#0e7779", "#6779b4", "#b27a53", "#776594"];

function MetricTabs({
  value,
  onChange,
  measures,
}: {
  value: AnalysisMeasure;
  onChange: (measure: AnalysisMeasure) => void;
  measures: AnalysisMeasure[];
}) {
  return (
    <div className="analysis-chart-tabs flex max-w-full gap-1 overflow-x-auto rounded-xl bg-fog-100 p-1 scrollbar-subtle">
      {measures.map((measure) => (
        <button
          key={measure}
          type="button"
          aria-pressed={value === measure}
          onClick={() => onChange(measure)}
          className={`whitespace-nowrap rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
            value === measure ? "bg-white text-ink-900 shadow-sm" : "text-slate-500 hover:text-ink-700"
          }`}
        >
          {metricLabels[measure]}
        </button>
      ))}
    </div>
  );
}

export function FinancialCharts({
  data,
  measures,
  companyNames,
  years,
  comparisons,
}: FinancialChartsProps) {
  const [trendMetric, setTrendMetric] = useState<AnalysisMeasure>(measures[0] ?? "revenue");
  const [comparisonMetric, setComparisonMetric] = useState<AnalysisMeasure>(
    measures[0] ?? "revenue",
  );
  const companyIds = [...new Set(data.map((datum) => datum.company_id))];
  const sortedYears = [...years].sort((left, right) => left - right);
  const latestYear = Math.max(...years);

  useEffect(() => {
    const fallback = measures[0];
    if (!fallback) return;
    if (!measures.includes(trendMetric)) setTrendMetric(fallback);
    if (!measures.includes(comparisonMetric)) setComparisonMetric(fallback);
  }, [comparisonMetric, measures, trendMetric]);

  const trendData = useMemo(
    () =>
      sortedYears.map((year) => {
        const row: Record<string, number | string | null> = { year };
        for (const companyId of companyIds) {
          const datum = data.find(
            (item) =>
              item.company_id === companyId &&
              item.fiscal_year === year &&
              datumMeasure(item) === trendMetric,
          );
          if (datum) row[companyId] = chartValue(datum);
        }
        return row;
      }),
    [companyIds, data, sortedYears, trendMetric],
  );

  const comparisonData = useMemo(
    () =>
      companyIds.map((companyId) => {
        const datum = data.find(
          (item) =>
            item.company_id === companyId &&
            item.fiscal_year === latestYear &&
            datumMeasure(item) === comparisonMetric,
        );
        return {
          company: companyNames[companyId] ?? companyId,
          value: datum ? chartValue(datum) : null,
        };
      }),
    [companyIds, companyNames, comparisonMetric, data, latestYear],
  );

  const hasTrend = trendData.some((row) => companyIds.some((id) => typeof row[id] === "number"));
  const comparisonAssessment = comparisons.find(
    (comparison) =>
      comparison.fiscal_year === latestYear && comparison.measure === comparisonMetric,
  );
  const comparisonAllowed =
    companyIds.length < 2 || !comparisonAssessment || comparisonAssessment.status === "available";
  const hasComparison =
    comparisonAllowed && comparisonData.some((row) => typeof row.value === "number");

  return (
    <section className="analysis-chart-grid grid gap-4 xl:grid-cols-2" aria-label="Financial charts">
      <ChartCard
        eyebrow="Time series"
        title="Financial trends"
        subtitle={`${metricLabels[trendMetric]} · ${chartUnit(trendMetric)}`}
        controls={
          <MetricTabs
            value={trendMetric}
            onChange={setTrendMetric}
            measures={measures}
          />
        }
      >
        {hasTrend ? (
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={trendData} margin={{ top: 10, right: 12, left: -8, bottom: 0 }}>
              <CartesianGrid stroke="#e1ecec" strokeDasharray="2 5" vertical={false} />
              <XAxis dataKey="year" stroke="#94a3b8" tickLine={false} axisLine={false} />
              <YAxis stroke="#94a3b8" tickLine={false} axisLine={false} width={58} />
              <Tooltip contentStyle={{ borderRadius: 9, borderColor: "#d7e5e3", boxShadow: "0 12px 28px #102b3a1a" }} />
              <Legend />
              {companyIds.map((companyId, index) => (
                <Line
                  key={companyId}
                  type="monotone"
                  dataKey={companyId}
                  name={companyNames[companyId] ?? companyId}
                  stroke={colors[index % colors.length]}
                  strokeWidth={3}
                  dot={{ r: 4, strokeWidth: 2, fill: "white" }}
                  activeDot={{ r: 6, strokeWidth: 2, fill: "white" }}
                  connectNulls={false}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        ) : (
          <ChartEmpty />
        )}
      </ChartCard>

      <ChartCard
        eyebrow="Peer view"
        title={`FY ${latestYear} comparison`}
        subtitle={`${metricLabels[comparisonMetric]} · ${chartUnit(comparisonMetric)}`}
        controls={
          <MetricTabs
            value={comparisonMetric}
            onChange={setComparisonMetric}
            measures={measures}
          />
        }
      >
        {hasComparison ? (
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={comparisonData} margin={{ top: 12, right: 12, left: -8, bottom: 0 }}>
              <CartesianGrid stroke="#e1ecec" strokeDasharray="2 5" vertical={false} />
              <XAxis dataKey="company" stroke="#94a3b8" tickLine={false} axisLine={false} />
              <YAxis stroke="#94a3b8" tickLine={false} axisLine={false} width={58} />
              <Tooltip contentStyle={{ borderRadius: 9, borderColor: "#d7e5e3", boxShadow: "0 12px 28px #102b3a1a" }} />
              <Bar dataKey="value" name={metricLabels[comparisonMetric]} radius={[5, 5, 0, 0]} maxBarSize={64}>
                {comparisonData.map((entry, index) => <Cell key={entry.company} fill={colors[index % colors.length]} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        ) : (
          <ChartEmpty
            message={
              comparisonAssessment?.status === "not_comparable"
                ? comparisonAssessment.issues[0] ?? "The selected values are not comparable."
                : undefined
            }
          />
        )}
      </ChartCard>
    </section>
  );
}

function ChartCard({
  eyebrow,
  title,
  subtitle,
  controls,
  children,
}: {
  eyebrow: string;
  title: string;
  subtitle: string;
  controls: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <article className="analysis-chart-card min-w-0 rounded-2xl border border-slate-200 bg-white p-5 shadow-[0_8px_32px_rgba(20,35,56,0.045)]">
      <p className="text-[10px] font-semibold uppercase tracking-[0.16em] text-mint-600">{eyebrow}</p>
      <div className="analysis-chart-header mt-1">
        <div>
          <h2 className="text-lg font-semibold text-ink-950">{title}</h2>
          <p className="mt-1 text-xs text-slate-500">{subtitle}</p>
        </div>
      </div>
      <div className="analysis-chart-controls">{controls}</div>
      <div className="analysis-chart-canvas mt-6 min-h-[300px]">{children}</div>
    </article>
  );
}

function ChartEmpty({ message }: { message?: string }) {
  return (
    <div className="grid h-[300px] place-items-center rounded-xl border border-dashed border-slate-200 bg-fog-50 px-6 text-center">
      <div>
        <p className="text-sm font-semibold text-ink-700">No comparable values</p>
        <p className="mt-1 text-xs leading-5 text-slate-500">
          {message ?? "The API did not return an available value for this view. Missing values are not plotted as zero."}
        </p>
      </div>
    </div>
  );
}
