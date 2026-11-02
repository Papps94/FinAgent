import { useEffect, useState } from "react";
import { getAnalysisStatements } from "../../api";
import type { StatementView } from "../../types";

const statementTypes = [
  ["consolidated_income_statement", "Income statement"],
  ["consolidated_balance_sheet", "Balance sheet"],
  ["consolidated_cash_flow_statement", "Cash flow"],
];

export function StatementExplorer({ companies, years }: { companies: { id: string; name: string }[]; years: number[] }) {
  const [company, setCompany] = useState(companies[0]?.id ?? "");
  const [year, setYear] = useState(Math.max(...years));
  const [type, setType] = useState(statementTypes[0][0]);
  const [statements, setStatements] = useState<StatementView[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    let active = true;
    setLoading(true); setError(""); setStatements([]);
    getAnalysisStatements(company, year).then(result => {
      if (active) setStatements(result.statements);
    }).catch(() => { if (active) setError("Could not load stored statements. Your analysis results are unchanged."); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [company, year, retry]);
  const visible = statements.filter(statement => statement.statement_type === type);
  return <section className="analysis-statements overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
    <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 p-5">
      <div><p className="text-xs font-semibold uppercase tracking-widest text-mint-600">Reported financials</p>
        <h2 className="mt-1 text-xl font-semibold text-ink-950">Financial statements</h2></div>
      <div className="analysis-statement-filters flex gap-2">
        <select aria-label="Statement company" value={company} onChange={e => setCompany(e.target.value)} className="max-w-40 rounded-lg border border-slate-200 p-2 text-sm">
          {companies.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
        </select>
        <select aria-label="Statement report year" value={year} onChange={e => setYear(Number(e.target.value))} className="rounded-lg border border-slate-200 p-2 text-sm">
          {years.map(item => <option key={item} value={item}>FY {item}</option>)}
        </select>
      </div>
    </div>
    <div className="analysis-statement-tabs flex gap-2 overflow-x-auto bg-fog-50 p-3" aria-label="Statement categories">
      {statementTypes.map(([key, label]) => <button key={key} aria-pressed={type === key} onClick={() => setType(key)} className={`whitespace-nowrap rounded-lg px-4 py-2 text-sm font-semibold ${type === key ? "bg-ink-950 text-white" : "text-slate-600 hover:bg-slate-100"}`}>{label}</button>)}
    </div>
    <details className="analysis-statement-methodology"><summary>How to read these statements</summary><p>Latest stored report snapshots, not standardized KPIs or a frozen analysis-run snapshot. Source validation does not establish accounting comparability or calculation eligibility. The original accounting basis is shown; subsequent qualifications may apply to calculations. Units are shown per value; review-required values are withheld.</p></details>
    {loading && <p role="status" className="p-8 text-sm text-slate-500">Loading stored statements…</p>}
    {error && <div role="alert" className="p-5 text-sm text-rose-700">{error} <button onClick={() => setRetry(n => n + 1)} className="underline">Retry statements</button></div>}
    {!loading && !error && visible.length === 0 && <p className="p-8 text-sm text-slate-500">No stored statement for this selection. Run Analysis processes available registered reports; unavailable evidence is never replaced with zero.</p>}
    {visible.map(statement => <StatementTable key={statement.statement_id} statement={statement} />)}
  </section>;
}

function StatementTable({ statement }: { statement: StatementView }) {
  const years = [...new Map(statement.measures.flatMap(row => row.values).sort((a, b) => a.column_index - b.column_index).map(value => [value.fiscal_year, value.fiscal_year])).values()];
  return <article className="analysis-statement-article border-t border-slate-200">
    <div className="space-y-2 p-5">
      <h3 className="font-semibold text-ink-900">{statement.statement_title}</h3>
      <p className="text-xs text-slate-500">{statement.source_filename} · {statement.accounting_basis.toUpperCase()} · {statement.consolidation_scope.replaceAll("_", " ")} · {statement.validation_status.replaceAll("_", " ")}</p>
      <p className="text-xs text-slate-500">Numeric-row coverage: {statement.coverage.extracted_numeric_rows}/{statement.coverage.candidate_numeric_rows}. Coverage is not a guarantee of accounting correctness.</p>
      {(statement.validation_issues.length > 0 || statement.coverage.omitted_rows.length > 0) && <details className="rounded-lg bg-amber-50 p-3 text-xs text-amber-900"><summary className="cursor-pointer font-semibold">Statement validation notes</summary><ul className="mt-2 space-y-1">{[...statement.validation_issues, ...statement.coverage.omitted_rows].map((issue, index) => <li key={index}>{issue}</li>)}</ul></details>}
    </div>
    <p className="analysis-table-hint">Scroll sideways to inspect comparative years and evidence.</p>
    <div className="analysis-statement-scroll overflow-x-auto" role="region" aria-label={`${statement.statement_title} table`} tabIndex={0}><table className="analysis-statement-table w-full min-w-[640px] text-sm">
      <thead className="bg-ink-950 text-white"><tr><th scope="col" className="px-5 py-3 text-left font-medium">Reported measure</th>{years.map(year => <th scope="col" key={year} className="px-5 py-3 text-right font-medium">{year}</th>)}<th scope="col" className="px-5 py-3 text-left font-medium">Evidence</th></tr></thead>
      <tbody>{[...statement.measures].sort((a, b) => a.row_order - b.row_order).map(row => <tr key={row.reported_measure_id} className="border-b border-slate-100 even:bg-fog-50 hover:bg-mint-400/5">
        <th scope="row" className="max-w-80 px-5 py-3 text-left font-medium text-ink-900">{row.original_label}<span className="mt-1 block text-[10px] font-normal text-slate-500">{row.presentation.replaceAll("_", " ")} · {row.attribution.replaceAll("_", " ")}</span></th>
        {years.map(year => { const value = row.values.find(item => item.fiscal_year === year); const valid = row.validation_status === "validated" && value?.validation_status === "validated" && value.parsed_decimal !== null;
          return <td key={year} className="whitespace-nowrap px-5 py-3 text-right tabular-nums"><span className={valid ? "font-semibold text-ink-950" : "text-amber-700"}>{valid ? formatReportedDecimal(value.parsed_decimal!) : value ? "Needs review" : "Unavailable"}</span><span className="mt-1 block text-[10px] text-slate-500">{row.unit_label ?? value?.currency ?? "Unit unspecified"} {value?.scale ?? ""}</span></td>;
        })}
        <td className="max-w-72 px-5 py-3"><details className="text-xs"><summary className="cursor-pointer font-semibold text-mint-600">Source & validation</summary>
          <p className="my-2 text-amber-800">{row.validation_issues.join(" · ")}</p>
          {[...new Set(row.values.map(value => value.evidence_span_id))].map(id => { const evidence = statement.evidence_spans.find(span => span.evidence_span_id === id); return evidence ? <blockquote key={id} className="my-2 border-l-2 border-mint-400 pl-2 text-slate-600"><p className="font-semibold">Pages {evidence.page_start}–{evidence.page_end}</p><p className="whitespace-pre-wrap">{evidence.exact_text}</p><p className="mt-1 break-all text-[10px]">{evidence.chunk_id}</p></blockquote> : <p key={id}>Source unavailable</p>; })}
          {row.values.map(value => <p key={value.fiscal_year}>{value.fiscal_year}: {value.validation_status.replaceAll("_", " ")} {value.validation_issues.join(" · ")}</p>)}
        </details></td>
      </tr>)}</tbody>
    </table></div>
  </article>;
}

// Preserve decimal precision; grouping applies only to the integer portion.
export function formatReportedDecimal(value: string): string {
  const [integer, fraction] = value.split(".");
  return integer.replace(/\B(?=(\d{3})+(?!\d))/g, ",") + (fraction === undefined ? "" : `.${fraction}`);
}
