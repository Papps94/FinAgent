import { Activity, ChevronDown, CircleCheck, CircleX, ShieldAlert } from "lucide-react";
import { useState } from "react";

import type { ToolTrace } from "../types";

interface AnalysisStepsProps {
  steps: ToolTrace[];
}

const toolLabels: Record<string, string> = {
  search_reports: "Search reports",
  calculate_roe: "Calculate ROE (supplied inputs)",
  analyze_financials: "Analyze financials",
  get_validated_measures: "Read validated measures",
  explore_financial_statements: "Explore statement",
  calculate_financial_ratio: "Calculate financial ratio",
  compare_financials: "Compare financials",
};

const detailLabels: Record<string, string> = {
  company_filter: "Company filter",
  year_filter: "Year filter",
  top_k: "Top results",
  company_count: "Companies",
  year_count: "Years",
  measure_count: "Measures",
  concept_count: "Concepts",
  input_count: "Inputs",
  statement_type: "Statement",
  metric_name: "Metric",
  source_count: "Sources",
  result_count: "Results",
  available_count: "Available",
  statement_count: "Statements",
  row_count: "Rows",
  fact_count: "Facts",
  comparison_count: "Comparisons",
  unavailable_count: "Unavailable",
  result_status: "Result",
  calculated: "Calculated",
};

const errorLabels: Record<string, string> = {
  repeated_tool_call: "Repeated call stopped",
  use_validated_ratio_tool_for_report_values: "Report values require validated ratio tool",
  tool_output_limit: "Result size limit reached",
  invalid_tool_arguments: "Invalid tool request",
  tool_unavailable: "Tool unavailable",
  equity_must_not_be_zero: "Equity cannot be zero",
  tool_returned_error: "Tool could not produce a result",
};

function safeDetails(details: ToolTrace["argument_summary"]) {
  return Object.entries(details).filter(([key, value]) =>
    key in detailLabels && ["string", "number", "boolean"].includes(typeof value),
  );
}

function displayValue(value: string | number | boolean) {
  if (typeof value === "boolean") return value ? "yes" : "no";
  return String(value).replaceAll("_", " ");
}

export function AnalysisSteps({ steps }: AnalysisStepsProps) {
  const [open, setOpen] = useState(false);

  return (
    <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white/90 shadow-sm">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((current) => !current)}
        className="flex w-full items-center gap-2 px-4 py-3 text-left text-xs font-semibold text-ink-800 transition hover:bg-slate-50"
      >
        <Activity size={15} className="text-mint-600" />
        <span>Analysis steps</span>
        <span className="rounded-full bg-fog-100 px-2 py-0.5 text-[10px] text-slate-500">{steps.length}</span>
        <ChevronDown size={15} className={`ml-auto text-slate-400 transition ${open ? "rotate-180" : ""}`} />
      </button>
      {open && (
        <div className="border-t border-slate-100 px-4 py-3">
          <p className="mb-3 text-[11px] leading-5 text-slate-500">
            Actual tool calls handled by FinAgent. No model reasoning or raw tool data is shown.
          </p>
          {steps.length === 0 ? (
            <p className="text-xs text-slate-500">No tools were executed for this answer.</p>
          ) : (
            <ol className="space-y-3">
              {steps.map((step, index) => {
                const Icon = step.status === "success" ? CircleCheck : step.status === "error" ? CircleX : ShieldAlert;
                const details = [...safeDetails(step.argument_summary), ...safeDetails(step.result_metadata)];
                return (
                  <li key={`${index}-${step.tool_name}`} className="relative border-l-2 border-slate-200 pb-1 pl-4 last:pb-0">
                    <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                      <Icon size={15} className={step.status === "success" ? "text-mint-600" : "text-amber-600"} />
                      <span className="text-xs font-semibold text-ink-900">{toolLabels[step.tool_name] ?? "Tool request"}</span>
                      <span className="rounded-full bg-fog-100 px-2 py-0.5 text-[10px] capitalize text-slate-600">{step.status}</span>
                      <span className="ml-auto text-[10px] tabular-nums text-slate-400">{Math.max(0, Math.round(step.duration_ms))} ms</span>
                    </div>
                    {step.error_code && (
                      <p className="mt-1 text-[11px] text-amber-700">{errorLabels[step.error_code] ?? "Tool request could not complete"}</p>
                    )}
                    {details.length > 0 && (
                      <div className="mt-2 flex flex-wrap gap-1.5">
                        {details.map(([key, value]) => (
                          <span key={key} className="rounded-md bg-fog-50 px-2 py-1 text-[10px] text-slate-500">
                            {detailLabels[key]}: <span className="font-semibold text-slate-700">{displayValue(value)}</span>
                          </span>
                        ))}
                      </div>
                    )}
                  </li>
                );
              })}
            </ol>
          )}
        </div>
      )}
    </section>
  );
}
