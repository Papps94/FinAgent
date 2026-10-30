import { ChevronRight, FileText, Layers3 } from "lucide-react";

import type { AnswerSource } from "../types";

interface SourceCardProps {
  source: AnswerSource;
  anchorId: string;
}

function pageLabel(pages: number[]) {
  if (pages.length === 0) return "Page unavailable";
  if (pages.length === 1) return `Page ${pages[0]}`;
  return `Pages ${pages.join(", ")}`;
}

export function SourceCard({ source, anchorId }: SourceCardProps) {
  return (
    <article
      id={anchorId}
      className="scroll-mt-24 rounded-2xl border border-slate-200 bg-white p-4 shadow-[0_8px_30px_rgba(15,23,42,0.04)] transition hover:border-slate-300"
    >
      <div className="flex items-start justify-between gap-3">
        <div className="flex min-w-0 gap-3">
          <div className="grid size-9 shrink-0 place-items-center rounded-xl bg-emerald-50 text-mint-600">
            <FileText size={17} />
          </div>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <span className="rounded-md bg-ink-950 px-2 py-0.5 text-[10px] font-bold text-white">
                {source.source_id}
              </span>
              <p className="text-sm font-semibold text-ink-900">
                {source.company} · {source.reporting_year}
              </p>
            </div>
            <p className="mt-1 truncate text-xs text-slate-500" title={source.source_filename}>
              {source.source_filename}
            </p>
          </div>
        </div>
        <span className="shrink-0 rounded-full bg-slate-100 px-2.5 py-1 text-[10px] font-semibold text-slate-600">
          {(source.similarity_score * 100).toFixed(0)}% match
        </span>
      </div>

      <div className="mt-4 flex flex-wrap gap-2 text-[11px] font-medium text-slate-600">
        <span className="rounded-lg bg-fog-100 px-2.5 py-1.5">{pageLabel(source.page_numbers)}</span>
        <span className="rounded-lg bg-fog-100 px-2.5 py-1.5 capitalize">
          {source.content_type}
        </span>
        <span className="rounded-lg bg-fog-100 px-2.5 py-1.5">{source.document_type}</span>
      </div>

      {source.section_path.length > 0 && (
        <div className="mt-3 flex items-start gap-2 text-xs leading-5 text-slate-500">
          <Layers3 size={14} className="mt-0.5 shrink-0" />
          <div className="flex flex-wrap items-center gap-1">
            {source.section_path.map((section, index) => (
              <span className="contents" key={`${section}-${index}`}>
                {index > 0 && <ChevronRight size={11} className="text-slate-300" />}
                <span>{section}</span>
              </span>
            ))}
          </div>
        </div>
      )}
    </article>
  );
}
