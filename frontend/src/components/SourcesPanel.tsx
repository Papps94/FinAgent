import { ChevronDown, ChevronRight, FileText, Layers3, SearchCheck } from "lucide-react";
import { useEffect, useState } from "react";

import { getDocuments } from "../api";
import { SourceDocumentLink } from "./SourceDocumentLink";

import type { AnswerSource, DocumentJob } from "../types";

interface SourcesPanelProps {
  sources: AnswerSource[];
  answer: string;
  turnId: string;
  open: boolean;
  highlightedSourceId: string | null;
  onToggle: () => void;
}

function pageLabel(pages: number[]) {
  if (pages.length === 0) return "Page unavailable";
  if (pages.length === 1) return `Page ${pages[0]}`;
  return `Pages ${pages.join(", ")}`;
}

function readableType(value: string) {
  return value.replaceAll("_", " ");
}

function citedSourceIds(answer: string) {
  return new Set(Array.from(answer.matchAll(/\[(S\d+)\]/g), (match) => match[1]));
}

function SourceRow({
  source,
  turnId,
  highlighted,
  documents,
}: {
  source: AnswerSource;
  turnId: string;
  highlighted: boolean;
  documents: DocumentJob[];
}) {
  return (
    <details
      id={`source-${turnId}-${source.source_id}`}
      className={`group scroll-mt-24 rounded-xl border bg-white transition ${
        highlighted ? "border-mint-500 ring-4 ring-emerald-100" : "border-slate-200"
      }`}
    >
      <summary className="flex cursor-pointer list-none items-start gap-3 px-3 py-3 marker:content-none">
        <FileText size={15} className="shrink-0 text-mint-600" />
        <span className="rounded bg-ink-950 px-1.5 py-0.5 text-[10px] font-bold text-white">
          {source.source_id}
        </span>
        <span className="min-w-0 flex-1 text-xs text-ink-900">
          <span className="block font-semibold">{source.company} · {source.reporting_year} · {pageLabel(source.page_numbers)}</span>
          <span className="mt-1 block truncate text-[11px] text-slate-500" title={source.document_title || source.source_filename}>
            {source.document_title || source.source_filename}
          </span>
        </span>
        <ChevronRight size={14} className="shrink-0 text-slate-400 transition group-open:rotate-90" />
      </summary>
      <div className="space-y-1.5 border-t border-slate-100 px-4 py-3 text-xs leading-5 text-slate-500">
        {source.document_title && <p><span className="font-semibold text-slate-700">Title:</span> {source.document_title}</p>}
        <p className="break-all"><span className="font-semibold text-slate-700">File:</span> {source.source_filename}</p>
        <p><span className="font-semibold text-slate-700">Document type:</span> {source.document_type}</p>
        {source.statement_type && <p><span className="font-semibold text-slate-700">Statement:</span> {readableType(source.statement_type)}</p>}
        <p><span className="font-semibold text-slate-700">Evidence type:</span> {readableType(source.content_type)}</p>
        {source.content_type !== "verified_financial_fact" && source.content_type !== "statement_row" && (
          <p><span className="font-semibold text-slate-700">Retrieval score:</span> {(source.similarity_score * 100).toFixed(0)}%</p>
        )}
        <p className="break-all"><span className="font-semibold text-slate-700">Chunk:</span> {source.chunk_id}</p>
        {source.section_path.length > 0 && (
          <div className="mt-2 flex items-start gap-2">
            <Layers3 size={13} className="mt-1 shrink-0" />
            <span><span className="font-semibold text-slate-700">Section:</span> {source.section_path.join(" › ")}</span>
          </div>
        )}
        {source.evidence_text && <div className="rounded-lg border-l-2 border-mint-400 bg-fog-50 p-3"><p className="mb-1 font-semibold text-slate-700">Source passage</p><p className="max-h-64 overflow-auto whitespace-pre-wrap text-slate-600">{source.evidence_text}</p></div>}
        <SourceDocumentLink documents={documents} filename={source.source_filename} pages={source.page_numbers} company={source.company} year={source.reporting_year} />
      </div>
    </details>
  );
}

export function SourcesPanel({
  sources,
  answer,
  turnId,
  open,
  highlightedSourceId,
  onToggle,
}: SourcesPanelProps) {
  const [documents, setDocuments] = useState<DocumentJob[]>([]);
  useEffect(() => {
    if (!open) return;
    let active = true;
    void getDocuments().then((items) => { if (active) setDocuments(items); }).catch(() => undefined);
    return () => { active = false; };
  }, [open]);
  const citedIds = citedSourceIds(answer);
  const cited = sources.filter((source) => citedIds.has(source.source_id));
  const additional = sources.filter((source) => !citedIds.has(source.source_id));

  return (
    <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white/90 shadow-sm">
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={open}
        className="flex w-full items-center gap-2 px-3 py-2.5 text-left text-xs font-semibold text-slate-600 transition hover:bg-slate-100"
      >
        <SearchCheck size={14} className="text-mint-600" />
        <span>Sources</span>
        <span className="rounded-full bg-white px-2 py-0.5 text-[10px] text-slate-500">{sources.length}</span>
        {cited.length > 0 && <span className="text-[10px] font-medium text-slate-400">{cited.length} cited</span>}
        <ChevronDown size={14} className={`ml-auto transition ${open ? "rotate-180" : ""}`} />
      </button>

      {open && (
        <div className="space-y-4 border-t border-slate-200 p-3">
          {cited.length > 0 && (
            <div>
              <p className="mb-2 text-[10px] font-semibold uppercase tracking-[0.12em] text-slate-400">
                Cited in answer
              </p>
              <div className="space-y-2">
                {cited.map((source) => (
                  <SourceRow
                    key={source.source_id}
                    source={source}
                    turnId={turnId}
                    highlighted={highlightedSourceId === source.source_id}
                    documents={documents}
                  />
                ))}
              </div>
            </div>
          )}
          {additional.length > 0 && (
            <div>
              <p className="mb-2 text-[10px] font-semibold uppercase tracking-[0.12em] text-slate-400">
                Additional retrieved sources
              </p>
              <div className="space-y-2">
                {additional.map((source) => (
                  <SourceRow
                    key={source.source_id}
                    source={source}
                    turnId={turnId}
                    highlighted={highlightedSourceId === source.source_id}
                    documents={documents}
                  />
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
