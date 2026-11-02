import { ChevronDown, FileText, Quote } from "lucide-react";
import { useEffect, useRef } from "react";
import { useState } from "react";
import { getDocuments } from "../../api";
import { SourceDocumentLink } from "../SourceDocumentLink";

import type { AnalysisSource, DocumentJob } from "../../types";

interface ProvenancePanelProps {
  sources: AnalysisSource[];
  open: boolean;
  highlightedSourceId: string | null;
  onToggle: () => void;
}

export function ProvenancePanel({
  sources,
  open,
  highlightedSourceId,
  onToggle,
}: ProvenancePanelProps) {
  const highlightedRef = useRef<HTMLElement | null>(null);
  const [documents, setDocuments] = useState<DocumentJob[]>([]);

  useEffect(() => {
    if (!open) return;
    let active = true;
    void getDocuments().then((items) => { if (active) setDocuments(items); }).catch(() => undefined);
    return () => { active = false; };
  }, [open]);

  useEffect(() => {
    if (open && highlightedSourceId) {
      highlightedRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [highlightedSourceId, open]);

  return (
    <section className="analysis-provenance overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-[0_8px_32px_rgba(20,35,56,0.045)]">
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={open}
        className="analysis-provenance-toggle flex w-full items-center justify-between gap-4 px-5 py-4 text-left hover:bg-fog-50"
      >
        <span className="flex items-center gap-3">
          <span className="grid size-9 place-items-center rounded-xl bg-mint-400/12 text-mint-600">
            <FileText size={17} />
          </span>
          <span>
            <span className="block text-sm font-semibold text-ink-900">Sources & provenance</span>
            <span className="mt-0.5 block text-xs text-slate-500">
              {sources.length} report {sources.length === 1 ? "reference" : "references"}
            </span>
          </span>
        </span>
        <ChevronDown size={18} className={`text-slate-400 transition ${open ? "rotate-180" : ""}`} />
      </button>

      {open && (
        <div className="border-t border-slate-200 p-3 sm:p-5">
          {sources.length === 0 ? (
            <p className="rounded-xl bg-fog-50 px-4 py-5 text-sm text-slate-500">
              No source evidence was returned for this selection.
            </p>
          ) : (
            <div className="analysis-source-grid grid gap-3 lg:grid-cols-2">
              {sources.map((source) => {
                const highlighted = highlightedSourceId === source.source_id;
                return (
                  <article
                    key={source.source_id}
                    ref={highlighted ? highlightedRef : undefined}
                    id={`analysis-source-${source.source_id}`}
                    className={`analysis-source-card rounded-xl border p-4 transition ${
                      highlighted
                        ? "border-mint-500 bg-mint-400/[0.06] ring-2 ring-mint-400/20"
                        : "border-slate-200 bg-fog-50/60"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div className="min-w-0">
                        <p className="truncate text-sm font-semibold text-ink-900">{source.source_filename}</p>
                        <p className="mt-1 text-xs text-slate-500">
                          Page{source.page_numbers.length === 1 ? "" : "s"} {source.page_numbers.join(", ")}
                        </p>
                      </div>
                      <span className="analysis-source-id shrink-0 rounded-md bg-ink-950 px-2 py-1 text-[10px] font-bold text-white">
                        {source.source_id}
                      </span>
                    </div>
                    {source.section_path.length > 0 && (
                      <p className="mt-3 text-xs font-medium text-mint-600">
                        {source.section_path.join(" / ")}
                      </p>
                    )}
                    {source.evidence_text && (
                      <div className="analysis-source-quote mt-3 flex gap-2 border-l-2 border-slate-200 pl-3">
                        <Quote size={13} className="mt-0.5 shrink-0 text-slate-400" />
                        <p className="whitespace-pre-wrap text-xs leading-5 text-slate-600">{source.evidence_text}</p>
                      </div>
                    )}
                    <p className="mt-3 font-mono text-[10px] text-slate-400">{source.chunk_id}</p>
                    <div className="mt-3"><SourceDocumentLink documents={documents} filename={source.source_filename} pages={source.page_numbers} /></div>
                  </article>
                );
              })}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
