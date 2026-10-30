import { documentPdfUrl } from "../api";
import type { DocumentJob } from "../types";

interface SourceDocumentLinkProps {
  documents: DocumentJob[];
  filename: string;
  pages: number[];
  company?: string;
  year?: number;
}

export function SourceDocumentLink({ documents, filename, pages, company, year }: SourceDocumentLinkProps) {
  const matched = documents.filter((job) =>
    (job.source_filename === filename || job.original_filename === filename) &&
    (!company || job.company.toLowerCase() === company.toLowerCase()) &&
    (!year || job.reporting_year === year));
  if (matched.length !== 1) return <p className="text-xs text-slate-500">Original PDF navigation unavailable for this source.</p>;
  return <a href={documentPdfUrl(matched[0].document_id, pages[0])} target="_blank" rel="noopener noreferrer"
    className="inline-flex text-xs font-semibold text-mint-700 hover:underline">Open original PDF{pages[0] ? ` at page ${pages[0]}` : ""} ↗</a>;
}
