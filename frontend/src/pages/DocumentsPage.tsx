import {
  AlertCircle,
  CheckCircle2,
  Clock3,
  FileSearch,
  FileText,
  Info,
  Layers3,
  LoaderCircle,
  RefreshCw,
  RotateCcw,
  Upload,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useState, type FormEvent } from "react";
import { Link, useSearchParams } from "react-router-dom";

import {
  getDocuments,
  getDocumentStatus,
  documentPdfUrl,
  retryDocument,
  uploadDocument,
} from "../api";
import { PageHeader } from "../components/PageHeader";
import "./remaining-pages-craft.css";
import type {
  CompanyCatalogEntry,
  DiscoveredDocument,
  DocumentJob,
  DocumentStatus,
} from "../types";

const activeStatuses = new Set<DocumentStatus>([
  "queued",
  "ingesting",
  "chunking",
  "indexing",
  "extracting",
]);

const statusLabels: Record<DocumentStatus, string> = {
  queued: "Queued",
  ingesting: "Extracting pages",
  chunking: "Creating chunks",
  indexing: "Indexing vectors",
  extracting: "Extracting facts",
  completed: "Indexed",
  failed: "Failed",
};

interface DocumentsPageProps {
  documents: DiscoveredDocument[];
  companies: CompanyCatalogEntry[];
}

export function DocumentsPage({ documents, companies }: DocumentsPageProps) {
  const [searchParams] = useSearchParams();
  const companyFilter = searchParams.get("company");
  const yearFilter = Number(searchParams.get("year"));
  const [jobs, setJobs] = useState<DocumentJob[]>([]);
  const [loading, setLoading] = useState(true);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [company, setCompany] = useState("");
  const [reportingYear, setReportingYear] = useState(String(new Date().getFullYear()));
  const [documentType, setDocumentType] = useState("FY financial report");
  const [uploading, setUploading] = useState(false);
  const [uploadMessage, setUploadMessage] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [retryingId, setRetryingId] = useState<string | null>(null);

  useEffect(() => {
    const matched = companies.find((item) => item.company_id === companyFilter);
    if (matched) setCompany(matched.name);
    else if (!company && companies[0]) setCompany(companies[0].name);
    if (Number.isInteger(yearFilter) && yearFilter >= 1900 && yearFilter <= 2200) {
      setReportingYear(String(yearFilter));
    }
  }, [companies, companyFilter, yearFilter]);

  const loadCatalog = useCallback(async () => {
    setCatalogError(null);
    try {
      setJobs(await getDocuments());
    } catch (error) {
      setCatalogError(error instanceof Error ? error.message : "Could not load documents.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadCatalog();
  }, [loadCatalog]);

  const activeIds = useMemo(
    () => jobs.filter((job) => activeStatuses.has(job.status)).map((job) => job.document_id),
    [jobs],
  );
  const visibleJobs = jobs.filter((item) =>
    (!companyFilter || item.company.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") === companyFilter) &&
    (!yearFilter || item.reporting_year === yearFilter));

  useEffect(() => {
    if (activeIds.length === 0) return;
    const interval = window.setInterval(() => {
      void Promise.all(activeIds.map((id) => getDocumentStatus(id)))
        .then((updates) => {
          const byId = new Map(updates.map((job) => [job.document_id, job]));
          setJobs((current) => current.map((job) => byId.get(job.document_id) ?? job));
        })
        .catch(() => {
          // Keep the last durable state. Manual refresh remains available.
        });
    }, 2000);
    return () => window.clearInterval(interval);
  }, [activeIds.join("|")]);

  const handleUpload = async (event: FormEvent) => {
    event.preventDefault();
    if (!file) {
      setUploadError("Choose a PDF before starting the upload.");
      return;
    }
    setUploading(true);
    setUploadError(null);
    setUploadMessage(null);
    const body = new FormData();
    body.append("file", file);
    body.append("company", company);
    body.append("reporting_year", reportingYear);
    body.append("document_type", documentType);
    try {
      const result = await uploadDocument(body);
      setJobs((current) => [
        result.document,
        ...current.filter((job) => job.document_id !== result.document.document_id),
      ]);
      setUploadMessage(
        result.duplicate
          ? "This PDF is already registered. Its existing processing record is shown below."
          : "Upload accepted. PDF indexing will continue in the background; financial validation starts when you run Analysis.",
      );
      setFile(null);
      const input = document.getElementById("document-file") as HTMLInputElement | null;
      if (input) input.value = "";
    } catch (error) {
      setUploadError(error instanceof Error ? error.message : "The PDF could not be uploaded.");
    } finally {
      setUploading(false);
    }
  };

  const handleRetry = async (documentId: string) => {
    setRetryingId(documentId);
    setCatalogError(null);
    try {
      const updated = await retryDocument(documentId);
      setJobs((current) => current.map((job) => (job.document_id === documentId ? updated : job)));
    } catch (error) {
      setCatalogError(error instanceof Error ? error.message : "The document could not be retried.");
    } finally {
      setRetryingId(null);
    }
  };

  return (
    <div className="documents-workspace min-h-screen px-4 py-8 sm:px-7 lg:px-10 lg:py-10 xl:px-12">
      <div className="mx-auto max-w-[1440px]">
        <PageHeader
          eyebrow="Evidence library"
          title="Documents"
          description="Upload public financial reports, track page extraction and indexing, then run Financial Analysis to validate reported measures."
          action={
            <span className="inline-flex items-center gap-2 rounded-full border border-mint-400/30 bg-mint-400/10 px-3 py-1.5 text-xs font-semibold text-mint-600">
              <Layers3 size={14} />
              Persistent processing queue
            </span>
          }
        />

        <section className="mt-8 grid gap-6 rounded-3xl border border-slate-200 bg-white p-5 shadow-[0_12px_40px_rgba(15,23,42,0.05)] lg:grid-cols-[0.8fr_1.2fr] lg:p-7">
          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.16em] text-mint-600">Add a source</p>
            <h2 className="mt-2 text-xl font-semibold text-ink-950">Upload a financial report</h2>
            <p className="mt-2 max-w-md text-sm leading-6 text-slate-500">
              PDF indexing runs in the background and may use OpenAI embeddings. Financial statement validation runs separately when you choose Run Analysis.
            </p>
          </div>
          <form onSubmit={handleUpload} className="grid gap-4 sm:grid-cols-2">
            <label className="sm:col-span-2">
              <span className="mb-1.5 block text-xs font-semibold text-slate-600">PDF report</span>
              <span className="flex min-h-12 items-center gap-3 rounded-xl border border-dashed border-slate-300 bg-fog-50 px-4 text-sm text-slate-500 transition hover:border-mint-500">
                <Upload size={17} className="text-mint-600" />
                <span className="min-w-0 flex-1 truncate">{file?.name ?? "Choose a PDF file"}</span>
                <input
                  id="document-file"
                  aria-label="PDF report"
                  type="file"
                  accept="application/pdf,.pdf"
                  onChange={(event) => setFile(event.target.files?.[0] ?? null)}
                  className="sr-only"
                />
              </span>
            </label>
            <label>
              <span className="mb-1.5 block text-xs font-semibold text-slate-600">Company</span>
              <input
                list="company-options"
                value={company}
                required
                maxLength={100}
                onChange={(event) => setCompany(event.target.value)}
                className="w-full rounded-xl border border-slate-200 px-3.5 py-2.5 text-sm outline-none transition focus:border-mint-500 focus:ring-2 focus:ring-mint-400/20"
              />
              <datalist id="company-options">
                {companies.map((item) => <option key={item.company_id} value={item.name} />)}
              </datalist>
            </label>
            <label>
              <span className="mb-1.5 block text-xs font-semibold text-slate-600">Reporting year</span>
              <input
                type="number"
                min="1900"
                max="2200"
                required
                value={reportingYear}
                onChange={(event) => setReportingYear(event.target.value)}
                className="w-full rounded-xl border border-slate-200 px-3.5 py-2.5 text-sm outline-none transition focus:border-mint-500 focus:ring-2 focus:ring-mint-400/20"
              />
            </label>
            <label className="sm:col-span-2">
              <span className="mb-1.5 block text-xs font-semibold text-slate-600">Document type</span>
              <input
                value={documentType}
                required
                maxLength={100}
                onChange={(event) => setDocumentType(event.target.value)}
                className="w-full rounded-xl border border-slate-200 px-3.5 py-2.5 text-sm outline-none transition focus:border-mint-500 focus:ring-2 focus:ring-mint-400/20"
              />
            </label>
            <div className="flex flex-col gap-3 sm:col-span-2 sm:flex-row sm:items-center">
              <button
                type="submit"
                disabled={uploading}
                className="inline-flex items-center justify-center gap-2 rounded-xl bg-ink-950 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-ink-800 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {uploading ? <LoaderCircle size={17} className="animate-spin" /> : <Upload size={17} />}
                {uploading ? "Uploading" : "Upload and process"}
              </button>
              {uploadMessage && <p role="status" className="text-xs leading-5 text-mint-600">{uploadMessage}</p>}
              {uploadError && <p role="alert" className="text-xs leading-5 text-rose-600">{uploadError}</p>}
            </div>
          </form>
        </section>

        <section className="mt-8">
          <div className="mb-4 flex items-center justify-between gap-3">
            <div>
              <h2 className="text-xl font-semibold text-ink-950">Processing catalog</h2>
              <p className="mt-1 text-sm text-slate-500">Indexing status is separate from metric-level financial validation.</p>
            </div>
            <button
              type="button"
              onClick={() => void loadCatalog()}
              className="inline-flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-600 hover:bg-fog-50"
            >
              <RefreshCw size={14} /> Refresh
            </button>
          </div>
          {catalogError && (
            <div role="alert" className="mb-4 flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700">
              <AlertCircle size={17} /> {catalogError}
            </div>
          )}
          {loading ? (
            <div className="grid min-h-40 place-items-center rounded-2xl border border-slate-200 bg-white">
              <LoaderCircle className="animate-spin text-mint-500" />
            </div>
          ) : visibleJobs.length > 0 ? (
            <div className="grid gap-4 lg:grid-cols-2">
              {visibleJobs.map((job) => (
                <JobCard
                  key={job.document_id}
                  job={job}
                  retrying={retryingId === job.document_id}
                  onRetry={() => void handleRetry(job.document_id)}
                />
              ))}
            </div>
          ) : (
            <div className="rounded-2xl border border-dashed border-slate-300 bg-white px-6 py-12 text-center">
              <FileSearch size={24} className="mx-auto text-slate-300" />
              <p className="mt-3 text-sm font-semibold text-ink-700">{jobs.length ? "No report matches this filter" : "No registered reports"}</p>
              <p className="mt-1 text-xs text-slate-500">{jobs.length ? "Comparative financial values may come from a later indexed report." : "Upload the first report to start the processing queue."}</p>
              {jobs.length > 0 && <Link to="/documents" className="mt-3 inline-block text-xs font-semibold text-mint-700">Show all documents →</Link>}
            </div>
          )}
        </section>

        <CitationDocuments documents={documents} />
      </div>
    </div>
  );
}

function JobCard({ job, retrying, onRetry }: { job: DocumentJob; retrying: boolean; onRetry: () => void }) {
  const active = activeStatuses.has(job.status);
  const completed = job.status === "completed";
  return (
    <article className="rounded-2xl border border-slate-200 bg-white p-5 shadow-[0_8px_30px_rgba(15,23,42,0.04)]">
      <div className="flex items-start gap-3">
        <div className={`grid size-10 shrink-0 place-items-center rounded-xl ${completed ? "bg-emerald-50 text-mint-600" : job.status === "failed" ? "bg-rose-50 text-rose-600" : "bg-sky-50 text-sky-600"}`}>
          {completed ? <CheckCircle2 size={19} /> : job.status === "failed" ? <AlertCircle size={19} /> : <LoaderCircle size={19} className={active ? "animate-spin" : ""} />}
        </div>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="truncate text-sm font-semibold text-ink-950" title={job.original_filename}>{job.original_filename}</h3>
            <span className={`rounded-full px-2.5 py-1 text-[10px] font-bold ${completed ? "bg-emerald-50 text-emerald-700" : job.status === "failed" ? "bg-rose-50 text-rose-700" : "bg-sky-50 text-sky-700"}`}>
              {statusLabels[job.status]}
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-500">{job.company} · FY {job.reporting_year} · {job.document_type}</p>
        </div>
      </div>
      <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-4">
        <JobStat label="Pages" value={job.page_count} />
        <JobStat label="Chunks" value={job.chunk_count} />
        <JobStat label="Legacy verified" value={job.verified_fact_count} />
        <JobStat label="Legacy review" value={job.review_required_fact_count} />
      </div>
      {completed && (
        <div className="mt-4 rounded-xl border border-emerald-200 bg-emerald-50 p-3 text-xs leading-5 text-emerald-900">
          <p><strong>Indexed for search.</strong> This status does not certify financial statement values or ratios.</p>
          <p className="mt-1">Run Analysis to extract or reuse validated knowledge and see which measures are calculation-ready.
            {job.verified_fact_count !== null && " The legacy fact counts above are registration snapshots, not full statement coverage."}
          </p>
          <Link to={`/analysis?company=${encodeURIComponent(job.company.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, ""))}&year=${job.reporting_year}`} className="mt-2 inline-flex font-semibold underline underline-offset-2">Open Financial Analysis</Link>
        </div>
      )}
      <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-3">
        <p className="flex items-center gap-1.5 text-[11px] text-slate-400">
          <Clock3 size={12} /> Attempt {job.attempt_count} of {job.max_attempts}
        </p>
        <a href={documentPdfUrl(job.document_id)} target="_blank" rel="noopener noreferrer" className="text-xs font-semibold text-mint-700">View original PDF ↗</a>
        {job.status === "failed" && (
          <button
            type="button"
            onClick={onRetry}
            disabled={retrying || job.attempt_count >= job.max_attempts}
            className="inline-flex items-center gap-1.5 rounded-lg bg-rose-50 px-3 py-1.5 text-xs font-semibold text-rose-700 disabled:opacity-45"
          >
            <RotateCcw size={13} className={retrying ? "animate-spin" : ""} /> Retry
          </button>
        )}
      </div>
      {job.error_code === "no_extractable_text" ? (
        <div className="mt-3 rounded-lg border border-rose-200 bg-rose-50 px-3 py-3 text-xs leading-5 text-rose-800" role="alert">
          <p className="font-semibold">No searchable text in this PDF</p>
          <p className="mt-1">The original PDF is preserved, but it was not indexed or made searchable. Upload a text-searchable version of the report. Image-only scans need OCR, which FinAgent does not support yet.</p>
          <p className="mt-1">Retry processes the same original file and will not help unless the extraction capability changes.</p>
        </div>
      ) : job.error_message && <p className="mt-3 rounded-lg bg-rose-50 px-3 py-2 text-xs text-rose-700">{job.error_message}</p>}
    </article>
  );
}

function JobStat({ label, value }: { label: string; value: number | null }) {
  return (
    <div className="rounded-lg bg-fog-50 px-3 py-2">
      <p className="text-[9px] font-semibold uppercase tracking-wider text-slate-400">{label}</p>
      <p className="mt-0.5 text-sm font-semibold tabular-nums text-ink-800">{value ?? "—"}</p>
    </div>
  );
}

function CitationDocuments({ documents }: { documents: DiscoveredDocument[] }) {
  return (
    <section className="mt-10 border-t border-slate-200 pt-8">
      <div className="flex items-center gap-2">
        <h2 className="text-xl font-semibold text-ink-950">Sources cited this session</h2>
        <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2 py-1 text-[10px] font-semibold text-amber-700"><Info size={11} /> Session-derived</span>
      </div>
      {documents.length > 0 ? (
        <div className="mt-4 grid gap-4 lg:grid-cols-2">
          {documents.map((document) => (
            <article key={document.key} className="rounded-2xl border border-slate-200 bg-white p-5">
              <div className="flex items-start gap-3">
                <div className="grid size-10 place-items-center rounded-xl bg-fog-100 text-slate-500"><FileText size={18} /></div>
                <div className="min-w-0">
                  <p className="font-semibold text-ink-900">{document.company} · FY {document.reportingYear}</p>
                  <p className="mt-1 truncate text-xs text-slate-500" title={document.sourceFilename}>{document.sourceFilename}</p>
                  <p className="mt-2 text-xs text-slate-400">Pages {document.pageNumbers.join(", ")} · {document.sourceCount} source hits</p>
                </div>
              </div>
            </article>
          ))}
        </div>
      ) : (
        <div className="mt-4 rounded-2xl border border-dashed border-slate-300 bg-white px-6 py-10 text-center">
          <FileSearch size={22} className="mx-auto text-slate-300" />
          <p className="mt-3 text-sm font-semibold text-ink-700">No cited documents yet</p>
          <p className="mx-auto mt-1 max-w-lg text-xs leading-5 text-slate-500">Ask a report-specific question. Sources returned by the real `/ask` response will appear here.</p>
          <Link to="/assistant" className="mt-4 inline-flex rounded-xl bg-ink-950 px-4 py-2 text-xs font-semibold text-white">Ask the reports</Link>
        </div>
      )}
    </section>
  );
}
