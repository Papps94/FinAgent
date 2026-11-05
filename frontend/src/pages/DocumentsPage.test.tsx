import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  getDocuments,
  getDocumentStatus,
  retryDocument,
  uploadDocument,
} from "../api";
import type { CompanyCatalogEntry, DocumentJob } from "../types";
import { DocumentsPage } from "./DocumentsPage";

vi.mock("../api", () => ({
  getDocuments: vi.fn(),
  getDocumentStatus: vi.fn(),
  retryDocument: vi.fn(),
  uploadDocument: vi.fn(),
  documentPdfUrl: (id: string) => `/api/documents/${id}/file`,
}));

const companies: CompanyCatalogEntry[] = [{
  company_id: "airbus",
  name: "Airbus",
  industry: "Aerospace and defense",
  headquarters: "Leiden, Netherlands",
  description: "Aircraft manufacturer",
  has_profile: true,
  years: [],
}];

function job(status: DocumentJob["status"] = "completed"): DocumentJob {
  return {
    document_id: "doc-1",
    original_filename: "airbus-report.pdf",
    company: "Airbus",
    reporting_year: 2025,
    document_type: "FY financial report",
    status,
    attempt_count: status === "completed" ? 1 : 2,
    max_attempts: 3,
    created_at: "2026-10-13T10:00:00Z",
    updated_at: "2026-10-13T10:01:00Z",
    error_code: status === "failed" ? "indexing_failed" : null,
    error_message: status === "failed" ? "Document processing failed during indexing." : null,
    page_count: status === "completed" ? 121 : null,
    chunk_count: status === "completed" ? 179 : null,
    verified_fact_count: status === "completed" ? 4 : null,
    review_required_fact_count: status === "completed" ? 0 : null,
  };
}

function renderPage() {
  return render(
    <MemoryRouter>
      <DocumentsPage documents={[]} companies={companies} />
    </MemoryRouter>,
  );
}

describe("DocumentsPage", () => {
  afterEach(cleanup);

  beforeEach(() => {
    vi.mocked(getDocuments).mockResolvedValue([job()]);
    vi.mocked(getDocumentStatus).mockResolvedValue(job());
    vi.mocked(uploadDocument).mockResolvedValue({ document: job("queued"), duplicate: false });
    vi.mocked(retryDocument).mockResolvedValue(job("queued"));
  });

  it("renders the persistent catalog with real processing counts", async () => {
    renderPage();

    expect(await screen.findByText("airbus-report.pdf")).toBeTruthy();
    expect(screen.getByText("Indexed")).toBeTruthy();
    expect(screen.getByText("121")).toBeTruthy();
    expect(screen.getByText("179")).toBeTruthy();
    expect(screen.getByText(/does not certify financial statement values/)).toBeTruthy();
    expect(screen.getByRole("link", { name: "Open Financial Analysis" }).getAttribute("href")).toBe("/analysis?company=airbus&year=2025");
    expect(screen.getByText("Sources cited this session")).toBeTruthy();
  });

  it("does not claim that a newly indexed PDF has verified financial facts", async () => {
    vi.mocked(getDocuments).mockResolvedValue([{
      ...job(), verified_fact_count: null, review_required_fact_count: null,
    }]);
    renderPage();
    expect(await screen.findByText("Indexed")).toBeTruthy();
    expect(screen.getAllByText("—").length).toBe(2);
    expect(screen.queryByText(/registration snapshots/)).toBeNull();
    expect(screen.getByText(/Run Analysis to extract or reuse validated knowledge/)).toBeTruthy();
  });

  it("submits a real multipart payload and reports duplicate uploads", async () => {
    vi.mocked(uploadDocument).mockResolvedValue({ document: job(), duplicate: true });
    renderPage();
    await screen.findByText("airbus-report.pdf");

    const pdf = new File(["%PDF-test"], "airbus.pdf", { type: "application/pdf" });
    fireEvent.change(screen.getByLabelText("PDF report"), { target: { files: [pdf] } });
    fireEvent.click(screen.getByRole("button", { name: "Upload and process" }));

    await waitFor(() => expect(uploadDocument).toHaveBeenCalledTimes(1));
    const form = vi.mocked(uploadDocument).mock.calls[0][0];
    expect((form.get("file") as File).name).toBe("airbus.pdf");
    expect(form.get("company")).toBe("Airbus");
    expect(await screen.findByText(/already registered/)).toBeTruthy();
  });

  it("exposes safe failures and queues an explicit retry", async () => {
    vi.mocked(getDocuments).mockResolvedValue([job("failed")]);
    renderPage();

    expect(await screen.findByText("Document processing failed during indexing.")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));

    await waitFor(() => expect(retryDocument).toHaveBeenCalledWith("doc-1"));
    expect(screen.getByText("Queued")).toBeTruthy();
  });

  it("explains an image-only PDF failure without claiming it is indexed", async () => {
    vi.mocked(getDocuments).mockResolvedValue([{
      ...job("failed"), error_code: "no_extractable_text",
      error_message: "No extractable text was found in this PDF.", page_count: 2,
    }]);
    renderPage();

    expect(await screen.findByRole("alert")).toBeTruthy();
    expect(screen.getByText("No searchable text in this PDF")).toBeTruthy();
    expect(screen.getByText(/Upload a text-searchable version/)).toBeTruthy();
    expect(screen.getByText(/Retry processes the same original file/)).toBeTruthy();
    expect(screen.getByRole("link", { name: "View original PDF ↗" })).toBeTruthy();
    expect(screen.queryByText("Indexed")).toBeNull();
  });
});
