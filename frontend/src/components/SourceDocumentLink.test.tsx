import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { SourceDocumentLink } from "./SourceDocumentLink";

afterEach(cleanup);

const document = {
  document_id: "doc-1", original_filename: "report.pdf", source_filename: "stored.pdf",
  company: "VINCI", reporting_year: 2025, document_type: "FY financial report",
  status: "completed" as const, attempt_count: 1, max_attempts: 3,
  created_at: "2025-01-01", updated_at: "2025-01-01", error_code: null,
  error_message: null, page_count: 5, chunk_count: 10,
  verified_fact_count: 0, review_required_fact_count: 0,
};

describe("SourceDocumentLink", () => {
  it("opens only an exact registered document at the cited page", () => {
    render(<SourceDocumentLink documents={[document]} filename="stored.pdf" pages={[3]} company="VINCI" year={2025} />);
    const link = screen.getByRole("link", { name: "Open original PDF at page 3 ↗" });
    expect(link.getAttribute("href")).toBe("/api/documents/doc-1/file#page=3");
    expect(link.getAttribute("target")).toBe("_blank");
  });

  it("does not guess when matching is ambiguous", () => {
    render(<SourceDocumentLink documents={[document, { ...document, document_id: "doc-2" }]} filename="report.pdf" pages={[1]} />);
    expect(screen.queryByRole("link")).toBeNull();
    expect(screen.getByText(/navigation unavailable/)).toBeTruthy();
  });
});
