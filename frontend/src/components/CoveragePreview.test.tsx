import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { CoveragePreview } from "./CoveragePreview";
import type { CompanyCatalogEntry } from "../types";

afterEach(cleanup);

const catalog: CompanyCatalogEntry[] = [{
  company_id: "vinci", name: "VINCI", industry: null, headquarters: null,
  description: null, has_profile: false,
  years: [{ fiscal_year: 2025, document_ids: ["doc-1"], indexed_document_count: 1,
    verified_fact_count: 0, validated_knowledge_fact_count: 0, cached_statement_types: [], readiness: "indexed_only" }],
}];

describe("CoveragePreview", () => {
  it("distinguishes indexed-only from verified financial data before a report", () => {
    render(<CoveragePreview catalog={catalog} companyIds={["vinci"]} years={[2025]} mode="report" />);
    expect(screen.getByText("PDF indexed; analysis needed")).toBeTruthy();
    expect(screen.getByRole("link", { name: "Run Analysis →" }).getAttribute("href")).toBe("/analysis?company=vinci&year=2025");
  });

  it("shows genuinely missing coverage instead of zero", () => {
    render(<CoveragePreview catalog={catalog} companyIds={["vinci"]} years={[2024]} mode="analysis" />);
    expect(screen.getByText("No report or verified facts")).toBeTruthy();
  });
});
