import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { AnswerSource } from "../types";
import { SourcesPanel } from "./SourcesPanel";

function source(sourceId: string, page: number): AnswerSource {
  return {
    source_id: sourceId,
    chunk_id: `chunk-${sourceId}`,
    company: sourceId === "S2" ? "Safran" : "Airbus",
    reporting_year: 2025,
    document_type: "Annual report",
    source_filename: `${sourceId}.pdf`,
    page_numbers: [page],
    section_path: ["Financial statements", "Income statement"],
    content_type: "table",
    similarity_score: 0.8,
  };
}

describe("SourcesPanel", () => {
  afterEach(cleanup);
  it("shows cited sources first and separates additional retrieved sources", () => {
    const { container } = render(
      <SourcesPanel
        sources={[source("S1", 10), source("S2", 20), source("S3", 30)]}
        answer="Safran profit is reported here [S2]."
        turnId="turn-1"
        open
        highlightedSourceId={null}
        onToggle={() => undefined}
      />,
    );

    expect(screen.getByText("Cited in answer")).toBeTruthy();
    expect(screen.getByText("Additional retrieved sources")).toBeTruthy();
    const text = container.textContent ?? "";
    expect(text.indexOf("S2")).toBeLessThan(text.indexOf("S1"));
    expect(container.querySelector("#source-turn-1-S2")).toBeTruthy();
    expect(screen.getByText(/Safran · 2025 · Page 20/)).toBeTruthy();
  });

  it("shows document and statement details only when present", () => {
    const detailed = { ...source("S4", 31), document_title: "FY 2025 Financial Statements",
      statement_type: "consolidated_income_statement", content_type: "statement_row" };
    render(<SourcesPanel sources={[detailed]} answer="Figure [S4]." turnId="turn-2"
      open highlightedSourceId="S4" onToggle={() => undefined} />);
    expect(screen.getAllByText("FY 2025 Financial Statements")).toHaveLength(2);
    expect(screen.getByText("consolidated income statement")).toBeTruthy();
    expect(screen.queryByText(/Retrieval score/)).toBeNull();
  });
});
