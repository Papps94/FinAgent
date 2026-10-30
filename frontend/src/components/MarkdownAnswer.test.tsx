import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { MarkdownAnswer } from "./MarkdownAnswer";

describe("MarkdownAnswer", () => {
  it("renders financial Markdown and interactive citations", () => {
    const onCitationClick = vi.fn();
    render(
      <MarkdownAnswer
        answer={"## Comparison\n\n**Revenue**\n\n| Company | Value |\n|---|---:|\n| Airbus | 73 |\n\n- IFRS result [S2]"}
        turnId="turn-1"
        onCitationClick={onCitationClick}
      />,
    );

    expect(screen.getByRole("heading", { name: "Comparison" })).toBeTruthy();
    expect(screen.getByRole("table")).toBeTruthy();
    expect(screen.getByText("Revenue").tagName).toBe("STRONG");
    fireEvent.click(screen.getByRole("link", { name: "S2" }));
    expect(onCitationClick).toHaveBeenCalledWith("S2");
  });

  it("does not render unsafe raw HTML", () => {
    const { container } = render(
      <MarkdownAnswer
        answer={'Safe <script>alert("x")</script> <img src="x" onerror="alert(1)">'}
        turnId="turn-1"
        onCitationClick={() => undefined}
      />,
    );

    expect(container.querySelector("script")).toBeNull();
    expect(container.querySelector("img")).toBeNull();
  });

  it("does not link citation labels absent from the supplied sources", () => {
    render(<MarkdownAnswer answer="Known [S1], unknown [S99]." turnId="turn-2"
      sources={[{ source_id: "S1", chunk_id: "c1", company: "Airbus", reporting_year: 2025,
        document_type: "Report", source_filename: "airbus.pdf", page_numbers: [7],
        section_path: [], content_type: "table", similarity_score: 0.9 }]}
      onCitationClick={() => undefined} />);
    expect(screen.getByRole("link", { name: "S1" }).getAttribute("title")).toContain("airbus.pdf");
    expect(screen.queryByRole("link", { name: "S99" })).toBeNull();
  });
});
