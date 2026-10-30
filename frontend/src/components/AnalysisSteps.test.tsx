import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { ToolTrace } from "../types";
import { AnalysisSteps } from "./AnalysisSteps";

describe("AnalysisSteps", () => {
  afterEach(cleanup);
  it("shows actual safe tool status and metadata only after expansion", () => {
    const steps: ToolTrace[] = [{
      tool_name: "search_reports", argument_summary: { company_filter: true, top_k: 5,
        hidden_query: "secret question" }, duration_ms: 14, status: "success", executed: true,
      result_metadata: { source_count: 2, hidden_text: "private report text" },
    }, {
      tool_name: "calculate_financial_ratio", argument_summary: { metric_name: "roe" },
      duration_ms: 3, status: "rejected", executed: false,
      error_code: "invalid_tool_arguments", result_metadata: {},
    }];
    const { container } = render(<AnalysisSteps steps={steps} />);
    const toggle = screen.getByRole("button", { name: /Analysis steps/ });
    expect(toggle.getAttribute("aria-expanded")).toBe("false");
    fireEvent.click(toggle);
    expect(toggle.getAttribute("aria-expanded")).toBe("true");
    expect(screen.getByText("Search reports")).toBeTruthy();
    expect(screen.getByText("Calculate financial ratio")).toBeTruthy();
    expect(screen.getByText("Invalid tool request")).toBeTruthy();
    expect(container.textContent).not.toContain("secret question");
    expect(container.textContent).not.toContain("private report text");
  });

  it("does not simulate steps for a direct answer", () => {
    render(<AnalysisSteps steps={[]} />);
    fireEvent.click(screen.getByRole("button", { name: /Analysis steps/ }));
    expect(screen.getByText("No tools were executed for this answer.")).toBeTruthy();
  });
});
