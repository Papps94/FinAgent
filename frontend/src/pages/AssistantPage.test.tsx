import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ApiError, askQuestion, createConversation, deleteConversation, getConversation, getFinancialReport, getModelCatalog, listConversations, renameConversation, selectConversationModel } from "../api";
import type { ConversationTurn, FinancialReportJob } from "../types";
import { AssistantPage } from "./AssistantPage";

vi.mock("../api", async (importOriginal) => ({ ApiError: (await importOriginal<typeof import("../api")>()).ApiError,
  askQuestion: vi.fn(), createConversation: vi.fn(),
  listConversations: vi.fn(), getConversation: vi.fn(), renameConversation: vi.fn(),
  deleteConversation: vi.fn(), getFinancialReport: vi.fn(),
  getDocuments: vi.fn().mockResolvedValue([]),
  getModelCatalog: vi.fn(), selectConversationModel: vi.fn(),
  retryFinancialReport: vi.fn(), financialReportDownloadUrl: vi.fn((id: string) => `/api/reports/${id}/download`) }));

const saved = { id: "session-1", title: "Airbus research", created_at: "2025-01-01",
  updated_at: "2025-01-01", message_count: 0 };

describe("AssistantPage", () => {
  afterEach(cleanup);
  beforeEach(() => {
    Element.prototype.scrollIntoView = vi.fn();
    vi.mocked(askQuestion).mockReset();
    vi.mocked(listConversations).mockReset().mockResolvedValue([]);
    vi.mocked(createConversation).mockReset().mockResolvedValue(saved);
    vi.mocked(getConversation).mockReset();
    vi.mocked(renameConversation).mockReset();
    vi.mocked(deleteConversation).mockReset();
    vi.mocked(getFinancialReport).mockReset();
    vi.mocked(getModelCatalog).mockReset().mockResolvedValue({
      models: [{ id: "gpt-5.6-terra", label: "GPT-5.6 Terra", verified: true,
        reasoning_efforts: ["low", "medium", "high", "xhigh"] },
        { id: "gpt-5-mini", label: "GPT-5 Mini", verified: true,
          reasoning_efforts: ["low", "medium", "high"] }],
      default_model: "gpt-5.6-terra", report_model: "gpt-5.6-terra",
      report_reasoning_effort: null, verification_available: true,
    });
    vi.mocked(selectConversationModel).mockReset();
  });

  it("renders real API trace and opens cited source details", async () => {
    vi.mocked(askQuestion).mockResolvedValue({
      answer: "## Result\n\n| Company | Revenue |\n|---|---:|\n| Airbus | 100 [S1] |",
      model_used: "gpt-5.6-terra",
      sources: [{ source_id: "S1", chunk_id: "chunk-1", company: "Airbus",
        reporting_year: 2025, document_type: "Financial report", source_filename: "airbus.pdf",
        page_numbers: [24], section_path: ["Consolidated income statement"],
        content_type: "table", similarity_score: 0.91 }],
      tool_trace: [{ tool_name: "search_reports", argument_summary: { top_k: 5 },
        duration_ms: 12, status: "success", executed: true,
        result_metadata: { source_count: 1, result_count: 1 } }],
    });
    let turns: ConversationTurn[] = [];
    const onTurnsChange = vi.fn((next: ConversationTurn[]) => { turns = next; });
    const onSourcesReceived = vi.fn();
    const onActiveConversationChange = vi.fn();
    const { rerender } = render(<AssistantPage turns={turns} onTurnsChange={onTurnsChange}
      activeConversationId={null} onActiveConversationChange={onActiveConversationChange}
      onSourcesReceived={onSourcesReceived} />);
    await waitFor(() => expect(listConversations).toHaveBeenCalled());
    fireEvent.change(screen.getByRole("textbox", { name: "Question for FinAgent" }), {
      target: { value: "Airbus revenue in 2025?" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send question" }));
    await waitFor(() => expect(onTurnsChange).toHaveBeenCalledTimes(1));
    expect(askQuestion).toHaveBeenCalledWith("Airbus revenue in 2025?", "session-1");
    expect(onActiveConversationChange).toHaveBeenCalledWith("session-1");
    rerender(<AssistantPage turns={turns} onTurnsChange={onTurnsChange}
      activeConversationId="session-1" onActiveConversationChange={onActiveConversationChange}
      onSourcesReceived={onSourcesReceived} />);
    expect(screen.getByRole("table")).toBeTruthy();
    expect(screen.getByText("Answered with gpt-5.6-terra")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /Analysis steps/ }));
    expect(screen.getByText("Search reports")).toBeTruthy();
    fireEvent.click(screen.getByRole("link", { name: "S1" }));
    await waitFor(() => {
      const detail = document.getElementById(`source-${turns[0].id}-S1`) as HTMLDetailsElement | null;
      expect(detail?.open).toBe(true);
    });
    expect(screen.getByText(/Airbus · 2025 · Page 24/)).toBeTruthy();
    expect(onSourcesReceived).toHaveBeenCalledTimes(1);
  });

  it("keeps legacy answers usable when the trace field is absent", () => {
    const turn: ConversationTurn = { id: "legacy", question: "What is ROE?",
      answer: "ROE is a profitability ratio.", sources: [] };
    render(<AssistantPage turns={[turn]} onTurnsChange={() => undefined}
      activeConversationId={null} onActiveConversationChange={() => undefined}
      onSourcesReceived={() => undefined} />);
    expect(screen.getByText("ROE is a profitability ratio.")).toBeTruthy();
    expect(screen.queryByRole("button", { name: /Analysis steps/ })).toBeNull();
  });

  it("reopens saved answers and trace without asking the model", async () => {
    vi.mocked(listConversations).mockResolvedValue([saved]);
    vi.mocked(getConversation).mockResolvedValue({ ...saved, message_count: 2, messages: [
      { id: "user-1", sequence: 1, role: "user", content: "Airbus 2025?", created_at: "2025-01-01", sources: [] },
      { id: "answer-1", sequence: 2, role: "assistant", content: "Revenue [S1].", created_at: "2025-01-01",
        sources: [{ source_id: "S1", chunk_id: "c1", company: "Airbus", reporting_year: 2025,
          document_type: "FY report", source_filename: "airbus.pdf", page_numbers: [4],
          section_path: [], content_type: "table", similarity_score: 0.9 }],
        tool_trace: [{ tool_name: "search_reports", argument_summary: {}, duration_ms: 1,
          status: "success", executed: true, result_metadata: {} }] },
    ] });
    const onTurnsChange = vi.fn();
    render(<AssistantPage turns={[]} onTurnsChange={onTurnsChange}
      activeConversationId={null} onActiveConversationChange={() => undefined}
      onSourcesReceived={() => undefined} />);
    await waitFor(() => expect(onTurnsChange).toHaveBeenCalled());
    expect(onTurnsChange.mock.calls[0][0][0].answer).toBe("Revenue [S1].");
    expect(onTurnsChange.mock.calls[0][0][0].toolTrace[0].tool_name).toBe("search_reports");
    expect(askQuestion).not.toHaveBeenCalled();
  });

  it("reopens a saved queued report with its current ready status, not stale answer text", async () => {
    const reportJob: FinancialReportJob = {
      report_id: "report-1", request: { report_type: "company_comparison",
        company_ids: ["airbus", "safran"], fiscal_years: [2024, 2025] },
      status: "queued", attempt_count: 0, max_attempts: 3,
      created_at: "2025-01-01", updated_at: "2025-01-01", commentary_source: null,
      error_code: null, error_message: null, download_url: null,
    };
    vi.mocked(getFinancialReport).mockResolvedValue({ ...reportJob, status: "completed",
      commentary_source: "ai_interpretation", download_url: "/reports/report-1/download" });
    vi.mocked(listConversations).mockResolvedValue([saved]);
    vi.mocked(getConversation).mockResolvedValue({ ...saved, message_count: 2, messages: [
      { id: "user-1", sequence: 1, role: "user", content: "Generate a report", created_at: "2025-01-01", sources: [] },
      { id: "answer-1", sequence: 2, role: "assistant", content: "Your report is queued and generating.",
        created_at: "2025-01-01", sources: [], report_job: reportJob },
    ] });
    let turns: ConversationTurn[] = [];
    const onTurnsChange = vi.fn((next: ConversationTurn[]) => { turns = next; });
    const props = { onTurnsChange, activeConversationId: "session-1",
      onActiveConversationChange: vi.fn(), onSourcesReceived: vi.fn() };
    const { rerender } = render(<AssistantPage turns={turns} {...props} />);
    await waitFor(() => expect(onTurnsChange).toHaveBeenCalled());
    rerender(<AssistantPage turns={turns} {...props} />);
    expect(screen.queryByText("Your report is queued and generating.")).toBeNull();
    await waitFor(() => expect(screen.getByRole("link", { name: "Download PDF" })).toBeTruthy());
    expect(screen.getByText("Your financial report is ready. Download the PDF below.")).toBeTruthy();
    expect(screen.queryByText("Your report is queued and generating.")).toBeNull();
    expect(askQuestion).not.toHaveBeenCalled();
  });

  it("selects a verified model for a saved conversation and restores it on reload", async () => {
    vi.mocked(listConversations).mockResolvedValue([{ ...saved, model: "gpt-5.6-terra" }]);
    vi.mocked(getConversation).mockResolvedValue({ ...saved, model: "gpt-5.6-terra", messages: [] });
    vi.mocked(selectConversationModel).mockResolvedValue({ ...saved, model: "gpt-5-mini", reasoning_effort: "medium" });
    const props = { turns: [] as ConversationTurn[], onTurnsChange: vi.fn(),
      activeConversationId: "session-1", onActiveConversationChange: vi.fn(),
      onSourcesReceived: vi.fn() };
    const { unmount } = render(<AssistantPage {...props} />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Choose conversation model" })).not.toHaveProperty("disabled", true));
    fireEvent.click(screen.getByRole("button", { name: "Choose conversation model" }));
    fireEvent.click(screen.getByRole("menuitemradio", { name: /GPT-5 Mini/ }));
    await waitFor(() => expect(selectConversationModel).toHaveBeenCalledWith("session-1", "gpt-5-mini", "medium"));
    expect(screen.getByRole("button", { name: "Choose conversation model" }).textContent).toContain("GPT-5 Mini");
    unmount();
    vi.mocked(getConversation).mockResolvedValue({ ...saved, model: "gpt-5-mini", messages: [] });
    render(<AssistantPage {...props} />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Choose conversation model" }).textContent).toContain("GPT-5 Mini"));
  });

  it("shows only supported reasoning levels and persists the selection", async () => {
    vi.mocked(listConversations).mockResolvedValue([{ ...saved, model: "gpt-5-mini", reasoning_effort: "medium" }]);
    vi.mocked(getConversation).mockResolvedValue({ ...saved, model: "gpt-5-mini",
      reasoning_effort: "medium", messages: [] });
    vi.mocked(selectConversationModel).mockResolvedValue({ ...saved, model: "gpt-5-mini",
      reasoning_effort: "high" });
    render(<AssistantPage turns={[]} onTurnsChange={vi.fn()}
      activeConversationId="session-1" onActiveConversationChange={vi.fn()}
      onSourcesReceived={vi.fn()} />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Choose reasoning effort" })).not.toHaveProperty("disabled", true));
    fireEvent.click(screen.getByRole("button", { name: "Choose reasoning effort" }));
    expect(screen.getByRole("menuitemradio", { name: "High" })).toBeTruthy();
    expect(screen.queryByRole("menuitemradio", { name: "Extra High" })).toBeNull();
    fireEvent.click(screen.getByRole("menuitemradio", { name: "High" }));
    await waitFor(() => expect(selectConversationModel).toHaveBeenCalledWith("session-1", "gpt-5-mini", "high"));
  });

  it("keeps model controls inside the composer and toggles mobile conversation history", async () => {
    vi.mocked(listConversations).mockResolvedValue([saved]);
    vi.mocked(getConversation).mockResolvedValue({ ...saved, messages: [] });
    render(<AssistantPage turns={[]} onTurnsChange={vi.fn()}
      activeConversationId="session-1" onActiveConversationChange={vi.fn()}
      onSourcesReceived={vi.fn()} />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Choose conversation model" })).not.toHaveProperty("disabled", true));
    const composer = screen.getByRole("textbox", { name: "Question for FinAgent" }).closest("form");
    expect(composer?.contains(screen.getByRole("button", { name: "Choose conversation model" }))).toBe(true);
    expect(composer?.contains(screen.getByRole("button", { name: "Choose reasoning effort" }))).toBe(true);
    const historyButton = screen.getByRole("button", { name: "Show conversation history" });
    expect(historyButton.getAttribute("aria-expanded")).toBe("false");
    fireEvent.click(historyButton);
    expect(screen.getByRole("button", { name: "Close conversation history" })).toBeTruthy();
    expect(screen.getByRole("complementary", { name: "Conversation history" }).className).toContain("assistant-history-open");
    fireEvent.click(screen.getByRole("button", { name: "Close conversation history" }));
    expect(screen.getByRole("button", { name: "Show conversation history" }).getAttribute("aria-expanded")).toBe("false");
  });

  it("creates, renames, switches, and deletes conversations", async () => {
    vi.mocked(listConversations).mockResolvedValue([saved]);
    vi.mocked(getConversation).mockResolvedValue({ ...saved, messages: [] });
    vi.mocked(renameConversation).mockResolvedValue({ ...saved, title: "Renamed" });
    vi.mocked(deleteConversation).mockResolvedValue(undefined);
    vi.spyOn(window, "confirm").mockReturnValue(true);
    const onTurnsChange = vi.fn();
    const onActiveConversationChange = vi.fn();
    render(<AssistantPage turns={[]} onTurnsChange={onTurnsChange}
      activeConversationId="session-1" onActiveConversationChange={onActiveConversationChange}
      onSourcesReceived={() => undefined} />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Rename Airbus research" })).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Rename Airbus research" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Conversation title" }), { target: { value: "Renamed" } });
    fireEvent.submit(screen.getByRole("textbox", { name: "Conversation title" }).closest("form")!);
    await waitFor(() => expect(renameConversation).toHaveBeenCalledWith("session-1", "Renamed"));
    fireEvent.click(screen.getByRole("button", { name: "Delete Renamed" }));
    await waitFor(() => expect(deleteConversation).toHaveBeenCalledWith("session-1"));
    expect(onActiveConversationChange).toHaveBeenCalledWith(null);
    fireEvent.click(screen.getByRole("button", { name: "New Chat" }));
    await waitFor(() => expect(createConversation).toHaveBeenCalled());
    vi.mocked(window.confirm).mockRestore();
  });

  it("keeps the draft editable when the server rejects a question-size limit", async () => {
    vi.mocked(listConversations).mockResolvedValue([saved]);
    vi.mocked(getConversation).mockResolvedValue({ ...saved, messages: [] });
    vi.mocked(askQuestion).mockRejectedValue(new ApiError("Question is too long; shorten it and try again", 413));
    render(<AssistantPage turns={[]} onTurnsChange={vi.fn()}
      activeConversationId="session-1" onActiveConversationChange={vi.fn()}
      onSourcesReceived={vi.fn()} />);
    const input = screen.getByRole("textbox", { name: "Question for FinAgent" }) as HTMLTextAreaElement;
    await waitFor(() => expect(input).not.toHaveProperty("disabled", true));
    fireEvent.change(input, { target: { value: "A very long financial question" } });
    fireEvent.click(screen.getByRole("button", { name: "Send question" }));
    expect(await screen.findByText("Request limit reached")).toBeTruthy();
    expect(screen.getByText("Question is too long; shorten it and try again")).toBeTruthy();
    expect(input.value).toBe("A very long financial question");
    fireEvent.click(screen.getByRole("button", { name: "Edit question" }));
    expect(input.value).toBe("A very long financial question");
  });
});
