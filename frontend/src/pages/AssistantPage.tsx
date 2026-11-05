import {
  AlertCircle,
  ArrowUp,
  Bot,
  Check,
  ChevronDown,
  Gauge,
  PanelLeft,
  Pencil,
  Plus,
  ShieldCheck,
  Sparkles,
  Trash2,
  UserRound,
} from "lucide-react";
import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";

import { ApiError, askQuestion, createConversation, deleteConversation, getConversation, getModelCatalog, listConversations, renameConversation, selectConversationModel } from "../api";
import { AnalysisSteps } from "../components/AnalysisSteps";
import { ChatReportCard } from "../components/ChatReportCard";
import { MarkdownAnswer } from "../components/MarkdownAnswer";
import { SourcesPanel } from "../components/SourcesPanel";
import type { AnswerSource, ConversationDetail, ConversationSummary, ConversationTurn, ModelCatalog } from "../types";
import "./remaining-pages-craft.css";

interface AssistantPageProps {
  turns: ConversationTurn[];
  onTurnsChange: (turns: ConversationTurn[]) => void;
  activeConversationId: string | null;
  onActiveConversationChange: (id: string | null) => void;
  onSourcesReceived: (sources: AnswerSource[]) => void;
}

const suggestions = [
  "What was Airbus revenue in 2025?",
  "Compare Airbus revenue in 2024 and 2025.",
  "Compare Airbus and Safran profitability in 2025.",
];

const effortLabels: Record<string, string> = {
  low: "Low", medium: "Medium", high: "High", xhigh: "Extra High",
};

function AssistantTurn({ turn }: { turn: ConversationTurn }) {
  const [sourcesOpen, setSourcesOpen] = useState(false);
  const [highlightedSourceId, setHighlightedSourceId] = useState<string | null>(null);

  function handleCitationClick(sourceId: string) {
    setSourcesOpen(true);
    setHighlightedSourceId(sourceId);
    window.setTimeout(() => {
      const target = document.getElementById(`source-${turn.id}-${sourceId}`);
      if (target instanceof HTMLDetailsElement) target.open = true;
      target?.scrollIntoView({ behavior: "smooth", block: "center" });
    }, 0);
  }

  return (
    <section className="assistant-turn space-y-5" aria-label="Assistant conversation turn">
      <div className="flex justify-end gap-3">
        <div className="assistant-user-bubble max-w-[90%] rounded-2xl rounded-tr-md bg-ink-950 px-5 py-3.5 text-sm leading-6 text-white shadow-lg shadow-slate-900/8 sm:max-w-[76ch]">
          {turn.question}
        </div>
        <div className="grid size-9 shrink-0 place-items-center rounded-xl bg-slate-200 text-slate-600">
          <UserRound size={16} />
        </div>
      </div>
      <div className="flex items-start gap-3">
        <div className="grid size-9 shrink-0 place-items-center rounded-xl bg-emerald-100 text-mint-600">
          <Bot size={17} />
        </div>
        <div className={`min-w-0 flex-1 ${turn.reportJob ? "" : "2xl:grid 2xl:grid-cols-[minmax(0,1fr)_320px] 2xl:items-start 2xl:gap-5"}`}>
          <div className="assistant-answer-card min-w-0 rounded-2xl rounded-tl-md border border-slate-200 bg-white px-4 py-5 shadow-[0_8px_32px_rgba(15,23,42,0.035)] sm:px-7 sm:py-6">
            {turn.modelUsed && <p className="mb-3 text-[11px] font-medium uppercase tracking-wide text-slate-400">
              Answered with {turn.modelUsed}{turn.reasoningEffortUsed ? ` · Reasoning: ${effortLabels[turn.reasoningEffortUsed] ?? turn.reasoningEffortUsed}` : ""}
            </p>}
            {turn.reportJob
              ? <ChatReportCard initialJob={turn.reportJob} />
              : <MarkdownAnswer answer={turn.answer} turnId={turn.id} sources={turn.sources} onCitationClick={handleCitationClick} />}
          </div>
          <aside className={`assistant-evidence-rail mt-3 min-w-0 space-y-3 ${turn.reportJob ? "" : "2xl:mt-0"}`} aria-label="Answer evidence and execution">
            {turn.sources.length > 0 ? (
              <SourcesPanel
                sources={turn.sources}
                answer={turn.answer}
                turnId={turn.id}
                open={sourcesOpen}
                highlightedSourceId={highlightedSourceId}
                onToggle={() => setSourcesOpen((current) => !current)}
              />
            ) : (
              <div className="flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-4 py-3 text-xs text-slate-500">
                <ShieldCheck size={14} className="shrink-0 text-mint-600" />
                {turn.reportJob ? "The report's validated sources are listed in its PDF." :
                  "No report sources were returned for this answer."}
              </div>
            )}
            {turn.toolTrace && <AnalysisSteps steps={turn.toolTrace} />}
          </aside>
        </div>
      </div>
    </section>
  );
}

function LoadingDots() {
  return (
    <div className="flex h-7 items-center gap-1.5" aria-label="FinAgent is thinking">
      {[0, 1, 2].map((dot) => (
        <span
          key={dot}
          className="thinking-dot size-1.5 rounded-full bg-mint-500"
          style={{ animationDelay: `${dot * 150}ms` }}
        />
      ))}
    </div>
  );
}

function turnsFromConversation(conversation: ConversationDetail): ConversationTurn[] {
  const turns: ConversationTurn[] = [];
  for (let index = 0; index + 1 < conversation.messages.length; index += 2) {
    const user = conversation.messages[index];
    const assistant = conversation.messages[index + 1];
    if (user.role !== "user" || assistant.role !== "assistant") continue;
    turns.push({ id: assistant.id, question: user.content, answer: assistant.content,
      sources: assistant.sources ?? [], toolTrace: assistant.tool_trace ?? undefined,
      reportJob: assistant.report_job ?? undefined,
      modelUsed: assistant.model_used ?? undefined,
      reasoningEffortUsed: assistant.reasoning_effort_used ?? undefined });
  }
  return turns;
}

export function AssistantPage({ turns, onTurnsChange, activeConversationId,
  onActiveConversationChange, onSourcesReceived }: AssistantPageProps) {
  const [question, setQuestion] = useState(() => new URLSearchParams(window.location.search).get("question") || "");
  const [pendingQuestion, setPendingQuestion] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [limitError, setLimitError] = useState<413 | 429 | null>(null);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [modelCatalog, setModelCatalog] = useState<ModelCatalog | null>(null);
  const [selectedModel, setSelectedModel] = useState("");
  const [selectedEffort, setSelectedEffort] = useState("medium");
  const [modelMenuOpen, setModelMenuOpen] = useState(false);
  const [effortMenuOpen, setEffortMenuOpen] = useState(false);
  const [modelSaving, setModelSaving] = useState(false);
  const [modelError, setModelError] = useState<string | null>(null);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState("");
  const endRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (!historyOpen) return;
    const closeOnEscape = (event: globalThis.KeyboardEvent) => {
      if (event.key === "Escape") setHistoryOpen(false);
    };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [historyOpen]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns, loading, error]);

  useEffect(() => {
    let cancelled = false;
    async function initialize() {
      try {
        const [items, catalog] = await Promise.all([
          listConversations(), getModelCatalog().catch(() => null),
        ]);
        if (cancelled) return;
        setModelCatalog(catalog);
        setSelectedModel(catalog?.default_model ?? "");
        setConversations(items);
        const selected = activeConversationId ?? items[0]?.id;
        if (selected) {
          const detail = await getConversation(selected);
          if (!cancelled) {
            onActiveConversationChange(selected);
            onTurnsChange(turnsFromConversation(detail));
            setSelectedModel(detail.model ?? catalog?.default_model ?? "");
            setSelectedEffort(detail.reasoning_effort ?? "");
          }
        }
      } catch (caught) {
        if (!cancelled) setError(caught instanceof ApiError ? caught.message : "Could not load conversations.");
      } finally {
        if (!cancelled) setHistoryLoading(false);
      }
    }
    void initialize();
    return () => { cancelled = true; };
    // Session initialization belongs to this page mount; switches are explicit below.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function refreshConversations() {
    setConversations(await listConversations());
  }

  async function openConversation(id: string) {
    if (loading || historyLoading || editingId) return;
    setHistoryLoading(true);
    setError(null);
    try {
      const detail = await getConversation(id);
      onActiveConversationChange(id);
      onTurnsChange(turnsFromConversation(detail));
      setSelectedModel(detail.model ?? modelCatalog?.default_model ?? "");
      setSelectedEffort(detail.reasoning_effort ?? "");
      setModelMenuOpen(false);
      setEffortMenuOpen(false);
      setPendingQuestion(null);
      setHistoryOpen(false);
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : "Could not open this conversation.");
      await refreshConversations().catch(() => undefined);
    } finally {
      setHistoryLoading(false);
    }
  }

  async function newConversation() {
    if (loading || historyLoading) return;
    setError(null);
    try {
      const created = await createConversation(selectedModel || undefined, selectedEffort || undefined);
      onActiveConversationChange(created.id);
      onTurnsChange([]);
      setPendingQuestion(null);
      setConversations((current) => [created, ...current]);
      setSelectedModel(created.model ?? modelCatalog?.default_model ?? selectedModel);
      setSelectedEffort(created.reasoning_effort ?? "");
      setModelMenuOpen(false);
      setEffortMenuOpen(false);
      setHistoryOpen(false);
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : "Could not create a conversation.");
    }
  }

  async function chooseModel(model: string) {
    if (model === selectedModel) { setModelMenuOpen(false); return; }
    const supported = modelCatalog?.models.find((item) => item.id === model)?.reasoning_efforts ?? [];
    const effort = supported.includes(selectedEffort) ? selectedEffort : "medium";
    setModelSaving(true);
    setModelError(null);
    try {
      if (activeConversationId) {
        const updated = await selectConversationModel(activeConversationId, model, effort);
        setConversations((current) => current.map((item) => item.id === updated.id ? updated : item));
      }
      setSelectedModel(model);
      setSelectedEffort(effort);
      setModelMenuOpen(false);
    } catch (caught) {
      setModelError(caught instanceof ApiError ? caught.message : "Could not select this model.");
    } finally {
      setModelSaving(false);
    }
  }

  async function chooseEffort(effort: string) {
    if (effort === selectedEffort) { setEffortMenuOpen(false); return; }
    setModelSaving(true);
    setModelError(null);
    try {
      if (activeConversationId) {
        const updated = await selectConversationModel(activeConversationId, selectedModel, effort);
        setConversations((current) => current.map((item) => item.id === updated.id ? updated : item));
      }
      setSelectedEffort(effort);
      setEffortMenuOpen(false);
    } catch (caught) {
      setModelError(caught instanceof ApiError ? caught.message : "Could not select this reasoning level.");
    } finally {
      setModelSaving(false);
    }
  }

  async function saveTitle(id: string) {
    const title = editingTitle.trim();
    if (!title) return;
    try {
      const updated = await renameConversation(id, title);
      setConversations((current) => current.map((item) => item.id === id ? updated : item));
      setEditingId(null);
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : "Could not rename this conversation.");
    }
  }

  async function removeConversation(id: string) {
    if (loading || !window.confirm("Delete this conversation and its saved messages?")) return;
    try {
      await deleteConversation(id);
      setConversations((current) => current.filter((item) => item.id !== id));
      if (activeConversationId === id) {
        onActiveConversationChange(null);
        onTurnsChange([]);
      }
      setEditingId(null);
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : "Could not delete this conversation.");
    }
  }

  async function submit(value: string) {
    const trimmed = value.trim();
    if (!trimmed || loading || historyLoading) return;

    setQuestion("");
    setPendingQuestion(trimmed);
    setError(null);
    setLimitError(null);
    setLoading(true);
    try {
      let conversationId = activeConversationId;
      if (!conversationId) {
        const created = await createConversation(selectedModel || undefined, selectedEffort || undefined);
        conversationId = created.id;
        onActiveConversationChange(conversationId);
        setConversations((current) => [created, ...current]);
      }
      const response = await askQuestion(trimmed, conversationId);
      const newTurn: ConversationTurn = {
        id: `${Date.now()}-${Math.random().toString(16).slice(2)}`,
        question: trimmed,
        answer: response.answer,
        sources: response.sources,
        toolTrace: response.tool_trace ?? undefined,
        reportJob: response.report_job ?? undefined,
        modelUsed: response.model_used ?? undefined,
        reasoningEffortUsed: response.reasoning_effort_used ?? undefined,
      };
      onTurnsChange([...turns, newTurn]);
      onSourcesReceived(response.sources);
      setPendingQuestion(null);
      await refreshConversations().catch(() => undefined);
    } catch (caught) {
      const status = caught instanceof ApiError ? caught.status : 0;
      if (status === 413 || status === 429) {
        setLimitError(status);
        setQuestion(trimmed);
      }
      setError(
        caught instanceof ApiError
          ? caught.message
          : "FinAgent could not complete the request. Please try again.",
      );
    } finally {
      setLoading(false);
      textareaRef.current?.focus();
    }
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    void submit(question);
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void submit(question);
    }
  }

  const isEmpty = turns.length === 0 && !pendingQuestion;
  const activeModel = modelCatalog?.models.find((item) => item.id === selectedModel);

  return (
    <div className="assistant-workspace flex min-h-screen flex-col bg-fog-50">
      <header className="assistant-header relative z-20 border-b border-slate-200/80 bg-white px-4 py-4 sm:px-7 lg:px-10 xl:px-12">
        <div className="mx-auto flex max-w-[1440px] flex-col items-start gap-3 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
          <div className="flex items-center gap-3">
            <div className="grid size-10 place-items-center rounded-xl bg-ink-950 text-mint-400">
              <Bot size={20} />
            </div>
            <div>
              <h1 className="text-base font-semibold tracking-[-0.02em] text-ink-950">AI Research Assistant</h1>
              <p className="text-xs text-slate-500">Tool-assisted · source-grounded</p>
            </div>
          </div>
          <div className="assistant-header-actions flex w-full flex-wrap items-center gap-2 sm:ml-auto sm:w-auto sm:flex-nowrap sm:justify-end sm:gap-3">
            <button type="button" aria-label="Show conversation history" aria-expanded={historyOpen}
              onClick={() => setHistoryOpen((open) => !open)} className="assistant-history-trigger lg:hidden">
              <PanelLeft size={16} /> Conversations
            </button>
            <button
              onClick={() => void newConversation()}
              disabled={loading || historyLoading}
              className="ml-auto inline-flex min-h-10 items-center gap-2 rounded-xl border border-slate-200 px-3 py-2 text-xs font-semibold text-slate-600 transition hover:bg-slate-50 sm:ml-0"
            >
              <Plus size={14} />
              New Chat
            </button>
          </div>
        </div>
        {modelError && <p className="mx-auto mt-2 max-w-[1440px] text-xs text-rose-600" role="alert">{modelError}</p>}
      </header>

      <div className="assistant-layout mx-auto flex w-full max-w-[1900px] flex-1 flex-col lg:flex-row">
        {historyOpen && <button type="button" className="assistant-history-backdrop lg:hidden" aria-label="Close conversation history" onClick={() => setHistoryOpen(false)} />}
        <aside className={`assistant-history ${historyOpen ? "assistant-history-open" : ""} w-full shrink-0 border-b border-slate-200 bg-white p-4 lg:w-64 lg:border-b-0 lg:border-r xl:w-72`} aria-label="Conversation history">
          <p className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-500">Conversations</p>
          {historyLoading && <p className="text-xs text-slate-500">Loading history…</p>}
          {!historyLoading && conversations.length === 0 && <p className="text-xs text-slate-500">No saved conversations yet.</p>}
          <div className="assistant-history-list flex gap-2 overflow-x-auto lg:flex-col lg:overflow-y-auto">
            {conversations.map((conversation) => (
              <div key={conversation.id} className={`flex min-w-48 items-center gap-1 rounded-xl p-1 ${activeConversationId === conversation.id ? "bg-emerald-50" : "hover:bg-slate-50"}`}>
                {editingId === conversation.id ? (
                  <form className="flex min-w-0 flex-1" onSubmit={(event) => { event.preventDefault(); void saveTitle(conversation.id); }}>
                    <input aria-label="Conversation title" autoFocus maxLength={120} value={editingTitle}
                      onChange={(event) => setEditingTitle(event.target.value)}
                      onBlur={() => void saveTitle(conversation.id)}
                      className="min-w-0 flex-1 rounded border border-slate-300 px-2 py-1 text-xs" />
                  </form>
                ) : (
                  <button onClick={() => void openConversation(conversation.id)} disabled={loading || historyLoading}
                    className="min-w-0 flex-1 truncate px-2 py-2 text-left text-xs font-medium text-ink-900"
                    title={conversation.title}>{conversation.title}</button>
                )}
                <button aria-label={`Rename ${conversation.title}`} title="Rename" disabled={loading}
                  onClick={() => { setEditingId(conversation.id); setEditingTitle(conversation.title); }}
                  className="rounded p-1 text-slate-500 hover:text-ink-900"><Pencil size={13} /></button>
                <button aria-label={`Delete ${conversation.title}`} title="Delete" disabled={loading}
                  onClick={() => void removeConversation(conversation.id)}
                  className="rounded p-1 text-slate-500 hover:text-rose-600"><Trash2 size={13} /></button>
              </div>
            ))}
          </div>
        </aside>
      <div className="assistant-chat-column min-w-0 flex-1">
      <div className="assistant-chat-scroll scrollbar-subtle flex-1 overflow-y-auto px-4 sm:px-7 lg:px-8 xl:px-10">
        <div className="mx-auto max-w-[1520px] py-7 sm:py-10">
          {isEmpty && (
            <section className="flex min-h-[52vh] flex-col items-center justify-center text-center">
              <div className="relative">
                <div className="absolute inset-0 rounded-3xl bg-mint-400/25 blur-2xl" />
                <div className="relative grid size-16 place-items-center rounded-2xl bg-ink-950 text-mint-400 shadow-xl shadow-slate-900/15">
                  <Sparkles size={27} />
                </div>
              </div>
              <p className="mt-7 text-xs font-semibold uppercase tracking-[0.18em] text-mint-600">FinAgent research</p>
              <h2 className="mt-3 max-w-2xl text-3xl font-semibold tracking-[-0.04em] text-ink-950 sm:text-4xl">
                What would you like to understand?
              </h2>
              <p className="mt-4 max-w-xl text-sm leading-6 text-slate-500">
                Ask about indexed reports, financial concepts, or calculations. Report-specific answers include the source pages used.
              </p>
              <div className="mt-8 grid w-full max-w-2xl gap-3 sm:grid-cols-3">
                {suggestions.map((suggestion) => (
                  <button
                    key={suggestion}
                    disabled={historyLoading}
                    onClick={() => void submit(suggestion)}
                    className="rounded-2xl border border-slate-200 bg-white p-4 text-left text-xs leading-5 text-slate-600 shadow-sm transition hover:-translate-y-0.5 hover:border-mint-400 hover:shadow-md"
                  >
                    {suggestion}
                  </button>
                ))}
              </div>
            </section>
          )}

          <div className="space-y-10">
            {turns.map((turn) => <AssistantTurn key={turn.id} turn={turn} />)}

            {pendingQuestion && (
              <section className="space-y-5">
                <div className="flex justify-end gap-3">
                  <div className="max-w-[90%] rounded-2xl rounded-tr-md bg-ink-950 px-5 py-3.5 text-sm leading-6 text-white sm:max-w-[76ch]">
                    {pendingQuestion}
                  </div>
                  <div className="grid size-9 shrink-0 place-items-center rounded-xl bg-slate-200 text-slate-600">
                    <UserRound size={16} />
                  </div>
                </div>
                {loading && (
                  <div className="flex items-start gap-3">
                    <div className="grid size-9 shrink-0 place-items-center rounded-xl bg-emerald-100 text-mint-600">
                      <Bot size={17} />
                    </div>
                    <div className="rounded-2xl rounded-tl-md border border-slate-200 bg-white px-5 py-3.5 shadow-sm">
                      <LoadingDots />
                    </div>
                  </div>
                )}
              </section>
            )}

            {error && (
              <div className="ml-12 rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700">
                <div className="flex items-start gap-3">
                  <AlertCircle size={18} className="mt-0.5 shrink-0" />
                  <div>
                    <p className="font-semibold">{limitError ? "Request limit reached" : "The request could not be completed"}</p>
                    <p className="mt-1 leading-5 text-rose-600">{error}</p>
                    {pendingQuestion && (
                      <button
                        onClick={() => limitError === 413
                          ? (setPendingQuestion(null), textareaRef.current?.focus())
                          : void submit(pendingQuestion)}
                        className="mt-3 font-semibold underline underline-offset-4"
                      >
                        {limitError === 413 ? "Edit question" : "Try again"}
                      </button>
                    )}
                  </div>
                </div>
              </div>
            )}
          </div>
          <div ref={endRef} />
        </div>
      </div>

      <div className="assistant-composer-wrap border-t border-slate-200/80 bg-white/90 px-4 py-4 backdrop-blur-xl sm:px-7 lg:px-10 xl:px-12">
        <form onSubmit={handleSubmit} className="assistant-composer-form mx-auto max-w-[1520px]">
          <div className="assistant-composer rounded-2xl border border-slate-300 bg-white p-2 shadow-[0_12px_40px_rgba(15,23,42,0.09)] transition focus-within:border-mint-500 focus-within:ring-4 focus-within:ring-emerald-100">
            <textarea
              ref={textareaRef}
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={handleKeyDown}
              rows={1}
              maxLength={2000}
              placeholder="Ask about a company, report, or financial metric…"
              className="max-h-40 min-h-11 flex-1 resize-none bg-transparent px-3 py-3 text-sm leading-5 text-ink-900 outline-none placeholder:text-slate-400"
              disabled={loading || historyLoading}
              aria-label="Question for FinAgent"
            />
            <div className="assistant-composer-footer">
              <div className="assistant-composer-settings">
                <div className="relative">
                  <button type="button" aria-label="Choose conversation model" aria-expanded={modelMenuOpen}
                    disabled={loading || historyLoading || modelSaving || !modelCatalog}
                    onClick={() => { setEffortMenuOpen(false); setModelMenuOpen((open) => !open); }}
                    className="assistant-setting-button">
                    <Sparkles size={14} className="text-mint-600" />
                    <span className="assistant-model-name">{activeModel?.label ?? (selectedModel || "Model")}</span>
                    <ChevronDown size={13} aria-hidden="true" />
                  </button>
                  {modelMenuOpen && modelCatalog && <div className="assistant-setting-menu assistant-model-menu absolute bottom-full left-0 z-30 mb-2 max-h-[min(60vh,440px)] w-72 overflow-y-auto rounded-2xl border border-slate-200 bg-white p-2 shadow-xl shadow-slate-900/10" role="menu" aria-label="Conversation models">
                    <p className="px-3 pb-2 pt-1 text-[11px] font-semibold text-slate-500">Choose a model</p>
                    {modelCatalog.models.map((option) => <button key={option.id} type="button" role="menuitemradio"
                      aria-checked={selectedModel === option.id} disabled={!option.verified || modelSaving}
                      onClick={() => void chooseModel(option.id)}
                      className="flex w-full items-center justify-between rounded-xl px-3 py-2.5 text-left text-sm text-ink-900 transition hover:bg-emerald-50 disabled:cursor-not-allowed disabled:text-slate-400">
                      <span><span className="block font-semibold">{option.label}</span><span className="text-xs text-slate-500">{option.id}{!option.verified ? " · availability unverified" : ""}</span></span>
                      {selectedModel === option.id && <Check size={16} className="text-mint-600" />}
                    </button>)}
                    <p className="border-t border-slate-100 px-3 pt-3 text-xs leading-5 text-slate-500">
                      {modelCatalog.report_model ? `Report commentary uses ${modelCatalog.report_model}${modelCatalog.report_reasoning_effort ? ` · ${effortLabels[modelCatalog.report_reasoning_effort] ?? modelCatalog.report_reasoning_effort}` : ""}.` : "Report commentary follows this model and reasoning level."}
                    </p>
                  </div>}
                </div>
                <div className="relative">
                  <button type="button" aria-label="Choose reasoning effort" aria-expanded={effortMenuOpen}
                    disabled={loading || historyLoading || modelSaving || !activeModel?.verified}
                    onClick={() => { setModelMenuOpen(false); setEffortMenuOpen((open) => !open); }}
                    className="assistant-setting-button">
                    <Gauge size={14} className="text-mint-600" />
                    <span>{effortLabels[selectedEffort] ?? "Model default"}</span>
                    <ChevronDown size={13} aria-hidden="true" />
                  </button>
                  {effortMenuOpen && activeModel && <div className="assistant-setting-menu absolute bottom-full left-0 z-30 mb-2 w-56 rounded-2xl border border-slate-200 bg-white p-2 shadow-xl shadow-slate-900/10" role="menu" aria-label="Reasoning efforts">
                    <p className="px-3 pb-2 pt-1 text-[11px] font-semibold text-slate-500">Reasoning effort</p>
                    {activeModel.reasoning_efforts.map((effort) => <button key={effort} type="button" role="menuitemradio"
                      aria-checked={selectedEffort === effort} disabled={modelSaving}
                      onClick={() => void chooseEffort(effort)}
                      className="flex w-full items-center justify-between rounded-xl px-3 py-2.5 text-left text-sm font-medium text-ink-900 transition hover:bg-emerald-50">
                      {effortLabels[effort] ?? effort}
                      {selectedEffort === effort && <Check size={16} className="text-mint-600" />}
                    </button>)}
                    <p className="border-t border-slate-100 px-3 pt-3 text-xs leading-5 text-slate-500">Higher effort can take longer and use more tokens.</p>
                  </div>}
                </div>
              </div>
              <button
                type="submit"
                disabled={!question.trim() || loading || historyLoading}
                className="assistant-send-button grid size-10 shrink-0 place-items-center rounded-xl bg-ink-950 text-white transition hover:bg-ink-800 disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-400"
                aria-label="Send question"
              >
                <ArrowUp size={18} strokeWidth={2.2} />
              </button>
            </div>
          </div>
          <p className="mt-2 text-center text-[10px] text-slate-400">
            Enter to send · Shift + Enter for a new line · Verify important financial decisions
          </p>
        </form>
      </div>
      </div>
      </div>
    </div>
  );
}
