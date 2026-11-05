import type {
  AnalysisOptionsResponse,
  AnalysisRun,
  AnalysisRequest,
  AnalysisResolutionResponse,
  AnalysisResponse,
  AskResponse,
  Company,
  CompanySummary,
  CompanyCatalogEntry,
  ConversationDetail,
  ConversationSummary,
  DocumentJob,
  DocumentUploadResponse,
  HealthResponse,
  FinancialReportJob,
  FinancialReportRequest,
  ModelCatalog,
} from "./types";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "/api").replace(/\/$/, "");
let csrfToken: string | null = null;

export interface AuthSession {
  enabled: boolean;
  authenticated: boolean;
  csrf_token: string | null;
}

export async function getAuthSession(): Promise<AuthSession> {
  const session = await request<AuthSession>("/auth/session");
  csrfToken = session.csrf_token;
  return session;
}

export async function signIn(password: string): Promise<AuthSession> {
  const session = await request<AuthSession>("/auth/login", {
    method: "POST", body: JSON.stringify({ password }),
  });
  csrfToken = session.csrf_token;
  return session;
}

export async function signOut(): Promise<void> {
  try {
    await request<void>("/auth/logout", { method: "POST" });
  } finally {
    csrfToken = null;
  }
}

export function getAnalysisStatements(company: string, year: number): Promise<{ statements: import("./types").StatementView[] }> {
  return request(`/analysis/statements?company_id=${encodeURIComponent(company)}&reporting_year=${year}`);
}

interface ErrorPayload {
  detail?: string;
}

export class ApiError extends Error {
  constructor(
    message: string,
    public readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    const headers = new Headers(init?.headers);
    if (init?.body && !(init.body instanceof FormData) && !headers.has("Content-Type")) {
      headers.set("Content-Type", "application/json");
    }
    const method = (init?.method || "GET").toUpperCase();
    if (csrfToken && !["GET", "HEAD", "OPTIONS"].includes(method)) {
      headers.set("X-CSRF-Token", csrfToken);
    }
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers,
      credentials: "same-origin",
    });
  } catch {
    throw new ApiError(
      "Could not reach the FinAgent API. Confirm that FastAPI is running on port 8000.",
      0,
    );
  }

  if (!response.ok) {
    if (response.status === 401 && path !== "/auth/login" && path !== "/auth/session") {
      csrfToken = null;
      window.dispatchEvent(new Event("finagent:session-expired"));
    }
    let message = `The FinAgent API returned HTTP ${response.status}.`;
    try {
      const payload = (await response.json()) as ErrorPayload;
      if (typeof payload.detail === "string") {
        message = payload.detail;
      }
    } catch {
      // Keep the safe status-only fallback when the response is not JSON.
    }
    throw new ApiError(message, response.status);
  }

  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>("/health");
}

export function getCompanies(): Promise<CompanySummary[]> {
  return request<CompanySummary[]>("/companies");
}

export function getCompanyCatalog(): Promise<CompanyCatalogEntry[]> {
  return request<CompanyCatalogEntry[]>("/company-catalog");
}

export function documentPdfUrl(documentId: string, page?: number): string {
  const fragment = page && page > 0 ? `#page=${page}` : "";
  return `${API_BASE_URL}/documents/${encodeURIComponent(documentId)}/file${fragment}`;
}

export function getCompany(companyId: string): Promise<Company> {
  return request<Company>(`/companies/${encodeURIComponent(companyId)}`);
}

export function askQuestion(question: string, conversationId?: string): Promise<AskResponse> {
  return request<AskResponse>("/ask", {
    method: "POST",
    body: JSON.stringify({ question, ...(conversationId ? { conversation_id: conversationId } : {}) }),
  });
}

export function getModelCatalog(): Promise<ModelCatalog> {
  return request<ModelCatalog>("/models");
}

export function createConversation(model?: string, reasoningEffort?: string): Promise<ConversationSummary> {
  return request<ConversationSummary>("/conversations", {
    method: "POST", ...(model || reasoningEffort ? { body: JSON.stringify({ model, reasoning_effort: reasoningEffort }) } : {}),
  });
}

export function listConversations(): Promise<ConversationSummary[]> {
  return request<ConversationSummary[]>("/conversations");
}

export function getConversation(id: string): Promise<ConversationDetail> {
  return request<ConversationDetail>(`/conversations/${encodeURIComponent(id)}`);
}

export function renameConversation(id: string, title: string): Promise<ConversationSummary> {
  return request<ConversationSummary>(`/conversations/${encodeURIComponent(id)}`, {
    method: "PATCH", body: JSON.stringify({ title }),
  });
}

export function selectConversationModel(id: string, model: string, reasoningEffort: string): Promise<ConversationSummary> {
  return request<ConversationSummary>(`/conversations/${encodeURIComponent(id)}/model`, {
    method: "PATCH", body: JSON.stringify({ model, reasoning_effort: reasoningEffort }),
  });
}

export function deleteConversation(id: string): Promise<void> {
  return request<void>(`/conversations/${encodeURIComponent(id)}`, { method: "DELETE" });
}

export function getDocuments(): Promise<DocumentJob[]> {
  return request<DocumentJob[]>("/documents");
}

export function getDocumentStatus(documentId: string): Promise<DocumentJob> {
  return request<DocumentJob>(`/documents/${encodeURIComponent(documentId)}`);
}

export function uploadDocument(form: FormData): Promise<DocumentUploadResponse> {
  return request<DocumentUploadResponse>("/documents", {
    method: "POST",
    body: form,
  });
}

export function retryDocument(documentId: string): Promise<DocumentJob> {
  return request<DocumentJob>(`/documents/${encodeURIComponent(documentId)}/retry`, {
    method: "POST",
  });
}

export function getAnalysisOptions(): Promise<AnalysisOptionsResponse> {
  return request<AnalysisOptionsResponse>("/analysis/options");
}

export function createAnalysis(payload: AnalysisRequest): Promise<AnalysisResponse> {
  return request<AnalysisResponse>("/analysis", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function resolveAnalysis(
  payload: AnalysisRequest,
): Promise<AnalysisResolutionResponse> {
  return request<AnalysisResolutionResponse>("/analysis/resolve", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function createAnalysisRun(payload: AnalysisRequest): Promise<AnalysisRun> {
  return request<AnalysisRun>("/analysis/runs", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function getAnalysisRun(runId: string): Promise<AnalysisRun> {
  return request<AnalysisRun>(`/analysis/runs/${encodeURIComponent(runId)}`);
}

export function retryAnalysisRun(runId: string): Promise<AnalysisRun> {
  return request<AnalysisRun>(`/analysis/runs/${encodeURIComponent(runId)}/retry`, {
    method: "POST",
  });
}

export function createFinancialReport(payload: FinancialReportRequest): Promise<FinancialReportJob> {
  return request<FinancialReportJob>("/reports", {
    method: "POST", body: JSON.stringify(payload),
  });
}

export function getFinancialReport(id: string): Promise<FinancialReportJob> {
  return request<FinancialReportJob>(`/reports/${encodeURIComponent(id)}`);
}

export function getFinancialReports(): Promise<FinancialReportJob[]> {
  return request<FinancialReportJob[]>("/reports");
}

export function retryFinancialReport(id: string): Promise<FinancialReportJob> {
  return request<FinancialReportJob>(`/reports/${encodeURIComponent(id)}/retry`, { method: "POST" });
}

export function financialReportDownloadUrl(id: string): string {
  return `${API_BASE_URL}/reports/${encodeURIComponent(id)}/download`;
}
