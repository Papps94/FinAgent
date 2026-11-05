import { useCallback, useEffect, useMemo, useState } from "react";
import { Navigate, Route, Routes, useLocation } from "react-router-dom";

import { getAuthSession, getCompanyCatalog, getHealth, signOut } from "./api";
import { AppShell } from "./components/AppShell";
import { LoginGate } from "./components/LoginGate";
import { AssistantPage } from "./pages/AssistantPage";
import { CompaniesPage } from "./pages/CompaniesPage";
import { DashboardPage } from "./pages/DashboardPage";
import { DocumentsPage } from "./pages/DocumentsPage";
import { AnalysisPage } from "./pages/AnalysisPage";
import { ReportsPage } from "./pages/ReportsPage";
import type {
  AnswerSource,
  CompanyCatalogEntry,
  ConversationTurn,
  DiscoveredDocument,
} from "./types";

type BackendStatus = "checking" | "online" | "offline";

function mergeDocuments(
  existing: DiscoveredDocument[],
  sources: AnswerSource[],
): DiscoveredDocument[] {
  const documents = new Map(existing.map((document) => [document.key, document]));
  for (const source of sources) {
    const key = `${source.company}|${source.reporting_year}|${source.source_filename}`;
    const current = documents.get(key);
    const pages = new Set([...(current?.pageNumbers ?? []), ...source.page_numbers]);
    documents.set(key, {
      key,
      company: source.company,
      reportingYear: source.reporting_year,
      documentType: source.document_type,
      sourceFilename: source.source_filename,
      pageNumbers: [...pages].sort((left, right) => left - right),
      sourceCount: (current?.sourceCount ?? 0) + 1,
    });
  }
  return [...documents.values()].sort((left, right) =>
    `${left.company}-${left.reportingYear}`.localeCompare(
      `${right.company}-${right.reportingYear}`,
    ),
  );
}

export default function App() {
  const location = useLocation();
  const [backendStatus, setBackendStatus] = useState<BackendStatus>("checking");
  const [companies, setCompanies] = useState<CompanyCatalogEntry[]>([]);
  const [companiesLoading, setCompaniesLoading] = useState(true);
  const [companiesError, setCompaniesError] = useState<string | null>(null);
  const [turns, setTurns] = useState<ConversationTurn[]>([]);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [documents, setDocuments] = useState<DiscoveredDocument[]>([]);
  const [authState, setAuthState] = useState<"checking" | "open" | "signed_out" | "error">("checking");
  const [authEnabled, setAuthEnabled] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);

  const loadBackendData = useCallback(async () => {
    setCompaniesLoading(true);
    setCompaniesError(null);
    setBackendStatus("checking");
    try {
      const [health, catalog] = await Promise.all([getHealth(), getCompanyCatalog()]);
      setBackendStatus(health.status === "ok" ? "online" : "offline");
      setCompanies(catalog);
    } catch (error) {
      setBackendStatus("offline");
      setCompaniesError(
        error instanceof Error ? error.message : "Could not load company data.",
      );
    } finally {
      setCompaniesLoading(false);
    }
  }, []);

  const checkAuth = useCallback(async () => {
    setAuthState("checking");
    setAuthError(null);
    try {
      const session = await getAuthSession();
      setAuthEnabled(session.enabled);
      setAuthState(session.authenticated ? "open" : "signed_out");
      if (session.authenticated) void loadBackendData();
    } catch (caught) {
      setAuthError(caught instanceof Error ? caught.message : "Could not reach FinAgent.");
      setAuthState("error");
    }
  }, [loadBackendData]);

  useEffect(() => { void checkAuth(); }, [checkAuth]);
  useEffect(() => {
    const expired = () => {
      setAuthState("signed_out");
      setTurns([]);
      setDocuments([]);
      setCompanies([]);
      setActiveConversationId(null);
    };
    window.addEventListener("finagent:session-expired", expired);
    return () => window.removeEventListener("finagent:session-expired", expired);
  }, []);

  const handleSignOut = useCallback(async () => {
    try {
      await signOut();
      setAuthState("signed_out");
      setTurns([]);
      setDocuments([]);
      setCompanies([]);
      setActiveConversationId(null);
    } catch (caught) {
      setAuthError(caught instanceof Error ? caught.message : "Could not sign out safely.");
    }
  }, []);

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: "instant" });
  }, [location.pathname]);

  const handleSourcesReceived = useCallback((sources: AnswerSource[]) => {
    setDocuments((current) => mergeDocuments(current, sources));
  }, []);

  const shell = useMemo(
    () => ({ backendStatus }),
    [backendStatus],
  );

  if (authState === "checking") {
    return <div role="status" className="grid min-h-screen place-items-center bg-ink-950 text-sm text-white">Checking private workspace…</div>;
  }
  if (authState !== "open") {
    return <LoginGate connectionError={authState === "error" ? authError : null}
      onRetry={() => void checkAuth()} onSignedIn={() => {
        setAuthState("open");
        void loadBackendData();
      }} />;
  }

  return (
    <AppShell backendStatus={shell.backendStatus} onSignOut={authEnabled ? () => void handleSignOut() : undefined}>
      <Routes>
        <Route
          path="/"
          element={
            <DashboardPage
              companies={companies}
              documents={documents}
              backendStatus={backendStatus}
              loading={companiesLoading}
            />
          }
        />
        <Route
          path="/assistant"
          element={
            <AssistantPage
              turns={turns}
              onTurnsChange={setTurns}
              activeConversationId={activeConversationId}
              onActiveConversationChange={setActiveConversationId}
              onSourcesReceived={handleSourcesReceived}
            />
          }
        />
        <Route
          path="/companies"
          element={
            <CompaniesPage
              companies={companies}
              loading={companiesLoading}
              error={companiesError}
              onRetry={() => void loadBackendData()}
            />
          }
        />
        <Route
          path="/documents"
          element={<DocumentsPage documents={documents} companies={companies} />}
        />
        <Route path="/analysis" element={<AnalysisPage />} />
        <Route path="/reports" element={<ReportsPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </AppShell>
  );
}
