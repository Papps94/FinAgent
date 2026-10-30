import { useCallback, useEffect, useMemo, useState } from "react";
import { Navigate, Route, Routes, useLocation } from "react-router-dom";

import { getCompanyCatalog, getHealth } from "./api";
import { AppShell } from "./components/AppShell";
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

  useEffect(() => {
    void loadBackendData();
  }, [loadBackendData]);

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

  return (
    <AppShell backendStatus={shell.backendStatus}>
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
