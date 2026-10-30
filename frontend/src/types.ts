export interface HealthResponse {
  status: string;
}

export interface CompanySummary {
  id: string;
  name: string;
  industry: string;
}

export interface Company extends CompanySummary {
  headquarters: string;
  description: string;
}

export interface YearCoverage {
  fiscal_year: number;
  document_ids: string[];
  indexed_document_count: number;
  verified_fact_count: number;
  validated_knowledge_fact_count: number;
  cached_statement_types: string[];
  readiness: "validated_knowledge" | "validated_facts" | "statement_data" | "indexed_only" | "no_indexed_report";
}

export interface CompanyCatalogEntry {
  company_id: string;
  name: string;
  industry: string | null;
  headquarters: string | null;
  description: string | null;
  has_profile: boolean;
  years: YearCoverage[];
}

export interface AnswerSource {
  source_id: string;
  chunk_id: string;
  company: string;
  reporting_year: number;
  document_type: string;
  source_filename: string;
  page_numbers: number[];
  section_path: string[];
  content_type: string;
  similarity_score: number;
  document_title?: string | null;
  statement_type?: string | null;
  evidence_text?: string | null;
}

export interface ToolTrace {
  tool_name: string;
  argument_summary: Record<string, string | number | boolean>;
  duration_ms: number;
  status: "success" | "error" | "rejected";
  executed: boolean;
  error_code?: string | null;
  result_metadata: Record<string, string | number | boolean>;
}

export interface AskResponse {
  answer: string;
  sources: AnswerSource[];
  tool_trace?: ToolTrace[] | null;
  conversation_id?: string;
  report_job?: FinancialReportJob | null;
  model_used?: string | null;
  reasoning_effort_used?: string | null;
}

export interface ModelCatalog {
  models: { id: string; label: string; verified: boolean; reasoning_efforts: string[] }[];
  default_model: string;
  report_model: string | null;
  report_reasoning_effort: string | null;
  verification_available: boolean;
}

export interface ConversationSummary {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  message_count: number;
  model?: string | null;
  reasoning_effort?: string | null;
}

export interface ConversationMessage {
  id: string;
  sequence: number;
  role: "user" | "assistant";
  content: string;
  created_at: string;
  sources: AnswerSource[];
  tool_trace?: ToolTrace[] | null;
  report_job?: FinancialReportJob | null;
  model_used?: string | null;
  reasoning_effort_used?: string | null;
}

export interface ConversationDetail extends ConversationSummary {
  messages: ConversationMessage[];
}

export interface ConversationTurn {
  id: string;
  question: string;
  answer: string;
  sources: AnswerSource[];
  toolTrace?: ToolTrace[];
  reportJob?: FinancialReportJob;
  modelUsed?: string;
  reasoningEffortUsed?: string;
}

export interface DiscoveredDocument {
  key: string;
  company: string;
  reportingYear: number;
  documentType: string;
  sourceFilename: string;
  pageNumbers: number[];
  sourceCount: number;
}

export type DocumentStatus =
  | "queued"
  | "ingesting"
  | "chunking"
  | "indexing"
  | "extracting"
  | "completed"
  | "failed";

export interface DocumentJob {
  document_id: string;
  original_filename: string;
  source_filename?: string | null;
  company: string;
  reporting_year: number;
  document_type: string;
  status: DocumentStatus;
  attempt_count: number;
  max_attempts: number;
  created_at: string;
  updated_at: string;
  error_code: string | null;
  error_message: string | null;
  page_count: number | null;
  chunk_count: number | null;
  verified_fact_count: number | null;
  review_required_fact_count: number | null;
}

export interface DocumentUploadResponse {
  document: DocumentJob;
  duplicate: boolean;
}

export type AnalysisMeasure =
  | "revenue"
  | "operating_profit"
  | "net_income"
  | "total_assets"
  | "total_equity"
  | "equity_attributable_to_owners"
  | "revenue_growth"
  | "operating_margin"
  | "net_margin"
  | "current_assets"
  | "current_liabilities"
  | "operating_cash_flow"
  | "current_ratio"
  | "operating_cash_flow_margin";

export type DataStatus =
  | "available"
  | "missing"
  | "ambiguous"
  | "invalid"
  | "not_comparable";

export interface AnalysisCompanyOption {
  company_id: string;
  name: string;
  fiscal_years: number[];
}

export interface AnalysisMetricOption {
  key: AnalysisMeasure;
  label: string;
  kind: "fact" | "calculated";
  unit: "currency" | "percent" | "ratio";
}

export interface AnalysisOptionsResponse {
  companies: AnalysisCompanyOption[];
  metrics: AnalysisMetricOption[];
  accounting_bases: string[];
  consolidation_scopes: string[];
}

export interface AnalysisRequest {
  company_ids: string[];
  fiscal_years: number[];
  metrics?: AnalysisMeasure[];
  accounting_basis?: string;
  consolidation_scope?: string;
}

export interface FiscalPeriod {
  fiscal_year: number;
  start_date: string;
  end_date: string;
  period_type: "duration" | "instant";
}

export interface FinancialObservation {
  observation_id: string;
  company_id: string;
  company: string;
  fiscal_year: number;
  concept:
    | "revenue"
    | "operating_profit"
    | "net_income"
    | "total_assets"
    | "total_equity"
    | "equity_attributable_to_owners"
    | "current_assets"
    | "current_liabilities"
    | "operating_cash_flow";
  label: string;
  status: DataStatus;
  value: string | null;
  normalized_value: string | null;
  currency: string | null;
  scale: "unit" | "thousand" | "million" | "billion" | null;
  accounting_basis: string;
  consolidation_scope: string;
  attribution_scope: string;
  fiscal_period: FiscalPeriod | null;
  fact_id: string | null;
  verification_status: string | null;
  source_ids: string[];
  issues: string[];
}

export interface CalculatedMetric {
  metric_id: string;
  company_id: string;
  company: string;
  fiscal_year: number;
  metric_name: "revenue_growth" | "operating_margin" | "net_margin" | "current_ratio" | "operating_cash_flow_margin";
  label: string;
  accounting_basis: string;
  consolidation_scope: string;
  status: DataStatus;
  value: string | null;
  unit: string;
  formula: string;
  formula_version: string;
  input_fact_ids: string[];
  source_ids: string[];
  issues: string[];
}

export interface AnalysisComparison {
  comparison_id: string;
  comparison_type: "cross_company";
  measure: AnalysisMeasure;
  fiscal_year: number;
  status: DataStatus;
  member_ids: string[];
  issues: string[];
}

export interface AnalysisSource {
  source_id: string;
  chunk_id: string;
  source_filename: string;
  page_numbers: number[];
  section_path: string[];
  evidence_text: string | null;
}

export interface AnalysisWarning {
  code: string;
  message: string;
  company_id: string | null;
  fiscal_year: number | null;
  measure: AnalysisMeasure | null;
}

export interface AnalysisResponse {
  status: "complete" | "partial" | "unavailable";
  selection: {
    company_ids: string[];
    fiscal_years: number[];
    metrics: AnalysisMeasure[];
    accounting_basis: string;
    consolidation_scope: string;
  };
  observations: FinancialObservation[];
  calculated_metrics: CalculatedMetric[];
  comparisons: AnalysisComparison[];
  sources: AnalysisSource[];
  warnings: AnalysisWarning[];
}

export interface AnalysisResolutionAttempt {
  company_id: string;
  fiscal_year: number;
  concepts: string[];
  outcome: string;
  issues: string[];
  candidates_requiring_review: Array<Record<string, unknown>>;
  missing_concepts: string[];
  review_required_concepts: string[];
}

export interface AnalysisResolutionResponse {
  analysis: AnalysisResponse;
  extraction_triggered: boolean;
  attempts: AnalysisResolutionAttempt[];
}

export type AnalysisRunStatus =
  | "queued"
  | "extracting"
  | "mapping"
  | "calculating"
  | "completed"
    | "partial"
  | "failed";

export interface AnalysisRun {
  run_id: string;
  status: AnalysisRunStatus;
  request: AnalysisRequest;
  attempt_count: number;
  max_attempts: number;
  cache_hit: boolean;
  created_at: string;
  updated_at: string;
  result: AnalysisResponse | null;
  error_code: string | null;
  error_message: string | null;
}

export type FinancialReportType = "single_company" | "company_comparison";

export interface FinancialReportRequest {
  report_type: FinancialReportType;
  company_ids: string[];
  fiscal_years: number[];
  focus_areas?: ("profitability" | "cash_flow" | "liquidity" | "growth")[];
  analytical_brief?: string;
  model?: string;
  reasoning_effort?: string;
}

export interface FinancialReportJob {
  report_id: string;
  request: FinancialReportRequest;
  status: "queued" | "preparing" | "commentary" | "rendering" | "completed" | "failed";
  attempt_count: number;
  max_attempts: number;
  created_at: string;
  updated_at: string;
  commentary_source: string | null;
  commentary_attempted?: boolean | null;
  commentary_accepted?: boolean | null;
  commentary_fallback_reason?: string | null;
  report_mode?: "gpt_directed" | "editorial_fallback" | null;
  error_code: string | null;
  error_message: string | null;
  download_url: string | null;
  model_requested?: string | null;
  model_used?: string | null;
  reasoning_effort_requested?: string | null;
  reasoning_effort_used?: string | null;
}
export interface StatementView {
  statement_id: string;
  company: string;
  reporting_year: number;
  source_filename: string;
  statement_type: string;
  statement_title: string;
  accounting_basis: string;
  consolidation_scope: string;
  validation_status: string;
  validation_issues: string[];
  default_currency: string | null;
  default_scale: string | null;
  coverage: { extracted_numeric_rows: number; candidate_numeric_rows: number; omitted_rows: string[] };
  evidence_spans: {
    evidence_span_id: string; page_start: number; page_end: number;
    exact_text: string; chunk_id: string | null;
  }[];
  measures: {
    reported_measure_id: string; original_label: string; row_order: number;
    presentation: string; attribution: string; unit_label: string | null;
    validation_status: string; validation_issues: string[];
    values: {
      fiscal_year: number; column_index: number; parsed_decimal: string | null;
      currency: string | null; scale: string | null; validation_status: string;
      validation_issues: string[]; evidence_span_id: string;
    }[];
  }[];
}

