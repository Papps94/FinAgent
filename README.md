# FinAgent

**AI-powered financial research, analysis & reporting**

FinAgent is a full-stack financial intelligence application that combines document retrieval, LLM tool use, validated financial calculations, and PDF reporting. It is designed to help explore company financial statements while keeping numerical claims traceable to their sources.

**Stack:** Python · FastAPI · React · TypeScript · OpenAI Responses API · Qdrant · SQLite · ReportLab

> **Project status:** Private development project. The application has been exercised locally; it is **not a publicly deployed service**. See [project status and verification](PROJECT_STATUS.md) for the precise test scope and limitations.

## Product preview

These captures use existing Airbus and Safran report data. Indexed reports,
validated figures, and unavailable measures remain clearly distinguished.

### Research workspace

The Overview shows document and financial-data coverage at a glance, with direct
paths into the next research step.

![FinAgent Overview showing report and validated-data coverage](artifacts/portfolio/overview.jpg)

### Financial analysis

Validated observations drive interactive trends and cross-company comparisons;
the underlying figures retain their source references.

![Financial Analysis revenue trends and Airbus–Safran comparison](artifacts/portfolio/analysis-charts.jpg)

### Source-grounded AI research

The Assistant investigates report-specific questions and links financial claims
to their cited evidence.

![AI Assistant explaining Safran's earnings reversal with source citations](artifacts/portfolio/ai-assistant.jpg)

### Downloadable research reports

An Airbus–Safran sample pairs the editorial cover with an interior page showing
a sourced financial bridge. Select either page to inspect it at full resolution.

<table>
  <tr>
    <td width="44%" align="center"><strong>Report cover</strong></td>
    <td width="56%" align="center"><strong>Analysis and visualization</strong></td>
  </tr>
  <tr>
    <td valign="top"><a href="artifacts/portfolio/sample-report-cover.png"><img src="artifacts/portfolio/sample-report-cover.png" alt="Airbus and Safran financial research report cover" width="440"></a></td>
    <td valign="top"><a href="artifacts/portfolio/sample-report-analysis.png"><img src="artifacts/portfolio/sample-report-analysis.png" alt="Report page with Safran net-income bridge and cited analysis" width="560"></a></td>
  </tr>
</table>

## What FinAgent does

- **Document intelligence:** uploads and processes financial-report PDFs, extracts page text, creates structure-aware chunks, embeds them and indexes them in Qdrant for semantic retrieval.
- **AI research assistant:** answers questions using an OpenAI tool-calling workflow, report search, validated financial tools, saved conversations and source references.
- **Financial analysis:** extracts and qualifies statement data, computes ratios with deterministic Python logic, and flags missing, conflicting or non-comparable figures instead of inventing values.
- **Comparative exploration:** presents company/year selections, KPIs, trends, peer comparisons and linked financial evidence.
- **Financial reports:** generates downloadable PDF reports using validated figures, source checks, background jobs and an editorial fallback when AI commentary is unavailable.
- **Private-user access:** includes session-based authentication, CSRF protection and protected document/report endpoints for a planned private deployment.

## How it works

```text
Financial PDF
    │
    ▼
Page extraction → structured chunks → OpenAI embeddings → Qdrant
    │                                                     │
    ▼                                                     ▼
Statement extraction → validation → financial facts     Semantic search
    │                                                     │
    ▼                                                     ▼
Deterministic financial metrics ← AI assistant / tool calling
    │                                                     │
    └──────────────────┬──────────────────────────────────┘
                       ▼
           Analysis UI · Evidence · PDF reports
```

The distinction matters: **the language model can guide research and draft commentary, but financial calculations use validated data and deterministic functions**. Unverified figures are not silently treated as facts.

## Engineering and verification

- **Backend:** 511 tests passed at the last recorded verification.
- **Frontend:** 63 tests passed; production build completed.
- **Browser checks:** an isolated local authenticated fixture covered the six main pages, key workflows and responsive navigation. Its paid AI calls were simulated, so this is **not** an end-to-end verification of live model accuracy.
- **Known limits:** no OCR for image-only PDFs; production HTTPS deployment, real-provider availability and restore procedures remain to be verified.

See [PROJECT_STATUS.md](PROJECT_STATUS.md) for exact test coverage, deployment prerequisites and known limitations.

## Technical documentation

The original detailed setup and implementation guide is preserved below, including configuration, API endpoints, ingestion, analysis, report generation and development commands.

---

# Technical guide

FinAgent is an evolving AI financial research and document analysis platform.
It currently includes a FastAPI backend, PDF page extraction, structure-aware
chunking, semantic chunk retrieval with OpenAI embeddings and Qdrant, and a
React financial-intelligence workspace.

## Tokenizer compatibility on managed Windows

FinAgent prefers `tiktoken` for document chunking. Its native extension is loaded
only when a document is actually chunked, so a Windows application-control policy
that blocks `_tiktoken.pyd` no longer prevents FastAPI from starting. If the native
extension cannot load, chunking uses a deterministic UTF-8 byte counter. That
counter is deliberately conservative: byte count is an upper bound for BPE token
count, so chunks may be smaller but cannot violate the configured token ceiling.
Existing `pages.jsonl`, `chunks.jsonl`, Qdrant points, and indexes are untouched.

The default `FINAGENT_TOKENIZER_BACKEND=auto` prefers `tiktoken` and falls back only
for `ImportError`/`OSError`. Set it to `tiktoken` to require exact native tokenization
and fail chunking explicitly, or `utf8_bytes` to choose the portable fallback. No
Windows security policy or system setting needs to be changed.
The `/ask` endpoint lets the model select report search or validated financial
tools, then returns an answer with structured source provenance when report
evidence was used.

## Private single-user web deployment preparation

Local development remains unchanged: authentication is off unless explicitly
enabled. For a private deployment set `FINAGENT_ENV=production`; this makes
authentication mandatory and fails startup if the password hash, session
secret, host allowlist, or secure-cookie setting is missing. Do not expose a
development-mode backend to the network. Never commit `.env` (it is Git-ignored).

1. Choose a unique password of at least 14 characters. Generate its salted
   scrypt hash locally with `.venv\Scripts\python.exe -m app.auth hash-password`
   (the command prompts without echoing the password). Put only the resulting
   hash in `FINAGENT_AUTH_PASSWORD_HASH`.
2. Generate an independent, random session secret of at least 32 characters
   with a password manager and set `FINAGENT_AUTH_SESSION_SECRET`. Set
   `FINAGENT_AUTH_ENABLED=true`, `FINAGENT_AUTH_SECURE_COOKIE=true`, and
   `FINAGENT_ALLOWED_HOSTS` to the exact public hostname. Keep the auth SQLite
   database under the private, persistent `data/state/` volume or set
   `FINAGENT_AUTH_DB` to another protected path.
3. Serve the React build and `/api` through one HTTPS origin. Terminate TLS at
   a trusted reverse proxy, forward only the expected hostname, and bind the
   FastAPI process to a private interface. Configure proxy headers only for
   that trusted proxy. Do not use wildcard CORS or expose port 8000 publicly.
   Back up the auth database with the rest of `data/state/` if preserving
   active sessions matters; losing it signs the user out without deleting
   financial data.

The backend stores only SHA-256 hashes of 256-bit random session tokens in
SQLite. Cookies are HttpOnly, SameSite=Lax, and Secure in production; sessions
expire after seven days or 12 hours idle and can be revoked by signing out.
Mutating requests require an in-memory CSRF token obtained after sign-in or
from `GET /auth/session`. The frontend sends that token automatically, never
stores it in local storage, and returns to sign-in when a session expires.
Login attempts are limited to five failures per client address per 15 minutes.
All API routes other than `/health`, `/auth/login`, and `/auth/session` require
the session, including OpenAPI docs, PDF source files, analysis results, chat
history, jobs, and report downloads. Sensitive responses are marked no-store.
These controls are for one private user, not multi-tenant authorization.

## Project structure

```text
app/
  chunking.py     Structure-aware financial-report chunking
  conversation_store.py SQLite chat sessions, completed exchanges, bounded context
  data.py         Hard-coded V1 company data
  document_models.py Typed upload and processing-status contracts
  document_processing.py Existing-pipeline orchestration and legacy registration
  document_store.py Durable SQLite job state and company/year fact locks
  document_worker.py Restart-safe bounded background worker
  embeddings.py   Embedding provider contract and OpenAI implementation
  fact_extraction.py Qdrant-to-structured-facts extraction and validation CLI
  fact_store.py   Versioned facts.jsonl persistence and cache validation
  financial_facts.py Typed facts, periods, units, scope, and provenance
  financial_metrics.py Deterministic Decimal-based financial metrics
  financial_tools.py Deterministic financial calculations
  indexing.py     Incremental chunks-to-Qdrant indexing CLI
  ingestion.py    PDF-to-page JSONL extraction
  llm.py          OpenAI general and grounded text generation
  model_catalog.py Account-verified chat model choices and safe default
  main.py         FastAPI application and routes
  models.py       JSON request and response models
  rag.py          Retrieval-to-generation orchestration
  report_tools.py Lazy report-search tool using semantic retrieval
  retrieval.py    Semantic Top-K retrieval CLI
  tool_registry.py Explicit OpenAI tool schema, validation, and dispatch
  vector_store.py Qdrant collection, payload, and search operations
tests/
  ...              API, ingestion, chunking, embedding, indexing, and retrieval tests
data/
  raw/<company>/<year>/       Existing and uploaded source PDFs
  processed/<company>/<year>/ Canonical facts and document artifacts
  state/                      Ignored local document-job catalog and staging
compose.yaml      Local Qdrant service (the FinAgent app is not containerized)
frontend/         React, TypeScript, Vite, and Tailwind CSS web application
```

## Requirements

- Python 3.10 or newer
- Node.js 20.19+ or 22.12+ (Node.js 24 LTS recommended)

## Install

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

On macOS or Linux, activate it with `source .venv/bin/activate` instead.

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Configure the LLM

Put your OpenAI API key in the `.env` file in the project root:

```env
OPENAI_API_KEY=your-api-key
OPENAI_MODEL=gpt-5.6-terra
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_FACT_EXTRACTION_MODEL=gpt-5.6-terra
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=finagent_chunks_openai_text_embedding_3_small_v1
```

The default model is `gpt-5.6-terra`. You can change `OPENAI_MODEL` without
changing the Python code. Never put a real API key in the source code or commit
the `.env` file to version control.

The AI Assistant's model selector offers a curated set of documented
Responses/function-calling models, gated by the account's read-only OpenAI
Models API. It includes the available GPT-6 family and recent GPT-5 models,
not just the original four. Availability is cached for ten minutes. If the
check fails, configured `OPENAI_MODEL` remains the fallback and unverified
choices are disabled. The adjacent reasoning selector offers Low, Medium,
High and Extra High (`xhigh`) only where supported by that model; GPT-5 Mini
does not offer Extra High. The model and effort are stored per conversation,
used for all Responses calls in its tool loop, and recorded with each answer.
Existing conversations with no stored effort retain the provider default until
a level is chosen. `GET /models` returns the account-filtered catalog.

`OPENAI_EMBEDDING_MODEL` is separate from the `/ask` model. V5 defaults to
`text-embedding-3-small` with 1,536 dimensions.

`OPENAI_FACT_EXTRACTION_MODEL` is optional and defaults to `OPENAI_MODEL`.

## Run

### Start the backend

From the project root, start FastAPI:

```bash
python -m uvicorn app.main:app --reload
```

The API is available at <http://127.0.0.1:8000>. Interactive API documentation
is available at <http://127.0.0.1:8000/docs>.

### Start the frontend

In a second PowerShell terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. During local development, Vite proxies `/api`
requests to `http://127.0.0.1:8000`, so no backend CORS change is required.

To target another backend, copy `frontend/.env.example` to `frontend/.env` and
set `VITE_API_BASE_URL` to the public API base URL. A separately hosted frontend
may also require an explicit CORS configuration in FastAPI; the local proxy is
the supported first-milestone setup.

Create a production build with:

```powershell
cd frontend
npm run build
```

The frontend currently provides:

- a responsive financial dashboard and navigation shell;
- an AI Assistant connected to the real `POST /ask` endpoint;
- answer loading, errors, inline citation links, and structured source cards;
- company profiles loaded from the real company endpoints;
- a Documents page with PDF upload, durable processing status, duplicate
  detection, explicit retry controls, and a separate session-citations view;
- a Financial Analysis page at `/analysis` with API-driven company/year
  selection, six KPI views, interactive trend and peer charts, a comparison
  table, warnings, and clickable report provenance.

The Financial Analysis page loads selectors through `GET /analysis/options`.
Its existing **Run analysis** action starts an asynchronous knowledge run,
polls its status, and renders deterministic results. Missing and non-comparable
values remain unavailable; the frontend never substitutes zero. No financial
extraction starts merely because a PDF was uploaded or the page was opened.

## Endpoints

- `GET /health` checks whether the API is running.
- `GET /companies` lists the sample companies.
- `GET /companies/{company_id}` returns a company by ID. Available IDs are
  `airbus` and `safran`.
- `POST /ask` generates an answer through the existing bounded tool loop.
- `POST /conversations`, `GET /conversations` create/list saved chats.
- `GET /conversations/{id}`, `PATCH /conversations/{id}`, and
  `DELETE /conversations/{id}` reopen, rename, and delete a chat.
- `POST /documents` stores a PDF and queues background processing.
- `GET /documents` lists persistent document-processing records.
- `GET /documents/{document_id}` returns current processing status.
- `POST /documents/{document_id}/retry` retries an eligible failed job.
- `GET /analysis/options` lists fact-backed companies, fiscal years, and the
  deterministic measures supported by the analysis API.
- `POST /analysis` returns facts, calculated metrics, cross-company
comparisons, warnings, and exact source provenance without calling an LLM.
- `POST /analysis/runs` queues on-demand statement extraction, semantic
  mapping, validation, and deterministic analysis.
- `GET /analysis/runs/{run_id}` returns safe processing state and the result.
- `POST /analysis/runs/{run_id}/retry` retries an eligible failed or partial run.

## Upload and process reports

Open <http://localhost:5173/documents> to upload a PDF with its company,
reporting year, and document type. The API streams the file to local storage,
calculates a SHA-256 identity, returns HTTP 202, and processes it outside the
request:

```text
PDF -> pages.jsonl -> chunks.jsonl -> OpenAI embeddings -> Qdrant
```

Upload processing deliberately stops after indexing. Financial statement
extraction is an explicit action from Financial Analysis. A completed document
job means **indexed for search**, not that its financial measures have been
validated. The Documents page links to Run Analysis, where eligible facts,
review requirements, and calculation warnings are shown. Legacy fact counts
on registered documents are snapshots, not full statement coverage. Identical PDFs return
their existing job instead of being processed twice. A PDF registered with
conflicting metadata is rejected.

Document job state is stored in the ignored local SQLite file configured by
`FINAGENT_JOB_DB`. Interrupted active jobs return to the queue when FastAPI
restarts. Failed jobs require an explicit retry and permit at most three
attempts.

Uploaded document artifacts use document-scoped paths under
`data/processed/<company>/<year>/documents/<document_id>/`; the existing three
canonical report directories and all CLI defaults remain unchanged. On startup,
FinAgent registers an existing report as completed only when its raw PDF,
pages, chunks, facts, filename, company, and year can all be validated without
reprocessing.

The upload limit defaults to 100 MiB and can be changed through
`FINAGENT_MAX_UPLOAD_BYTES`. Processing requires Qdrant plus the configured
OpenAI embedding and extraction credentials and can consume API credits.

Example:

```bash
curl http://127.0.0.1:8000/companies/airbus
```

Ask a question from PowerShell:

```powershell
$body = @{ question = "What is an operating margin?" } | ConvertTo-Json
Invoke-RestMethod `
    -Method Post `
    -Uri "http://127.0.0.1:8000/ask" `
    -ContentType "application/json" `
    -Body $body
```

`/ask` first lets the configured OpenAI model decide whether a tool is needed.
General questions can be answered without retrieval. Company- or report-specific factual questions can
use `search_reports`; only then does FinAgent create a query embedding and
search Qdrant. Search results are labeled `S1`, `S2`, and so on in both the tool
output and the API `sources` array. Document text is treated as untrusted
reference data. A real request uses your OpenAI account and may incur API
charges; report search adds an embedding request when selected.

### Saved AI Assistant conversations

The Assistant creates a conversation before its first question and sends its
`conversation_id` with each `/ask` request. The response includes that ID.
Completed user/assistant pairs, final sources, safe tool traces, and any queued
report-job reference are stored
in `data/state/conversations.sqlite3` (override with
`FINAGENT_CONVERSATION_DATABASE`). The directory is ignored by Git. Opening a
saved conversation reads SQLite only; it does not call OpenAI or Qdrant.
Each conversation stores its selected model; each saved assistant message stores
the model used for that response. Use `PATCH /conversations/{id}/model` to change
the model for subsequent turns. The server rejects unverified choices. The
existing `OPENAI_MODEL` is the default for new and legacy conversations, and
stateless `/ask` requests. A model that becomes unavailable is reported safely
without saving a failed answer; choose another available model and retry.
`POST /ask` without `conversation_id` retains the original stateless behavior
and response shape for existing clients.

Only the latest six completed exchanges, capped at 12,000 UTF-8 bytes overall
and 3,000 bytes per message, are sent as context to the model. Old answers and
citations are conversational context, never current financial evidence; the
agent must call its existing tools again for report-specific claims. Failed
requests are not appended. Concurrent writes to one chat are rejected with
HTTP 409 so an out-of-order answer cannot corrupt its history. Deleting a chat
removes its messages. SQLite tables are created automatically on first startup;
no migration of existing `facts.jsonl` or Qdrant data is required. Existing
browser-only, unsaved chat turns cannot be recovered after an upgrade. Chat
sessions are local and currently share the same access boundary as the API;
deployments with multiple users need authentication before exposing history.

### AI resource and cost safeguards

FinAgent enforces server-owned limits; clients cannot raise them in a request.
`/ask` accepts up to `FINAGENT_CHAT_MAX_QUESTION_CHARS=12000` characters and
at most `FINAGENT_CHAT_MAX_CONCURRENT_REQUESTS=3` in-flight requests per
backend process. Oversized questions return HTTP 413; a busy assistant or an
exhausted AI budget returns HTTP 429 with a safe explanation. The Assistant
keeps a rejected draft editable. These limits do not change financial facts.

Each Responses API call has an explicit output ceiling, including reasoning
tokens: `FINAGENT_CHAT_MAX_OUTPUT_TOKENS=8000` or
`FINAGENT_REPORT_MAX_OUTPUT_TOKENS=16000`. A chat turn allows at most
`FINAGENT_CHAT_MAX_MODEL_CALLS=32` and 160,000 *observed* total tokens by
default (`FINAGENT_CHAT_MAX_TOTAL_TOKENS`). Report generation allows 48 calls
and 600,000 observed tokens by default (`FINAGENT_REPORT_MAX_MODEL_CALLS`,
`FINAGENT_REPORT_MAX_TOTAL_TOKENS`). Responses and OpenAI embedding usage are checked before the next
call; missing usage is not treated as zero-cost billing, and the per-call
ceiling plus bounded call count still apply. The chat tool ceiling is 8
(`FINAGENT_CHAT_MAX_TOOL_EXECUTIONS`); deep research defaults to 14
(`FINAGENT_DEEP_MAX_TOOL_EXECUTIONS`). The existing tool-output limits remain.
These are ceilings, not spending guarantees: a call already made can consume
tokens before usage is reported. See the [official OpenAI token-counting
guidance](https://developers.openai.com/api/docs/guides/token-counting#understand-output-token-counts)
for how output limits include non-visible tokens.

The existing Financial Analysis extraction/mapping worker and explicit
`/analysis/resolve` path use separate, generous structured-response limits:
`FINAGENT_ANALYSIS_MAX_MODEL_CALLS=60`,
`FINAGENT_ANALYSIS_MAX_OUTPUT_TOKENS=16000`, and
`FINAGENT_ANALYSIS_MAX_TOTAL_TOKENS=600000`. If a background run reaches its
budget, it fails safely and can be retried; existing verified knowledge is
not changed by a limit error. Embedding calls in these workflows share their
request's call and observed-token budget. Standalone indexing CLIs do not have
an HTTP request budget; provider-level project spending limits remain advisable.

The report queue accepts 20 active jobs by default
(`FINAGENT_REPORT_MAX_ACTIVE_JOBS`). Equivalent queued or in-progress requests
with the same effective model and effort reuse one durable report ID, even if
submitted concurrently from chat and Reports. A completed report is not
silently reused: submitting again generates a new artifact. The report worker
already runs one job at a time per backend process. For multi-process or
multi-host deployments, the chat concurrency gate is per process; use a
single backend worker or add a shared admission controller before exposing
the service at scale. Configure thresholds in `.env` and restart FastAPI.

To rehearse private sign-in locally, set `FINAGENT_AUTH_ENABLED=true`,
`FINAGENT_AUTH_SECURE_COOKIE=false`, a valid password hash and session secret,
and `FINAGENT_ALLOWED_HOSTS=127.0.0.1,localhost`. Leave
`FINAGENT_ENV=development`, restart FastAPI, then open the Vite frontend; its
same-origin `/api` proxy carries the session cookie. Do not reuse the local
insecure-cookie setting in production.

### Reversible agent tool-selection experiment

`FINAGENT_AGENT_TOOL_MODE=baseline` is the default. It offers six GPT-callable
tools: `search_reports`, `analyze_financials`,
`get_validated_measures`, `explore_financial_statements`, and
`calculate_financial_ratio`, plus `generate_financial_report`. Set it to
`specialized` to offer the five
specialized tools, excluding `analyze_financials`. The exact duplicate
`compare_financials` and the legacy two-input `calculate_roe` are not offered
to GPT in either mode. Their underlying Python services remain intact. Report-derived
ROE uses `calculate_financial_ratio` and validated, compatible financial facts.
An invalid mode fails closed; no
financial formulas, validated data, `/ask` contract, or conversation storage
change when switching modes. Restart the backend after editing `.env`.

Run the repeatable, **offline** capability probe against existing cached
Airbus, Safran, and VINCI financial knowledge (no OpenAI, embeddings, or
Qdrant calls):

```powershell
.venv\Scripts\python.exe -m experiments.tool_selection.evaluate
```

It saves `data/experiments/tool_selection/results_v1.json`, covering a single
company, cross-company and multi-year comparisons, a ratio, statement rows,
and an unverified fact. Its scripted tool plans use the same questions in both
modes and score structured result completeness, deterministic calculation
agreement, source metadata, call counts, and local execution time. The baseline
Analysis result is the **deterministic reference, not independent ground
truth**. This probe does not evaluate GPT tool selection or prose accuracy.

An optional real-model run is deliberately separate and can incur OpenAI
generation and query-embedding charges if the model selects report search:

```powershell
.venv\Scripts\python.exe -m experiments.tool_selection.evaluate --live --confirm-paid --output data/experiments/tool_selection/live_v1.json
```

Live results record answers, actual tool traces, sources, wall-clock latency,
and citation-ID validity. Reviewers must manually assess answer completeness,
numeric accuracy, semantic citation support, and comparability; the script
does not present automatic text matching as factual verification. The live
command is **not** run by automated tests.

## Deterministic financial analysis API

### Downloadable Financial Reports

Open **Financial Reports** in the React sidebar. Select one company or a
multi-company comparison, choose one or more fiscal years, then click **Generate
Report**. The page polls a dedicated background job and offers a PDF download
when it completes. It does not create an AI Assistant conversation.
You can also request a PDF in **AI Assistant**, for example, “Generate a
financial report comparing Airbus and Safran for 2024–2025. Focus on
profitability and cash flow.” The assistant calls the same report manager;
`/ask` returns an optional structured `report_job` alongside its usual answer,
sources, and tool trace. A chat card polls the existing report status endpoint,
shows commentary provenance or a safe failure, supports retry, and downloads
the completed PDF. Reopening the conversation restores its job card without
rerunning the model. Follow-up report requests use recent conversation text to
resolve the selection, but chat history is never authoritative financial data.
If the company or fiscal year cannot be determined, the tool asks for
clarification rather than guessing. The optional `focus_areas` selection
prioritizes report commentary and appears on the cover; all figures still come
from the same validated Analysis pipeline.

The backend uses cached validated SQLite statement mappings and the existing
deterministic Analysis service. It does **not** extract, re-map, embed, or index
documents during report generation. Existing verified v4 facts may be used only
through the same conservative compatibility bridge, with an explicit fallback
warning. Missing, ambiguous, and non-comparable values remain unavailable.
For GPT-directed reports, the Assistant and report worker call the same bounded
Responses API tool loop in `app/llm.py`. The report worker scopes its research
to the selected companies and years, then asks GPT for a structured editorial
plan. GPT may choose research questions, section order, narrative, citations,
and compatible visualizations; Python checks the plan against validated data
and exact source passages before ReportLab renders it. The PDF omits the
Analysis API's technical diagnostic tables. A one-year growth figure is shown
only with its prior-year underlying revenue and evidence. Report preparation
reads that prior year through the cached Analysis service; reader-facing
comparisons remain limited to user-selected years. No extraction is run.
Detailed unavailable/comparability decisions remain in Financial Analysis.
The editorial plan uses a strict Responses JSON schema plus local safety
validation. If the model exceeds a local structural limit, FinAgent makes at
most one targeted plan-repair call, then checks the complete plan again against
the same numerical, source, and exact-quote rules. It never reruns document
research merely to repair formatting. Successful report audit metadata records
whether the plan was repaired or expanded; failed repairs retain a safe reason code and use
the existing editorial fallback. Raw model plans are not logged on failure.
The director reserves retrieved evidence space for every selected company and
provides an explicit catalog of permitted numerical claims and their source
IDs. A bounded editorial review pass can strengthen material coverage. Blocks
rejected by local source or number validation may receive one targeted repair
pass; neither repair nor expansion bypasses the same checks.

PDF rendering remains server-side ReportLab, with reusable editorial flowables
and validated visual specifications. We evaluated HTML/CSS
printing with Playwright: it would require a browser binary and an additional
runtime in this Windows deployment while still requiring careful page-break
engineering. The existing ReportLab stack already supports vector charts,
repeating table headers, page frames, and bounded jobs without new runtime
dependencies. The renderer can later be invoked by another workflow without
changing report generation or financial data preparation.

GPT-directed research and editorial planning are optional when OpenAI is
configured; otherwise the existing deterministic editorial report is used.
`OPENAI_MODEL` remains the default chat model. Set `OPENAI_REPORT_MODEL` only if
reports should use a different Responses API model; when unset, a report queued
from chat inherits that conversation's selected model and reasoning effort,
while reports created from the Financial Reports page inherit `OPENAI_MODEL`.
The Reports page also accepts an analytical brief and a per-job account-verified
model and supported reasoning effort. That explicit selection takes precedence
for the UI job; chat-created reports retain the existing override behavior.
`OPENAI_REPORT_REASONING_EFFORT` optionally overrides commentary effort. An
unsupported effort/model configuration is rejected safely; otherwise an
incompatible inherited chat effort falls back to the report model's Medium
level. Report job metadata records both requested settings and, when OpenAI
was attempted, the model and effort actually used. Both paths default to the
existing `gpt-5.6-terra` model configuration.
The report model must be available to the configured OpenAI account. An
unavailable model causes the safe deterministic commentary fallback without
changing chat behavior.
GPT-directed research uses the existing financial tools and Qdrant search
through the same tool loop as chat. A bounded targeted follow-up can investigate
a material divergence. It never reindexes or extracts PDFs. Document-specific
causal statements require an exact contiguous excerpt from a cited retrieved
passage. The server checks numeric claims against validated Analysis values,
source IDs, and cited excerpts; unsupported plan blocks are omitted or cause
safe fallback. The PDF's figures and charts always come from validated Analysis
results. If Qdrant or OpenAI is unavailable, the deterministic factual report
remains complete. An exact excerpt establishes provenance, not independent proof
that the model's interpretation is financially correct. The report job response
includes `report_mode` (`gpt_directed` or `editorial_fallback`), `commentary_source`,
`commentary_attempted`, `commentary_accepted`, and a safe
`commentary_fallback_reason` code when fallback occurs. Older completed jobs
retain their original source label and have null values for the new fields.

The reader-facing PDF now uses a curated editorial layout: a research cover,
validated KPI cards, comparable margin trends, cash-flow columns, liquidity
reference charts, evidence-backed interpretation,
conclusions, and a compact source map. Raw diagnostic comparison and status
tables remain in Financial Analysis and the existing `/analysis` response,
not the PDF. Reusable ReportLab flowables paginate dynamically for different
company/year selections; no browser runtime is needed.

The report API also serves chat-generated jobs, while remaining independently
usable from the Financial Reports page:

```text
POST /reports                    queue a report (202)
GET  /reports/{report_id}        poll stage and retry availability
POST /reports/{report_id}/retry  retry a failed job (202)
GET  /reports/{report_id}/download  download the completed PDF
```

For example, from PowerShell:

```powershell
$body = @{ report_type = "single_company"; company_ids = @("airbus"); fiscal_years = @(2025) } | ConvertTo-Json
$job = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/reports" -ContentType "application/json" -Body $body
Invoke-RestMethod "http://127.0.0.1:8000/reports/$($job.report_id)"
# Once status is completed:
Invoke-WebRequest "http://127.0.0.1:8000/reports/$($job.report_id)/download" -OutFile "finagent-report.pdf"

# Airbus and Safran, FY2024-FY2025:
$body = @{ report_type = "company_comparison"; company_ids = @("airbus", "safran"); fiscal_years = @(2024, 2025) } | ConvertTo-Json
$job = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/reports" -ContentType "application/json" -Body $body
Invoke-RestMethod "http://127.0.0.1:8000/reports/$($job.report_id)"
# Once status is completed:
Invoke-WebRequest "http://127.0.0.1:8000/reports/$($job.report_id)/download" -OutFile "finagent-comparison.pdf"
```

Jobs live in `data/state/report_jobs.sqlite3`; uniquely named PDFs live in
`data/reports/`. Both paths are ignored by Git. `FINAGENT_REPORT_JOB_DB` and
`FINAGENT_REPORT_DIR` can override them. Interrupted jobs return to the bounded
queue on restart, up to three attempts; failed jobs can be retried explicitly.
The worker processes one report at a time per backend process and accepts at
most 20 queued/in-progress jobs. Install dependencies from `requirements.txt`
before starting FastAPI; PDF rendering requires ReportLab. Existing backend
and frontend startup commands below remain unchanged.

`GET /analysis/options` reads the persisted `facts.jsonl` files and exposes the
currently available corpus. It does not hard-code financial values.

Submit an analysis request with:

```powershell
$body = @{
  company_ids = @("airbus", "safran")
  fiscal_years = @(2025)
  metrics = @(
    "revenue",
    "net_income",
    "total_assets",
    "total_equity",
    "revenue_growth",
    "net_margin"
  )
} | ConvertTo-Json

Invoke-RestMethod `
  -Method Post `
  -Uri "http://127.0.0.1:8000/analysis" `
  -ContentType "application/json" `
  -Body $body
```

Facts and calculated percentages are serialized as decimal strings so the API
does not introduce binary floating-point rounding. Missing, ambiguous, invalid,
and non-comparable results have a null value plus structured status, issues, and
warnings. Source labels reconnect each observation or metric to the retained
chunk, filename, pages, section, and evidence quote. The analysis endpoint is
read-only and makes no OpenAI or Qdrant request.

The React page uses the asynchronous run endpoints instead. A run locates the
completed indexed reports, reuses cached SQLite statement inventories and
semantic mappings when their versioned identities still match, validates
compatible facts, and calls the same deterministic formulas as `POST
/analysis`. Run state is stored in `data/state/analysis_jobs.sqlite3` (or the
path configured by `FINAGENT_ANALYSIS_JOB_DB`). Knowledge facts are never
copied into or allowed to overwrite production `facts.jsonl`. If no compatible
knowledge fact is available, an existing verified v4 fact may be used with an
explicit warning; conflicting knowledge and v4 values are returned as
ambiguous instead of being silently selected.

If a statement extraction, mapping, qualification, or validation stage fails,
the run finishes as `partial` with a safe warning and any usable results still
visible. It is not reused as a completed cache entry. The user can explicitly
retry that run (up to the existing attempt limit). Historical completed runs
containing the old hidden-stage-failure warning are reclassified as partial;
healthy cached runs remain reusable.

Run Analysis now processes all three consolidated statement categories. The
six existing default measures are unchanged; current assets, current
liabilities, operating cash flow, current ratio (times), and operating cash
flow margin are opt-in selections. Current ratio requires matching year-end
balances; cash flow margin requires operating cash flow and revenue for the
same annual period. Only fully validated, source-backed mappings enter these
calculations. The SQLite knowledge store keeps every extracted reported row,
including comparative years and rows that are not mapped to a calculation.
Coverage warnings identify potentially omitted numeric rows for review.
Unverified or conflicting values remain unavailable; verified v4 fallback is
explicit and never overwrites the knowledge store or existing facts.

## Financial tool calling

The controlled OpenAI tool loop permits at most eight successive executions and
disables parallel tool calls. It offers the six tools listed above in baseline
mode, or five in specialized mode. A model-selected call is validated and
dispatched explicitly; its result is returned as `function_call_output` before
the next model response. Source IDs remain sequential across searches, and all
collected sources are returned by `/ask`. At the limit, FinAgent requests a
final answer with tool calling disabled. If evidence is insufficient, the model
is instructed to say so.

The simple Python `calculate_roe(net_income, equity)` function is retained for
internal use and tests, but is not GPT-callable. For report-derived ROE, the
agent must use the validated `calculate_financial_ratio` tool, which applies the
existing compatible-fact and deterministic formula safeguards.

## Run Qdrant locally

Docker is used only to run Qdrant; FinAgent itself remains a normal local Python
application.

```powershell
docker compose up -d qdrant
Invoke-RestMethod http://localhost:6333/healthz
```

Qdrant data is retained in the named Docker volume
`finagent_qdrant_storage`. Stop the service with `docker compose stop qdrant`.

## Prepare financial reports

Each report uses the same company/year directory convention. Ingestion and
chunking take explicit paths and metadata, so they can process additional
companies without application-specific code:

```powershell
python -m app.ingestion `
  data/raw/airbus/2024/<report.pdf> `
  data/processed/airbus/2024/pages.jsonl `
  --company Airbus `
  --reporting-year 2024 `
  --document-type "FY financial report"

python -m app.chunking `
  data/processed/airbus/2024/pages.jsonl `
  data/processed/airbus/2024/chunks.jsonl
```

Source PDFs must be supplied separately; FinAgent does not download reports.

## Build or update the vector index

The canonical input is `data/processed/airbus/2025/chunks.jsonl`:

```powershell
python -m app.indexing
```

The no-argument command remains the Airbus 2025 workflow. To index multiple
canonical chunk files into the same compatible Qdrant collection, list them
explicitly:

```powershell
python -m app.indexing `
  data/processed/airbus/2025/chunks.jsonl `
  data/processed/airbus/2024/chunks.jsonl `
  data/processed/safran/2025/chunks.jsonl
```

This command sends only new or changed chunk text to the OpenAI Embeddings API,
so it can consume API credits. It uses deterministic point IDs, updates changed
metadata without re-embedding unchanged text, and removes stale points only for
documents included in the successfully processed input. Use `--keep-stale` to
disable stale-point removal.

Re-running the command with unchanged input reports reused chunks and makes no
embedding request. If the configured model, vector dimensions, or embedding
input version is incompatible with the existing collection, indexing stops; it
never deletes or recreates that collection automatically. Use a new
`QDRANT_COLLECTION` name when intentionally creating a different embedding
space.

## Retrieve source chunks

Once indexing has been run, retrieve the five most similar chunks:

```powershell
python -m app.retrieval "What was Airbus revenue in 2025?"
```

Optional exact metadata filters are available:

```powershell
python -m app.retrieval "What was revenue?" --top-k 3 --company Airbus --year 2025 --document-type "FY financial report"
```

Each query creates one OpenAI query embedding and may consume a small amount of
API credit. Results include the similarity score, chunk ID, company, year,
document type, source filename, pages, section path, content type, source spans,
and original chunk text. This CLI remains retrieval-only; answer generation is
performed by `POST /ask`.

## Extract source-grounded financial facts

After the relevant reports have been indexed, extract Airbus 2025 facts with:

```powershell
python -m app.fact_extraction --company Airbus --year 2025
```

The command retrieves targeted report chunks from Qdrant and asks the configured
OpenAI model for structured candidates for revenue, net income attributable to
owners, total assets, and total equity. FinAgent then independently checks the
quoted evidence, numeric value, period, currency, scale, accounting basis,
consolidation scope, and attribution before marking a fact as verified.

Output is written to `data/processed/airbus/2025/facts.jsonl`. The same command
supports the other indexed corpora:

```powershell
python -m app.fact_extraction --company Airbus --year 2024
python -m app.fact_extraction --company Safran --year 2025
```

Uncertain, conflicting, or insufficiently supported candidates are retained with
`review_required`, `rejected`, or `missing` status rather than silently becoming
usable financial facts. Each record keeps exact chunk, filename, page, section,
and evidence-quote provenance.

The fact cache is reused only when the retrieved source content, extraction-rule
version, provider, and extraction model still match. Use `--force` to deliberately
rerun extraction. This CLI makes query-embedding and generation requests and may
consume API credits; it does not alter the Qdrant index or the `/ask` endpoint.

## Build the document-driven statement inventory

The independent financial knowledge pipeline inventories the rows actually
reported in consolidated income, balance-sheet, and cash-flow statements,
including comparative-year columns. It does not map them to the fixed
`FinancialConcept` enum and does not modify production `facts.jsonl` files or
Qdrant points. Qdrant locates the statement; exact evidence is then rebuilt from
canonical `pages.jsonl` and `chunks.jsonl` files.

For Airbus 2025:

```powershell
python -m app.statement_extraction extract `
  --company Airbus --year 2025 `
  --pdf data/raw/airbus/2025/airbus_fy_2025_financial_statements.pdf `
  --pages data/processed/airbus/2025/pages.jsonl `
  --chunks data/processed/airbus/2025/chunks.jsonl
```

For Safran 2025:

```powershell
python -m app.statement_extraction extract `
  --company Safran --year 2025 `
  --pdf data/raw/safran/2025/safran_2025_universal_registration_document.pdf `
  --pages data/processed/safran/2025/pages.jsonl `
  --chunks data/processed/safran/2025/chunks.jsonl
```

The upload-managed VINCI artifacts can be passed in the same way with their
PDF, pages, and chunks paths. The default independent database is
`data/state/financial_knowledge.sqlite3` and can be changed with `--database`.
These existing commands still default to the income statement. To extract a
different statement explicitly, add `--statement-type
consolidated_balance_sheet` or `--statement-type
consolidated_cash_flow_statement`; the concept-mapping and accounting-basis
CLI commands accept the same selector, also defaulting to income. The Run
Analysis workflow handles all three statement types automatically after the
user clicks Run Analysis.

The command performs one query-embedding request and, on a cache miss, one
structured OpenAI extraction request. Its cache key includes the canonical
artifact hashes, provider, model, prompt version, and schema version. An
unchanged successful run is returned from SQLite without contacting Qdrant or
OpenAI.

Inspect the persisted inventories without external calls:

```powershell
python -m app.statement_extraction inventory
python -m app.statement_extraction inventory --company Airbus --year 2025
```

Each inventory includes original labels, comparative values, source column
order, units, accounting characteristics, exact evidence spans, relationships,
validation issues, and numeric-row extraction coverage. Concept mapping and use
by the calculation engine are intentionally not part of this stage.

## Map reported measures to accounting concepts

The Milestone 3 mapper reads the independent SQLite statement inventory and
asks the configured OpenAI model to compare every reported row with a versioned,
issuer-neutral accounting concept catalog. The catalog describes accounting
meaning and contains no company names or label-matching rules. Python then
checks statement identity, exact evidence IDs, source-measure validation, unit
kind, presentation, and attribution before accepting a mapping.

Map the latest completed inventories with:

```powershell
python -m app.concept_mapping map --company Airbus --year 2025
python -m app.concept_mapping map --company Safran --year 2025
python -m app.concept_mapping map --company Vinci --year 2025
```

Inspect persisted mapping runs without external calls:

```powershell
python -m app.concept_mapping inventory
python -m app.concept_mapping inventory --company Vinci --year 2025
```

Mapping cache keys include the statement identity and source hash, catalog
version and hash, model, prompt version, and mapping schema version. Repeating
an unchanged successful command does not call OpenAI again. Ambiguous,
insufficiently supported, incompatible, or unvalidated source measures remain
review-required or rejected. The mappings are not consumed by the production
fact repository, calculation engine, APIs, or frontend in this milestone.

## Compare mapped knowledge with production calculations

Milestone 4 adds a shadow-only compatibility layer. It converts only mappings
that are validated as semantically equivalent and whose source statement,
values, units, accounting basis, consolidation scope, and exact provenance are
also validated. Ambiguous, unverified, unsupported, or conflicting candidates
remain unavailable to calculations.

If the extracted statement itself does not contain its accounting-policy note,
qualify the basis from another canonical document for the same company and
reporting year. The deterministic qualifier accepts only an explicit
whole-statement declaration such as financial statements "prepared in
accordance with International Financial Reporting Standards". References to an
individual standard such as IFRS 2 are insufficient. Qualifications are
versioned and append-only; they do not overwrite the original statement
inventory or semantic mappings.

```powershell
python -m app.accounting_basis qualify `
  --company Safran --year 2025 `
  --pdf data/raw/safran/2025/safran_2025_universal_registration_document.pdf `
  --pages data/processed/safran/2025/pages.jsonl `
  --chunks data/processed/safran/2025/chunks.jsonl

python -m app.accounting_basis qualify `
  --company Vinci --year 2025 `
  --pdf data/financial_knowledge_sources/vinci/2025/accounting_basis/vinci-consolidated-financial-statements-at-31-december-2025-en.pdf `
  --pages data/financial_knowledge_sources/vinci/2025/accounting_basis/pages.jsonl `
  --chunks data/financial_knowledge_sources/vinci/2025/accounting_basis/chunks.jsonl
```

Run the read-only comparison with:

```powershell
python -m app.knowledge_shadow --output data/state/financial_knowledge_shadow_report.json
```

The report compares compatible knowledge-store inputs and the resulting
revenue growth, operating margin, and net margin with production v4 for
Airbus, Safran, and VINCI. It uses the existing deterministic metric functions
without changing formulas. The command does not write to `facts.jsonl`, the
knowledge database, Qdrant, APIs, or frontend. Candidate values excluded from
calculation remain visible in the report with their exclusion reasons.

## Test

Run the test suite from the project root:

```bash
python -m pytest
```

The automated tests use mocked OpenAI clients, fake embedding providers, and
in-memory Qdrant. They never contact OpenAI or require the local Qdrant service.
# Milestone 7 — Financial Analysis dashboard

Financial Analysis retains the existing **Run Analysis** asynchronous workflow and
six default measures. Choose additional measures explicitly before running.

- **Overview:** latest-year KPIs, trends, cross-company comparisons and a snapshot
  of availability. Changed selectors are marked until a new analysis completes.
- **Financial statements:** browse income statements, balance sheets and cash flow
  statements by company/report year, including comparative columns in source order.
  Original labels, per-value units, coverage, validation notes and exact source
  passages are retained. Review-required values are withheld, not displayed as zero.
- **Ratios:** calculated results, formulas, availability and clickable source IDs.
- **Sources & validation:** evidence, unavailable inputs and fallback warnings.

`GET /analysis/statements?company_id=airbus&reporting_year=2025` reads the latest
completed inventory per document/statement type from the existing knowledge SQLite
database using SQLite read-only mode. It does not extract, map, calculate, migrate,
or write data. Missing inventories return an empty list. Multiple documents remain
separate rather than being silently merged. Statement inventories are the latest
stored snapshots, not immutable snapshots of a specific analysis run.

Statement row validation is not equivalent to calculation eligibility. Accounting
basis shown here is the originally extracted basis; later qualifications can enable
calculations without rewriting the historical statement inventory. Use the analysis
result and its warnings for calculation eligibility. No new metrics are inferred
in the browser. Existing backend/frontend startup commands below are unchanged.

## Deep financial research (Milestone 15)

When a chat question asks *why* a financial result changed or requests an
investigation/reconciliation, the existing shared OpenAI tool loop runs in a
bounded deep-research mode. Report generation uses the same loop. GPT may
inspect validated financial data, compare periods, explore reported statement
rows, test an exact arithmetic subtotal, and search report notes. It gets one
bounded opportunity to identify a remaining evidence gap before finalizing.
The PDF editor receives only source-bound results; Python still validates every
numeric claim and causal quote before rendering.

`compare_financial_periods` reports Decimal movements between compatible,
verified facts. `reconcile_statement_rows` tests a proposed subtotal using
validated comparative rows from one consolidated income statement; it requires
exact row IDs (or unique exact reported labels), a verified IFRS basis, aligned
units and periods, and exact source spans. A balanced accounting bridge does
**not** prove an economic cause. Search the notes for that, and state residual
questions explicitly. Neither tool performs extraction or changes persisted
facts.

An opt-in live Airbus/Safran comparison can be repeated with:

```powershell
python -m experiments.deep_research_live --model gpt-6-sol --effort medium --mode both
```

This command calls the configured OpenAI API and local Qdrant and may incur
API charges. It saves an isolated chat record, report job, PDF and source audit
under `data/reports/deep_research_benchmark/`. Unit tests do not make paid calls.

## Directed report composition (Milestone 16)

The report editor still uses the shared research loop and chooses its own
section order, KPI groups, validated tables, and eligible visuals. Python
supplies all chart values. A two-period operating/cash-flow margin slope is
offered only when both validated metrics share accounting scope. A statement
waterfall is offered only when verified comparative row changes reconcile
exactly to a verified target; it is labeled as an accounting bridge, not a
causal explanation. An unbalanced or unsupported bridge is omitted. Directed
report source appendices list cited references rather than every available
fact, while the sidecar `.research.json` retains detailed diagnostics.

To test another editorial question with the same two companies and years,
pass an explicit brief (this makes paid API calls):

```powershell
python -m experiments.deep_research_live --mode report --model gpt-6-sol --effort medium --brief "Compare Airbus and Safran cash generation, liquidity and working-capital risks in FY2024-FY2025; explain only source-supported drivers."
```

