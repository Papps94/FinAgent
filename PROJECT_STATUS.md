# FinAgent project status — 2026-11-05

Development is paused on `codex/analysis-control-craft`. Do not merge this branch into `main` without a separate review. This file is the short handoff; `README.md` contains detailed setup, API, and CLI instructions.

## Architecture and implemented product

- FastAPI (`app/main.py`) serves a private single-user API with server-side SQLite sessions, password hashing, CSRF checks, and protected PDFs, conversations, analyses, and report downloads. React/TypeScript/Vite/Tailwind (`frontend/src`) provides six pages: Dashboard, Companies, Documents, Financial Analysis, AI Assistant, and Financial Reports.
- Document processing is an asynchronous PDF → page JSONL → structure-aware chunk JSONL → OpenAI embedding → Qdrant pipeline. Textless PDFs fail clearly and retain their original file for retry; OCR is not implemented.
- Financial knowledge uses source-grounded statement extraction, validation, semantic concept mapping, and a separate SQLite store. Deterministic Python financial formulas operate only on eligible, compatible facts, with provenance and explicit missing/review states. Existing `facts.jsonl` and the v4 fallback remain protected.
- `/ask` uses the shared OpenAI Responses API research/tool loop, Qdrant retrieval, validated financial tools, citation checks, saved SQLite conversations, model/effort selection, and safe execution tracing. Financial Analysis uses recoverable background runs. Reports use the same validated data and research services, asynchronous jobs, ReportLab PDF rendering, downloadable artifacts, and deterministic commentary fallback.
- Input, token/tool, and concurrency limits plus duplicate report-job protection are configurable. Local Qdrant is defined in `compose.yaml`; no FinAgent deployment was performed.

## Last verification

- Backend: **511 passed** (`python -m pytest tests -q`), with one upstream Starlette/httpx deprecation warning.
- Frontend: **63 passed** (`npm test -- --run`); `npm run build` passed. Vite warns that the main JavaScript bundle is over 500 kB.
- An isolated authenticated localhost browser fixture exercised all six pages, upload/status, source retrieval, Analysis reload recovery, saved chat/citations, report creation/download/reload, mobile navigation, and logout. Direct HTTP checks verified 401/403 boundaries, CSRF, duplicate jobs, and invalid-input responses. The fixture disabled paid AI; its document indexing and chat answer were simulated. The offline lifecycle tests separately exercise processing with fake embeddings and in-memory Qdrant.
- The final pause checks should be rerun after any subsequent change; see commands below.

## Local data and limitations

- Public report PDFs, canonical pages/chunks/facts, and experiment outputs are versioned under `data/raw`, `data/processed`, `data/financial_knowledge_sources`, and `data/experiments`. Do not regenerate or overwrite them casually.
- Runtime SQLite state (`data/state/`), generated reports (`data/reports/`, `output/`), `.env`, and temporary test/browser files (`tmp/`, `.pytest*/`) stay local and are Git-ignored. **Back up `data/state/`, the Qdrant volume, and any generated reports separately before changing machines or deleting the workspace.** Git commits do not protect those runtime assets.
- No OCR for scanned/image-only PDFs. Unverified, ambiguous, conflicting, or non-comparable figures remain unavailable for calculations. LLM analysis and PDF quality still require human review for consequential decisions.
- This pause verification did not call OpenAI, re-index Qdrant, or test a deployed HTTPS/reverse-proxy environment. Multi-process worker behavior, backup/restore, production TLS/cookie configuration, and paid-provider availability remain deployment checks.

## Deployment prerequisites (not completed)

Use a private HTTPS origin with persistent storage and a controlled reverse proxy. Set `FINAGENT_ENV=production`, enable authentication, generate a unique scrypt password hash and long random session secret, enable the secure cookie, and restrict allowed hosts. Keep `.env` and secrets outside Git. Provide a valid OpenAI key only when paid AI is intended; verify account model availability and token budgets. Start persistent Qdrant, configure backups for Qdrant plus SQLite/document/report data, and rehearse restore and worker restart before accepting real uploads. See `README.md` and `.env.example` for the exact settings.

## Resume development

1. `git switch codex/analysis-control-craft` and `git status --short`; review recent commits and this handoff. Never run cleanup/reset against the local runtime data without a backup.
2. Create/activate `.venv` and install `requirements.txt`; run `npm install` in `frontend/` if needed. Set local `.env` from `.env.example` without committing secrets.
3. Start Qdrant when exercising retrieval: `docker compose up -d qdrant`. Start backend: `python -m uvicorn app.main:app --reload`. In a second terminal start frontend: `cd frontend; npm run dev`.
4. Run offline checks before changes: `python -m pytest tests -q --basetemp=tmp/pytest-resume`; in `frontend/`, `npm test -- --run` and `npm run build`. On managed Windows, the sandbox may block temporary test files; use a writable workspace temp directory.
5. Inspect the six-page user journey and authenticated boundaries in a private local fixture before introducing new behavior. Do not invoke real OpenAI extraction or re-index the corpus unless explicitly intended and budgeted.
