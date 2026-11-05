"""FastAPI application for FinAgent."""

from __future__ import annotations

import hashlib
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
import hmac

from app.analysis_models import (
    AnalysisCompanyOption,
    AnalysisOptionsResponse,
    AnalysisRequest,
    AnalysisResolutionAttemptResponse,
    AnalysisResolutionResponse,
    AnalysisResponse,
    AnalysisRun,
)
from app.analysis_jobs import (
    AnalysisManager,
    AnalysisRunNotFoundError,
    AnalysisRunNotRetryableError,
)
from app.analysis_resolution import resolve_and_analyze_financials
from app.analysis_service import AnalysisSelectionError, analysis_options, analyze_financials
from app.analysis_statements import StatementViews, read_statements
from app.financial_report_jobs import (
    ReportManager, ReportNotFoundError, ReportNotRetryableError, ReportQueueFullError,
    ReportConfigurationError,
)
from app.financial_report_models import ReportJob, ReportRequest
from app.statement_extraction import DEFAULT_KNOWLEDGE_DATABASE
from app.fact_repository import company_id_for_name
from app.data import COMPANIES
from app.document_models import DocumentJob, DocumentUploadResponse
from app.company_catalog import CompanyCatalogEntry, company_catalog
from app.document_store import (
    DocumentNotFoundError,
    DuplicateMetadataConflictError,
    InvalidJobTransitionError,
)
from app.document_worker import DocumentManager
from app.conversation_store import (
    ConversationConflictError, ConversationNotFoundError, ConversationStore,
)
from app.model_catalog import ModelCatalog, ModelChoiceError, model_catalog, validate_selection
from app.models import (
    AskRequest, AskResponse, Company, CompanySummary, ConversationDetail,
    ConversationCreate, ConversationModelUpdate, ConversationRename,
    ConversationSummary, HealthResponse,
)
from app.rag import (
    RAGConfigurationError,
    RAGServiceError,
    RAGModelUnavailableError,
    answer_question as answer_with_rag,
)
from app.ai_limits import AIConcurrencyGate, AIResourceLimitError, request_budget, threshold
from app.auth import (AuthConfig, SESSION_TTL_SECONDS, auth_store, csrf_token,
                      verify_password)

MAX_UPLOAD_BYTES = int(os.getenv("FINAGENT_MAX_UPLOAD_BYTES", str(100 * 1024 * 1024)))
document_manager = DocumentManager.from_environment()
analysis_manager = AnalysisManager.from_environment()
report_manager = ReportManager.from_environment()
conversation_store = ConversationStore()
chat_gate = AIConcurrencyGate(threshold("FINAGENT_CHAT_MAX_CONCURRENT_REQUESTS", 3, maximum=32))


def get_conversation_store() -> ConversationStore:
    return conversation_store


@asynccontextmanager
async def lifespan(application: FastAPI):
    config = AuthConfig.from_environment()  # Fail closed on production misconfiguration.
    if config.enabled:
        auth_store(str(config.database_path))
    document_manager.start()
    analysis_manager.start()
    report_manager.start()
    application.state.document_manager = document_manager
    application.state.analysis_manager = analysis_manager
    try:
        yield
    finally:
        report_manager.stop()
        analysis_manager.stop()
        document_manager.stop()


def get_document_manager() -> DocumentManager:
    return document_manager


def get_analysis_manager() -> AnalysisManager:
    return analysis_manager


def get_report_manager() -> ReportManager:
    return report_manager


app = FastAPI(
    title="FinAgent API",
    description="Backend foundation for financial research and document analysis.",
    version="0.3.0",
    lifespan=lifespan,
)


class LoginRequest(BaseModel):
    password: str = Field(min_length=1, max_length=1024)


def _session_payload(request: Request) -> dict[str, bool | str | None]:
    config = AuthConfig.from_environment()
    if not config.enabled:
        return {"enabled": False, "authenticated": True, "csrf_token": None}
    token = request.cookies.get(config.cookie_name)
    if not auth_store(str(config.database_path)).valid(token):
        return {"enabled": True, "authenticated": False, "csrf_token": None}
    return {"enabled": True, "authenticated": True,
            "csrf_token": csrf_token(config.session_secret, token)}


@app.middleware("http")
async def protect_private_api(request: Request, call_next):
    config = AuthConfig.from_environment()
    def deny(message: str, code: int) -> JSONResponse:
        return JSONResponse({"detail": message}, status_code=code,
                            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})
    if request.headers.get("sec-fetch-site") == "cross-site":
        return deny("Cross-site requests are not allowed", 403)
    if config.enabled and config.allowed_hosts and request.url.hostname.lower() not in config.allowed_hosts:
        return deny("Host is not allowed", 400)
    if (os.getenv("FINAGENT_ENV", "development").lower() == "production"
            and request.url.path != "/health" and request.url.scheme != "https"):
        return deny("HTTPS is required", 400)
    if config.enabled and request.url.path not in {"/health", "/auth/session", "/auth/login"}:
        token = request.cookies.get(config.cookie_name)
        if not auth_store(str(config.database_path)).valid(token):
            return deny("Sign in to continue", 401)
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            supplied = request.headers.get("X-CSRF-Token", "")
            expected = csrf_token(config.session_secret, token)
            if not hmac.compare_digest(supplied, expected):
                return deny("Session verification failed; refresh and retry", 403)
    response = await call_next(request)
    if config.enabled:
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
    return response


@app.get("/auth/session")
def auth_session(request: Request) -> dict[str, bool | str | None]:
    return _session_payload(request)


@app.post("/auth/login")
def auth_login(payload: LoginRequest, request: Request, response: Response) -> dict[str, bool | str]:
    config = AuthConfig.from_environment()
    if not config.enabled:
        raise HTTPException(status_code=404, detail="Authentication is not enabled locally")
    store = auth_store(str(config.database_path))
    client_id = request.client.host if request.client else "unknown"
    if store.login_blocked(client_id):
        raise HTTPException(status_code=429, detail="Too many sign-in attempts; try again later")
    if not verify_password(payload.password, config.password_hash):
        store.failed_login(client_id)
        raise HTTPException(status_code=401, detail="Invalid password")
    store.clear_failures(client_id)
    token = store.create()
    response.set_cookie(config.cookie_name, token, max_age=SESSION_TTL_SECONDS,
                        secure=config.secure_cookie, httponly=True, samesite="lax", path="/")
    return {"enabled": True, "authenticated": True,
            "csrf_token": csrf_token(config.session_secret, token)}


@app.post("/auth/logout", status_code=204)
def auth_logout(request: Request, response: Response) -> None:
    config = AuthConfig.from_environment()
    if config.enabled:
        auth_store(str(config.database_path)).revoke(request.cookies.get(config.cookie_name))
        response.delete_cookie(config.cookie_name, path="/", secure=config.secure_cookie,
                               httponly=True, samesite="lax")


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Report whether the API is running."""
    return HealthResponse(status="ok")


@app.get("/companies", response_model=list[CompanySummary])
def list_companies() -> list[CompanySummary]:
    """Return all companies in the sample dataset."""
    return [CompanySummary(**company) for company in COMPANIES.values()]


@app.get("/companies/{company_id}", response_model=Company)
def get_company(company_id: str) -> Company:
    """Return one company by its identifier."""
    company = COMPANIES.get(company_id.lower())
    if company is None:
        raise HTTPException(status_code=404, detail="Company not found")

    return Company(**company)


@app.get("/company-catalog", response_model=list[CompanyCatalogEntry])
def get_company_catalog(
    manager: DocumentManager = Depends(get_document_manager),
) -> list[CompanyCatalogEntry]:
    """Unify profiles, indexed reports and verified facts without processing data."""
    manager.store.initialize()
    return company_catalog(manager.store)


@app.post(
    "/documents",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    file: UploadFile = File(...),
    company: str = Form(..., min_length=1, max_length=100),
    reporting_year: int = Form(..., ge=1900, le=2200),
    document_type: str = Form(
        "FY financial report", min_length=1, max_length=100
    ),
    manager: DocumentManager = Depends(get_document_manager),
) -> DocumentUploadResponse:
    """Persist a PDF and queue its existing FinAgent processing pipeline."""
    filename = Path(file.filename or "").name
    if not filename or Path(filename).suffix.casefold() != ".pdf":
        raise HTTPException(status_code=400, detail="A PDF file is required")

    manager.staging_directory.mkdir(parents=True, exist_ok=True)
    staged_path = manager.staging_directory / f"{uuid.uuid4()}.uploading"
    digest = hashlib.sha256()
    total_bytes = 0
    first_bytes = b""
    try:
        with staged_path.open("wb") as output_file:
            while block := await file.read(1024 * 1024):
                if not first_bytes:
                    first_bytes = block[:5]
                total_bytes += len(block)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="The PDF exceeds the configured upload limit",
                    )
                digest.update(block)
                output_file.write(block)
        if total_bytes == 0 or not first_bytes.startswith(b"%PDF-"):
            raise HTTPException(status_code=400, detail="The uploaded file is not a valid PDF")
        try:
            return manager.register_upload(
                staged_path,
                content_sha256=digest.hexdigest(),
                original_filename=filename,
                company=company,
                reporting_year=reporting_year,
                document_type=document_type,
            )
        except DuplicateMetadataConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    finally:
        await file.close()
        staged_path.unlink(missing_ok=True)


@app.get("/documents", response_model=list[DocumentJob])
def list_documents(
    manager: DocumentManager = Depends(get_document_manager),
) -> list[DocumentJob]:
    """Return the persistent document-processing catalog."""
    return manager.list_documents()


@app.get("/documents/{document_id}", response_model=DocumentJob)
def get_document_status(
    document_id: str,
    manager: DocumentManager = Depends(get_document_manager),
) -> DocumentJob:
    """Return one document's current processing status."""
    try:
        return manager.get_document(document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Document not found") from exc


@app.get("/documents/{document_id}/file")
def view_document_pdf(
    document_id: str,
    manager: DocumentManager = Depends(get_document_manager),
) -> FileResponse:
    """Open only a registered source PDF; the browser may append #page=N."""
    try:
        stored = manager.store.get(document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Document not found") from exc
    path = stored.raw_path.resolve()
    raw_root = (manager.data_root / "raw").resolve()
    if not path.is_relative_to(raw_root) or not path.is_file() or path.suffix.casefold() != ".pdf":
        raise HTTPException(status_code=404, detail="Source PDF is unavailable")
    return FileResponse(path, media_type="application/pdf",
                        filename=stored.document.original_filename,
                        content_disposition_type="inline")


@app.post(
    "/documents/{document_id}/retry",
    response_model=DocumentJob,
    status_code=status.HTTP_202_ACCEPTED,
)
def retry_document(
    document_id: str,
    manager: DocumentManager = Depends(get_document_manager),
) -> DocumentJob:
    """Queue a failed document again without creating a duplicate job."""
    try:
        return manager.retry(document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Document not found") from exc
    except InvalidJobTransitionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/analysis/options", response_model=AnalysisOptionsResponse)
def get_analysis_options() -> AnalysisOptionsResponse:
    """Return companies, years, and measures available to financial analysis."""
    result = analysis_options()
    companies = {item.company_id: item for item in result.companies}
    for job in document_manager.list_documents():
        if job.status.value != "completed":
            continue
        company_id = company_id_for_name(job.company)
        existing = companies.get(company_id)
        years = sorted(set((existing.fiscal_years if existing else []) + [job.reporting_year]))
        companies[company_id] = AnalysisCompanyOption(
            company_id=company_id,
            name=existing.name if existing else job.company,
            fiscal_years=years,
        )
    return result.model_copy(update={"companies": sorted(companies.values(), key=lambda item: item.name)})


@app.post("/analysis", response_model=AnalysisResponse)
def create_analysis(request: AnalysisRequest) -> AnalysisResponse:
    """Return deterministic facts, metrics, comparisons, and provenance."""
    try:
        return analyze_financials(request)
    except AnalysisSelectionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/analysis/statements", response_model=StatementViews)
def get_analysis_statements(company_id: str, reporting_year: int) -> StatementViews:
    """Inspect existing statement rows without extraction, mapping, or calculations."""
    try:
        return read_statements(DEFAULT_KNOWLEDGE_DATABASE, company_id, reporting_year)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Stored statements are unavailable") from exc


@app.post(
    "/analysis/runs",
    response_model=AnalysisRun,
    status_code=status.HTTP_202_ACCEPTED,
)
def create_analysis_run(
    request: AnalysisRequest,
    manager: AnalysisManager = Depends(get_analysis_manager),
) -> AnalysisRun:
    """Queue the cached document-driven pipeline and deterministic analysis."""
    return manager.submit(request)


@app.get("/analysis/runs/{run_id}", response_model=AnalysisRun)
def get_analysis_run(
    run_id: str,
    manager: AnalysisManager = Depends(get_analysis_manager),
) -> AnalysisRun:
    try:
        return manager.get(run_id)
    except AnalysisRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Analysis run not found") from exc


@app.post(
    "/analysis/runs/{run_id}/retry",
    response_model=AnalysisRun,
    status_code=status.HTTP_202_ACCEPTED,
)
def retry_analysis_run(
    run_id: str,
    manager: AnalysisManager = Depends(get_analysis_manager),
) -> AnalysisRun:
    try:
        return manager.retry(run_id)
    except AnalysisRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Analysis run not found") from exc
    except AnalysisRunNotRetryableError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/reports", response_model=ReportJob, status_code=status.HTTP_202_ACCEPTED)
def create_report(request: ReportRequest,
                  manager: ReportManager = Depends(get_report_manager)) -> ReportJob:
    """Queue a report from cached validated data, never a new extraction."""
    try:
        return manager.submit(request)
    except ReportQueueFullError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except ReportConfigurationError as exc:
        raise HTTPException(status_code=503, detail="Report model settings are unavailable") from exc


@app.get("/reports", response_model=list[ReportJob])
def list_reports(manager: ReportManager = Depends(get_report_manager)) -> list[ReportJob]:
    """Return recent durable report jobs, including those created through chat."""
    return manager.list_recent()


@app.get("/reports/{report_id}", response_model=ReportJob)
def get_report(report_id: str,
               manager: ReportManager = Depends(get_report_manager)) -> ReportJob:
    try:
        return manager.get(report_id)
    except ReportNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Report not found") from exc


@app.post("/reports/{report_id}/retry", response_model=ReportJob,
          status_code=status.HTTP_202_ACCEPTED)
def retry_report(report_id: str,
                 manager: ReportManager = Depends(get_report_manager)) -> ReportJob:
    try:
        return manager.retry(report_id)
    except ReportNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Report not found") from exc
    except ReportNotRetryableError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/reports/{report_id}/download")
def download_report(report_id: str,
                    manager: ReportManager = Depends(get_report_manager)) -> FileResponse:
    try:
        path = manager.download_path(report_id)
    except ReportNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Report is not ready") from exc
    return FileResponse(path, media_type="application/pdf",
                        filename=f"finagent-financial-report-{report_id}.pdf")


@app.post("/analysis/resolve", response_model=AnalysisResolutionResponse)
def resolve_analysis(request: AnalysisRequest) -> AnalysisResolutionResponse:
    """Explicitly resolve missing facts, then return refreshed deterministic analysis."""
    try:
        with request_budget("analysis"):
            result = resolve_and_analyze_financials(request)
    except AnalysisSelectionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except AIResourceLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    return AnalysisResolutionResponse(
        analysis=result.response,
        extraction_triggered=result.extraction_triggered,
        attempts=[
            AnalysisResolutionAttemptResponse.model_validate(attempt.as_payload())
            for attempt in result.attempts
        ],
    )


@app.get("/models", response_model=ModelCatalog)
def list_chat_models() -> ModelCatalog:
    return model_catalog()


@app.post("/conversations", response_model=ConversationSummary, status_code=201)
def create_conversation(request: ConversationCreate | None = None,
                        store: ConversationStore = Depends(get_conversation_store)) -> ConversationSummary:
    try:
        model, effort = validate_selection(request.model if request else None,
                                           request.reasoning_effort if request else None)
        return store.create(model_id=model, reasoning_effort=effort)
    except ModelChoiceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/conversations", response_model=list[ConversationSummary])
def list_conversations(store: ConversationStore = Depends(get_conversation_store)) -> list[ConversationSummary]:
    return store.list()


@app.get("/conversations/{conversation_id}", response_model=ConversationDetail)
def get_conversation(conversation_id: str,
                     store: ConversationStore = Depends(get_conversation_store)) -> ConversationDetail:
    try:
        return store.get(conversation_id)
    except ConversationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Conversation not found") from exc


@app.patch("/conversations/{conversation_id}", response_model=ConversationSummary)
def rename_conversation(conversation_id: str, request: ConversationRename,
                        store: ConversationStore = Depends(get_conversation_store)) -> ConversationSummary:
    try:
        return store.rename(conversation_id, request.title)
    except ConversationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Conversation not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="A title is required") from exc


@app.patch("/conversations/{conversation_id}/model", response_model=ConversationSummary)
def select_conversation_model(conversation_id: str, request: ConversationModelUpdate,
                              store: ConversationStore = Depends(get_conversation_store)) -> ConversationSummary:
    try:
        model, effort = validate_selection(request.model, request.reasoning_effort)
        return store.set_model(conversation_id, model, effort)
    except ModelChoiceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ConversationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Conversation not found") from exc
    except ConversationConflictError as exc:
        raise HTTPException(status_code=409, detail="Conversation has an active request; retry shortly") from exc


@app.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str,
                        store: ConversationStore = Depends(get_conversation_store)) -> None:
    try:
        store.delete(conversation_id)
    except ConversationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Conversation not found") from exc
    except ConversationConflictError as exc:
        raise HTTPException(status_code=409, detail="Conversation has an active request; retry shortly") from exc


@app.post("/ask", response_model=AskResponse, response_model_exclude_none=True)
def ask_question(request: AskRequest,
                 store: ConversationStore = Depends(get_conversation_store),
                 manager: ReportManager = Depends(get_report_manager)) -> AskResponse:
    """Answer using optional bounded session history; legacy calls stay stateless."""
    if len(request.question) > threshold("FINAGENT_CHAT_MAX_QUESTION_CHARS", 12000,
                                          minimum=256, maximum=100000):
        raise HTTPException(status_code=413, detail="Question is too long; shorten it and try again")
    try:
        with chat_gate.enter(), request_budget("chat"):
            return _ask_question_inner(request, store, manager)
    except AIResourceLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc


def _ask_question_inner(request: AskRequest, store: ConversationStore,
                        manager: ReportManager) -> AskResponse:
    turn_id: str | None = None
    try:
        if request.conversation_id is None:
            return answer_with_rag(request.question, report_manager=manager)
        turn_id, revision, history, model, effort = store.begin_turn(request.conversation_id)
        answer = answer_with_rag(request.question, history=history, report_manager=manager,
                                 model=model, reasoning_effort=effort)
        store.append_exchange(request.conversation_id, revision, request.question, answer,
                              turn_id=turn_id)
        return answer.model_copy(update={"conversation_id": request.conversation_id})
    except ConversationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Conversation not found") from exc
    except ConversationConflictError as exc:
        raise HTTPException(status_code=409, detail="Conversation changed; retry this question") from exc
    except RAGConfigurationError as exc:
        raise HTTPException(
            status_code=503,
            detail="The RAG service is not configured",
        ) from exc
    except RAGModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail="The selected model or reasoning level is unavailable. Choose another setting.") from exc
    except RAGServiceError as exc:
        raise HTTPException(
            status_code=502,
            detail="The RAG service could not answer the request",
        ) from exc
    finally:
        if turn_id is not None and request.conversation_id is not None:
            store.release_turn(request.conversation_id, turn_id)
