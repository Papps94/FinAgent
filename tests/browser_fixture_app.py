"""Local-only authenticated browser fixture. Never use this ASGI app in deployment.

It runs the real API/auth/router, deterministic analysis and report renderer,
but keeps jobs/files in temporary state and disables all paid provider calls.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from fastapi.responses import PlainTextResponse, RedirectResponse

_fixture_parent = Path(__file__).resolve().parents[1] / "tmp"
_fixture_parent.mkdir(exist_ok=True)
_temporary = tempfile.TemporaryDirectory(prefix="finagent-browser-fixture-", dir=_fixture_parent)
ROOT = Path(_temporary.name)
os.environ["FINAGENT_ENV"] = "development"
os.environ["FINAGENT_AUTH_ENABLED"] = "true"
os.environ["FINAGENT_AUTH_SECURE_COOKIE"] = "false"
os.environ["FINAGENT_ALLOWED_HOSTS"] = "127.0.0.1,localhost"
os.environ["FINAGENT_AUTH_SESSION_SECRET"] = "browser-fixture-only-independent-session-secret"
os.environ["FINAGENT_AUTH_DB"] = str(ROOT / "auth.sqlite3")
os.environ["OPENAI_API_KEY"] = ""  # Defeat .env loading; no paid request is possible.
os.environ["OPENAI_MODEL"] = "gpt-5-mini"
os.environ["OPENAI_REPORT_MODEL"] = "gpt-5-mini"
os.environ["OPENAI_REPORT_REASONING_EFFORT"] = "medium"
os.environ["FINAGENT_REPORT_JOB_DB"] = str(ROOT / "reports.sqlite3")
os.environ["FINAGENT_REPORT_DIR"] = str(ROOT / "reports")

from app.auth import AuthConfig, auth_store, hash_password  # noqa: E402

os.environ["FINAGENT_AUTH_PASSWORD_HASH"] = hash_password("fixture-only-password-not-for-deployment")

import app.main as main  # noqa: E402
from app.analysis_models import AnalysisRun, AnalysisRunStatus  # noqa: E402
from app.analysis_service import analyze_financials  # noqa: E402
from app.conversation_store import ConversationStore  # noqa: E402
from app.document_models import DocumentJob, DocumentStatus, DocumentUploadResponse  # noqa: E402
from app.document_store import DocumentNotFoundError, InvalidJobTransitionError  # noqa: E402
from app.financial_report_jobs import ReportJobStore, ReportManager  # noqa: E402
from app.models import AskResponse, AnswerSource  # noqa: E402


class FixtureDocumentStore:
    def __init__(self) -> None:
        self.items: dict[str, SimpleNamespace] = {}

    def initialize(self) -> None:
        pass

    def get(self, document_id: str):
        if document_id not in self.items:
            raise DocumentNotFoundError(document_id)
        return self.items[document_id]

    def list(self):
        return list(self.items.values())


class FixtureDocumentManager:
    def __init__(self) -> None:
        self.store = FixtureDocumentStore()
        self.data_root = ROOT / "documents"
        self.staging_directory = ROOT / "staging"
        (self.data_root / "raw").mkdir(parents=True, exist_ok=True)

    def register_upload(self, staged_path, *, content_sha256, original_filename,
                        company, reporting_year, document_type):
        for stored in self.store.items.values():
            item = stored.document
            if (stored.content_sha256 == content_sha256 and item.company == company
                    and item.reporting_year == reporting_year and item.document_type == document_type):
                return DocumentUploadResponse(document=item, duplicate=True)
        document_id = str(uuid.uuid4())
        destination = self.data_root / "raw" / f"{document_id}.pdf"
        shutil.copyfile(staged_path, destination)
        now = datetime.now(UTC)
        item = DocumentJob(document_id=document_id, original_filename=original_filename,
                           source_filename=original_filename, company=company,
                           reporting_year=reporting_year, document_type=document_type,
                           status=DocumentStatus.QUEUED, attempt_count=0, max_attempts=3,
                           created_at=now, updated_at=now)
        self.store.items[document_id] = SimpleNamespace(
            document=item, raw_path=destination, content_sha256=content_sha256,
            ready_at=time.monotonic() + 0.8,
        )
        return DocumentUploadResponse(document=item, duplicate=False)

    def get_document(self, document_id: str) -> DocumentJob:
        stored = self.store.get(document_id)
        if stored.document.status == DocumentStatus.QUEUED and time.monotonic() >= stored.ready_at:
            stored.document = stored.document.model_copy(update={
                "status": DocumentStatus.COMPLETED, "attempt_count": 1,
                "page_count": 5, "chunk_count": 1, "updated_at": datetime.now(UTC),
            })
        return stored.document

    def list_documents(self) -> list[DocumentJob]:
        return [self.get_document(document_id) for document_id in self.store.items]

    def retry(self, document_id: str) -> DocumentJob:
        self.get_document(document_id)
        raise InvalidJobTransitionError("Only failed documents can be retried")


class FixtureAnalysisManager:
    def __init__(self) -> None:
        self.runs: dict[str, tuple[AnalysisRun, float]] = {}

    def submit(self, request):
        now = datetime.now(UTC)
        run = AnalysisRun(run_id=str(uuid.uuid4()), status=AnalysisRunStatus.QUEUED,
                          request=request, attempt_count=0, max_attempts=3,
                          created_at=now, updated_at=now)
        self.runs[run.run_id] = run, time.monotonic() + 1.2
        return run

    def get(self, run_id):
        from app.analysis_jobs import AnalysisRunNotFoundError
        if run_id not in self.runs:
            raise AnalysisRunNotFoundError(run_id)
        run, ready_at = self.runs[run_id]
        if run.status == AnalysisRunStatus.QUEUED and time.monotonic() >= ready_at:
            result = analyze_financials(run.request)
            run = run.model_copy(update={"status": AnalysisRunStatus.COMPLETED,
                                         "attempt_count": 1, "result": result,
                                         "updated_at": datetime.now(UTC)})
            self.runs[run_id] = run, ready_at
        return run

    def retry(self, run_id):
        from app.analysis_jobs import AnalysisRunNotRetryableError
        self.get(run_id)
        raise AnalysisRunNotRetryableError("Only failed runs can be retried")


def fixture_answer(question: str, **_kwargs) -> AskResponse:
    return AskResponse(answer="**Offline fixture response:** This tests chat persistence and citation navigation [S1], not financial answer quality.",
                       sources=[AnswerSource(source_id="S1", chunk_id="fixture-airbus-2025",
                                             company="Airbus", reporting_year=2025,
                                             document_type="FY financial report",
                                             source_filename="airbus_fy_2025_financial_statements.pdf",
                                             page_numbers=[24], section_path=["Income statement"],
                                             content_type="table", similarity_score=0.9,
                                             evidence_text="Revenue 73,420")])


main.document_manager = FixtureDocumentManager()
main.analysis_manager = FixtureAnalysisManager()
main.report_manager = ReportManager(ReportJobStore(ROOT / "reports.sqlite3", ROOT / "reports"))
main.conversation_store = ConversationStore(ROOT / "conversations.sqlite3")
main.answer_with_rag = fixture_answer


@asynccontextmanager
async def fixture_lifespan(_application):
    main.report_manager.start()
    try:
        yield
    finally:
        main.report_manager.stop()


main.app.router.lifespan_context = fixture_lifespan


class FixtureASGI:
    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] == "/__fixture__/session":
            client = scope.get("client") or ("", 0)
            if client[0] not in {"127.0.0.1", "::1"}:
                response = PlainTextResponse("Local fixture only", status_code=403)
            else:
                config = AuthConfig.from_environment()
                token = auth_store(str(config.database_path)).create()
                response = RedirectResponse("http://127.0.0.1:5173/", status_code=302)
                response.set_cookie(config.cookie_name, token, httponly=True,
                                    secure=False, samesite="lax", path="/")
            await response(scope, receive, send)
            return
        await main.app(scope, receive, send)


app = FixtureASGI()
