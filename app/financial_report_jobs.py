"""Persistent, bounded background PDF generation; independent of chat history."""

from __future__ import annotations

import logging
import json
import os
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from time import sleep

from app.financial_report_commentary import generate_commentary
from app.financial_report_director import DirectedOutcome, generate_directed_report
from app.financial_report_dynamic import build_data_catalog, render_directed_report
from app.financial_report_data import prepare_report_analysis
from app.financial_report_models import ReportJob, ReportRequest, ReportStatus
from app.model_catalog import (configured_default, configured_report_effort,
                               configured_report_model, supported_efforts, validate_selection,
                               ModelChoiceError)
from app.financial_report_pdf import render_financial_report
from app.ai_limits import request_budget, threshold


logger = logging.getLogger(__name__)
DEFAULT_REPORT_DB = Path("data/state/report_jobs.sqlite3")
DEFAULT_REPORT_DIR = Path("data/reports")
_SCHEMA_LOCK = threading.Lock()


class ReportNotFoundError(LookupError):
    pass


class ReportNotRetryableError(ValueError):
    pass


class ReportQueueFullError(RuntimeError):
    pass


class ReportConfigurationError(ValueError):
    pass


def _now() -> str:
    return datetime.now(UTC).isoformat()


class ReportJobStore:
    def __init__(self, database_path: Path, artifact_directory: Path) -> None:
        self.database_path = database_path
        self.artifact_directory = artifact_directory
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout=30000")
        return connection

    def initialize(self) -> None:
        with _SCHEMA_LOCK:
            if self._initialized:
                return
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            self.artifact_directory.mkdir(parents=True, exist_ok=True)
            with self._connect() as connection:
                for attempt in range(8):
                    try:
                        connection.execute("PRAGMA journal_mode=WAL")
                        break
                    except sqlite3.OperationalError as exc:
                        if "locked" not in str(exc).lower() or attempt == 7:
                            raise
                        sleep(0.05 * (attempt + 1))
                connection.executescript("""
                CREATE TABLE IF NOT EXISTS report_jobs (
                    report_id TEXT PRIMARY KEY,
                    request_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    commentary_source TEXT,
                    error_code TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS report_jobs_queue_idx
                    ON report_jobs(status, created_at);
            """)
                existing = {row["name"] for row in connection.execute("PRAGMA table_info(report_jobs)")}
                for column, kind in (
                    ("commentary_attempted", "INTEGER"),
                    ("commentary_accepted", "INTEGER"),
                    ("commentary_fallback_reason", "TEXT"),
                    ("model_requested", "TEXT"),
                    ("model_used", "TEXT"),
                    ("reasoning_effort_requested", "TEXT"),
                    ("reasoning_effort_used", "TEXT"),
                    ("report_mode", "TEXT"),
                ):
                    if column not in existing:
                        connection.execute(f"ALTER TABLE report_jobs ADD COLUMN {column} {kind}")
            self._initialized = True

    @staticmethod
    def _model(row: sqlite3.Row) -> ReportJob:
        completed = row["status"] == ReportStatus.COMPLETED.value
        return ReportJob(
            report_id=row["report_id"], request=ReportRequest.model_validate_json(row["request_json"]),
            status=ReportStatus(row["status"]), attempt_count=row["attempt_count"],
            max_attempts=row["max_attempts"], commentary_source=row["commentary_source"],
            commentary_attempted=(bool(row["commentary_attempted"])
                                  if row["commentary_attempted"] is not None else None),
            commentary_accepted=(bool(row["commentary_accepted"])
                                 if row["commentary_accepted"] is not None else None),
            commentary_fallback_reason=row["commentary_fallback_reason"],
            report_mode=row["report_mode"],
            error_code=row["error_code"], error_message=row["error_message"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            download_url=f"/reports/{row['report_id']}/download" if completed else None,
            model_requested=row["model_requested"], model_used=row["model_used"],
            reasoning_effort_requested=row["reasoning_effort_requested"],
            reasoning_effort_used=row["reasoning_effort_used"],
        )

    def artifact_path(self, report_id: str) -> Path:
        # Never derive a filesystem path from unvalidated user text.
        validated = str(uuid.UUID(report_id))
        if validated != report_id:
            raise ReportNotFoundError(report_id)
        return self.artifact_directory / f"{validated}.pdf"

    def get(self, report_id: str) -> ReportJob:
        try:
            self.artifact_path(report_id)
        except ValueError as exc:
            raise ReportNotFoundError(report_id) from exc
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM report_jobs WHERE report_id=?", (report_id,)).fetchone()
        if row is None:
            raise ReportNotFoundError(report_id)
        return self._model(row)

    def list_recent(self, limit: int = 30) -> list[ReportJob]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM report_jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._model(row) for row in rows]

    def create(self, request: ReportRequest, model: str | None = None,
               reasoning_effort: str | None = None) -> ReportJob:
        self.initialize()
        report_id, now = str(uuid.uuid4()), _now()
        explicit_model = request.model
        explicit_effort = request.reasoning_effort
        if explicit_model or explicit_effort:
            try:
                validate_selection(explicit_model, explicit_effort)
            except ModelChoiceError as exc:
                raise ReportConfigurationError("The selected report model or effort is unavailable") from exc
        selected_model = explicit_model or configured_report_model() or model or configured_default()
        supported = supported_efforts(selected_model)
        configured_effort = configured_report_effort()
        if not explicit_effort and configured_effort and configured_effort not in supported:
            raise ReportConfigurationError("The configured report reasoning effort is unsupported")
        if explicit_effort and explicit_effort not in supported:
            raise ReportConfigurationError("The selected report reasoning effort is unsupported")
        selected_effort = (explicit_effort or configured_effort or
                           (reasoning_effort if reasoning_effort in supported else None) or
                           ("medium" if "medium" in supported else None))
        # Model selection may arrive explicitly from Reports or be inherited
        # from chat. Compare the effective settings, not those transport details.
        identity = request.model_copy(update={"model": None, "reasoning_effort": None}).model_dump_json()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            active = connection.execute(
                "SELECT report_id,request_json,model_requested,reasoning_effort_requested "
                "FROM report_jobs WHERE status IN ('queued','preparing','commentary','rendering')"
            ).fetchall()
            for row in active:
                existing = ReportRequest.model_validate_json(row["request_json"])
                existing_identity = existing.model_copy(
                    update={"model": None, "reasoning_effort": None}).model_dump_json()
                if (identity == existing_identity and row["model_requested"] == selected_model
                        and row["reasoning_effort_requested"] == selected_effort):
                    return self.get(row["report_id"])
            if len(active) >= threshold("FINAGENT_REPORT_MAX_ACTIVE_JOBS", 20, maximum=100):
                raise ReportQueueFullError("The report queue is full; try again later")
            connection.execute(
                "INSERT INTO report_jobs(report_id,request_json,status,created_at,updated_at,"
                "model_requested,reasoning_effort_requested) VALUES(?,?,?,?,?,?,?)",
                (report_id, request.model_dump_json(), ReportStatus.QUEUED.value, now, now,
                 selected_model, selected_effort),
            )
        return self.get(report_id)

    def claim_next(self) -> ReportJob | None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT report_id FROM report_jobs WHERE status='queued' AND attempt_count<max_attempts "
                "ORDER BY created_at LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            connection.execute(
                "UPDATE report_jobs SET status='preparing',attempt_count=attempt_count+1,updated_at=? "
                "WHERE report_id=?", (_now(), row["report_id"]),
            )
        return self.get(row["report_id"])

    def stage(self, report_id: str, status: ReportStatus) -> None:
        if status not in {ReportStatus.COMMENTARY, ReportStatus.RENDERING}:
            raise ValueError("Invalid in-progress report stage")
        with self._connect() as connection:
            connection.execute("UPDATE report_jobs SET status=?,updated_at=? WHERE report_id=?",
                               (status.value, _now(), report_id))

    def complete(self, report_id: str, commentary_source: str, *, attempted: bool,
                 accepted: bool, fallback_reason: str | None,
                 report_mode: str = "editorial_fallback",
                 model_used: str | None = None,
                 reasoning_effort_used: str | None = None) -> ReportJob:
        with self._connect() as connection:
            connection.execute(
                "UPDATE report_jobs SET status='completed',commentary_source=?,"
                "commentary_attempted=?,commentary_accepted=?,commentary_fallback_reason=?,"
                "model_used=?,reasoning_effort_used=?,report_mode=?,"
                "error_code=NULL,error_message=NULL,updated_at=? WHERE report_id=?",
                (commentary_source, int(attempted), int(accepted), fallback_reason,
                 model_used, reasoning_effort_used, report_mode, _now(), report_id),
            )
        return self.get(report_id)

    def fail(self, report_id: str) -> ReportJob:
        with self._connect() as connection:
            connection.execute(
                "UPDATE report_jobs SET status='failed',error_code='report_generation_failed',"
                "error_message='The report could not be generated safely.',updated_at=? WHERE report_id=?",
                (_now(), report_id),
            )
        return self.get(report_id)

    def retry(self, report_id: str) -> ReportJob:
        current = self.get(report_id)
        if current.status != ReportStatus.FAILED or current.attempt_count >= current.max_attempts:
            raise ReportNotRetryableError("Only failed reports with attempts remaining can be retried")
        with self._connect() as connection:
            connection.execute(
                "UPDATE report_jobs SET status='queued',error_code=NULL,error_message=NULL,"
                "commentary_source=NULL,commentary_attempted=NULL,commentary_accepted=NULL,"
                "commentary_fallback_reason=NULL,model_used=NULL,reasoning_effort_used=NULL,"
                "report_mode=NULL,updated_at=? "
                "WHERE report_id=?", (_now(), report_id),
            )
        return self.get(report_id)

    def recover_interrupted(self) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE report_jobs SET status='queued',updated_at=? WHERE "
                "status IN ('preparing','commentary','rendering') AND attempt_count<max_attempts",
                (_now(),),
            )
            connection.execute(
                "UPDATE report_jobs SET status='failed',error_code='attempts_exhausted',"
                "error_message='Report processing was interrupted too many times.',updated_at=? "
                "WHERE status IN ('preparing','commentary','rendering') AND attempt_count>=max_attempts",
                (_now(),),
            )


class ReportManager:
    def __init__(self, store: ReportJobStore, *, poll_seconds: float = 0.5) -> None:
        self.store, self.poll_seconds = store, poll_seconds
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None

    @classmethod
    def from_environment(cls) -> "ReportManager":
        return cls(ReportJobStore(
            Path(os.getenv("FINAGENT_REPORT_JOB_DB", str(DEFAULT_REPORT_DB))),
            Path(os.getenv("FINAGENT_REPORT_DIR", str(DEFAULT_REPORT_DIR))),
        ))

    def start(self) -> None:
        self.store.initialize()
        self.store.recover_interrupted()
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="finagent-report-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=5)
        self._thread = None

    def submit(self, request: ReportRequest, model: str | None = None,
               reasoning_effort: str | None = None) -> ReportJob:
        job = self.store.create(request, model=model, reasoning_effort=reasoning_effort)
        self._wake.set()
        return job

    def get(self, report_id: str) -> ReportJob:
        return self.store.get(report_id)

    def list_recent(self) -> list[ReportJob]:
        self.store.initialize()
        return self.store.list_recent()

    def retry(self, report_id: str) -> ReportJob:
        job = self.store.retry(report_id)
        self._wake.set()
        return job

    def download_path(self, report_id: str) -> Path:
        job = self.store.get(report_id)
        path = self.store.artifact_path(report_id)
        if job.status != ReportStatus.COMPLETED or not path.is_file():
            raise ReportNotFoundError(report_id)
        return path

    def process_one(self, job: ReportJob) -> ReportJob:
        """Separated from scheduling so tests can exercise real rendering offline."""
        with request_budget("report"):
            return self._process_one(job)

    def _process_one(self, job: ReportJob) -> ReportJob:
        path = self.store.artifact_path(job.report_id)
        temporary = path.with_suffix(".part")
        try:
            analysis = prepare_report_analysis(job.request.analysis_request())
            self.store.stage(job.report_id, ReportStatus.COMMENTARY)
            try:
                directed = generate_directed_report(
                    job.request, analysis, model=job.model_requested,
                    reasoning_effort=job.reasoning_effort_requested,
                )
            except Exception as exc:
                logger.error("Directed report unavailable (%s)", type(exc).__name__)
                directed = DirectedOutcome(None, [], True, "director_error")
            self.store.stage(job.report_id, ReportStatus.RENDERING)
            if directed.plan is not None:
                try:
                    render_directed_report(temporary, job.request, analysis,
                                           directed.plan, directed.research_sources,
                                           reconciliations=list(directed.reconciliations))
                except Exception as exc:
                    logger.error("Directed rendering unavailable (%s)", type(exc).__name__)
                    directed = DirectedOutcome(None, directed.research_sources,
                                               True, "directed_render_error")
                    temporary.unlink(missing_ok=True)
            if directed.plan is None:
                commentary_kwargs = {"selected_years": job.request.fiscal_years}
                if job.request.focus_areas:
                    commentary_kwargs["focus_areas"] = job.request.focus_areas
                if job.reasoning_effort_requested:
                    commentary_kwargs["reasoning_effort"] = job.reasoning_effort_requested
                commentary = generate_commentary(analysis, model=job.model_requested,
                                                 **commentary_kwargs)
                render_financial_report(temporary, job.request, analysis,
                                        commentary.text, commentary.source)
                source, attempted, accepted, fallback_reason = (
                    commentary.source, commentary.attempted, commentary.accepted,
                    commentary.fallback_reason or directed.reason)
                model_used = commentary.model_used or job.model_requested
                effort_used = commentary.reasoning_effort_used or job.reasoning_effort_requested
                report_mode = "editorial_fallback"
            else:
                source, attempted, accepted, fallback_reason = (
                    "ai_interpretation", True, True, None)
                model_used = directed.model_used or job.model_requested
                effort_used = directed.reasoning_effort_used or job.reasoning_effort_requested
                report_mode = "gpt_directed"
            temporary.replace(path)
            if directed.plan is not None:
                # Save decisions and exact source identities, not raw tool payloads.
                audit = {"version": directed.plan.version,
                         "plan": directed.plan.model_dump(mode="json"),
                         "plan_repaired": directed.plan_repaired,
                         "plan_expanded": directed.plan_expanded,
                         "validated_data": build_data_catalog(job.request, analysis),
                         "validated_reconciliations": list(directed.reconciliations),
                         "research_sources": [{key: item[key] for key in
                                               ("source_id", "chunk_id", "company", "document", "pages")
                                               if key in item}
                                              for item in directed.research_sources],
                         "tool_trace": [item.model_dump(mode="json")
                                        for item in directed.tool_trace],
                         "rejected_blocks": directed.rejected_blocks}
                try:
                    path.with_suffix(".research.json").write_text(
                        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
                except OSError as exc:
                    logger.error("Report audit record unavailable (%s)", type(exc).__name__)
            return self.store.complete(job.report_id, source,
                                       attempted=attempted, accepted=accepted,
                                       fallback_reason=fallback_reason,
                                       report_mode=report_mode,
                                       model_used=model_used if attempted else None,
                                       reasoning_effort_used=effort_used if attempted else None)
        except Exception as exc:
            logger.error("Report processing failed: id=%s type=%s", job.report_id, type(exc).__name__)
            temporary.unlink(missing_ok=True)
            return self.store.fail(job.report_id)

    def _run(self) -> None:
        while not self._stop.is_set():
            job = self.store.claim_next()
            if job is None:
                self._wake.wait(self.poll_seconds)
                self._wake.clear()
                continue
            self.process_one(job)
