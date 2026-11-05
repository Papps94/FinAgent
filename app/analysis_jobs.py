"""Durable, bounded background jobs for on-demand financial analysis."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

from app.analysis_models import AnalysisRequest, AnalysisRun, AnalysisRunStatus, AnalysisResponse
from app.analysis_service import required_analysis_facts
from app.document_store import DocumentJobStore
from app.fact_repository import company_id_for_name
from app.knowledge_analysis import KnowledgeAnalysisProgress, KnowledgeAnalysisService
from app.ai_limits import request_budget


logger = logging.getLogger(__name__)
DEFAULT_ANALYSIS_JOB_DATABASE = Path("data/state/analysis_jobs.sqlite3")
DEFAULT_DOCUMENT_JOB_DATABASE = Path("data/state/document_jobs.sqlite3")


class AnalysisRunNotFoundError(LookupError):
    pass


class AnalysisRunNotRetryableError(ValueError):
    pass


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _has_failed_statement_stage(result: AnalysisResponse) -> bool:
    return any(
        warning.code == "knowledge_statement_stage_failed"
        or (warning.code == "knowledge_pipeline_issue"
            and "processing failed safely" in warning.message)
        for warning in result.warnings
    )


def _request_key(request: AnalysisRequest, revision: str = "") -> str:
    payload = request.model_dump(mode="json")
    payload["company_ids"] = sorted(payload["company_ids"])
    payload["fiscal_years"] = sorted(payload["fiscal_years"])
    payload["metrics"] = sorted(payload["metrics"] or [])
    payload["source_revision"] = revision
    payload["knowledge_pipeline_version"] = "three-statements-v1"
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class AnalysisRunStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS analysis_runs (
                    run_id TEXT PRIMARY KEY,
                    request_key TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    cache_hit INTEGER NOT NULL DEFAULT 0,
                    result_json TEXT,
                    error_code TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS analysis_runs_queue_idx
                    ON analysis_runs(status, created_at);
                CREATE INDEX IF NOT EXISTS analysis_runs_cache_idx
                    ON analysis_runs(request_key, status, updated_at);
            """)
            # Older workers stored a successful HTTP job even when one statement
            # stage failed. Reclassify only those rows; keep healthy cache entries.
            rows = connection.execute(
                "SELECT run_id, result_json FROM analysis_runs "
                "WHERE status = 'completed' AND result_json IS NOT NULL"
            ).fetchall()
            for row in rows:
                result = AnalysisResponse.model_validate_json(row["result_json"])
                if _has_failed_statement_stage(result):
                    connection.execute(
                        "UPDATE analysis_runs SET status='partial', error_code=?, "
                        "error_message=? WHERE run_id=?",
                        ("statement_stage_failed",
                         "Some financial statement stages could not complete. Review the warnings and retry this analysis.",
                         row["run_id"]),
                    )

    @staticmethod
    def _model(row: sqlite3.Row) -> AnalysisRun:
        return AnalysisRun(
            run_id=row["run_id"],
            status=AnalysisRunStatus(row["status"]),
            request=AnalysisRequest.model_validate_json(row["request_json"]),
            attempt_count=row["attempt_count"],
            max_attempts=row["max_attempts"],
            cache_hit=bool(row["cache_hit"]),
            result=AnalysisResponse.model_validate_json(row["result_json"]) if row["result_json"] else None,
            error_code=row["error_code"],
            error_message=row["error_message"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def get(self, run_id: str) -> AnalysisRun:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM analysis_runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise AnalysisRunNotFoundError(run_id)
        return self._model(row)

    def create(self, request: AnalysisRequest, *, revision: str = "") -> AnalysisRun:
        key = _request_key(request, revision)
        with self._connect() as connection:
            cached = connection.execute(
                "SELECT * FROM analysis_runs WHERE request_key = ? AND status = 'completed' ORDER BY updated_at DESC LIMIT 1",
                (key,),
            ).fetchone()
            if cached is not None:
                original = self._model(cached)
                return original.model_copy(update={"cache_hit": True})
            active = connection.execute(
                "SELECT * FROM analysis_runs WHERE request_key = ? AND status IN ('queued','extracting','mapping','calculating') ORDER BY created_at DESC LIMIT 1",
                (key,),
            ).fetchone()
            if active is not None:
                return self._model(active)
            now = _now()
            run_id = str(uuid.uuid4())
            connection.execute(
                "INSERT INTO analysis_runs(run_id,request_key,request_json,status,created_at,updated_at) VALUES(?,?,?,?,?,?)",
                (run_id, key, request.model_dump_json(), AnalysisRunStatus.QUEUED.value, now, now),
            )
        return self.get(run_id)

    def claim_next(self) -> AnalysisRun | None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT run_id FROM analysis_runs WHERE status = 'queued' AND attempt_count < max_attempts ORDER BY created_at LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            connection.execute(
                "UPDATE analysis_runs SET status='extracting', attempt_count=attempt_count+1, updated_at=? WHERE run_id=?",
                (_now(), row["run_id"]),
            )
        return self.get(row["run_id"])

    def set_stage(self, run_id: str, stage: str) -> None:
        allowed = {item.value for item in AnalysisRunStatus} - {"queued", "completed", "failed"}
        if stage not in allowed:
            raise ValueError("Invalid analysis stage")
        with self._connect() as connection:
            connection.execute("UPDATE analysis_runs SET status=?, updated_at=? WHERE run_id=?", (stage, _now(), run_id))

    def complete(self, run_id: str, result: AnalysisResponse) -> AnalysisRun:
        incomplete = _has_failed_statement_stage(result)
        status = AnalysisRunStatus.PARTIAL if incomplete else AnalysisRunStatus.COMPLETED
        with self._connect() as connection:
            connection.execute(
                "UPDATE analysis_runs SET status=?, result_json=?, error_code=?, error_message=?, updated_at=? WHERE run_id=?",
                (
                    status.value,
                    result.model_dump_json(),
                    "statement_stage_failed" if incomplete else None,
                    "Some financial statement stages could not complete. Review the warnings and retry this analysis."
                    if incomplete else None,
                    _now(), run_id,
                ),
            )
        return self.get(run_id)

    def fail(self, run_id: str, code: str, message: str) -> AnalysisRun:
        with self._connect() as connection:
            connection.execute(
                "UPDATE analysis_runs SET status='failed', error_code=?, error_message=?, updated_at=? WHERE run_id=?",
                (code, message, _now(), run_id),
            )
        return self.get(run_id)

    def retry(self, run_id: str) -> AnalysisRun:
        current = self.get(run_id)
        if current.status not in {AnalysisRunStatus.FAILED, AnalysisRunStatus.PARTIAL} or current.attempt_count >= current.max_attempts:
            raise AnalysisRunNotRetryableError("Only failed or partial analysis runs with attempts remaining can be retried")
        with self._connect() as connection:
            connection.execute(
                "UPDATE analysis_runs SET status='queued', error_code=NULL, error_message=NULL, updated_at=? WHERE run_id=?",
                (_now(), run_id),
            )
        return self.get(run_id)

    def recover_interrupted(self) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE analysis_runs SET status='queued', updated_at=? WHERE status IN ('extracting','mapping','calculating') AND attempt_count < max_attempts",
                (_now(),),
            )
            connection.execute(
                "UPDATE analysis_runs SET status='failed', error_code='attempts_exhausted', error_message='Analysis processing was interrupted too many times.', updated_at=? WHERE status IN ('extracting','mapping','calculating') AND attempt_count >= max_attempts",
                (_now(),),
            )


class AnalysisManager:
    def __init__(self, store: AnalysisRunStore, service: KnowledgeAnalysisService, *, poll_seconds: float = 0.5) -> None:
        self.store = store
        self.service = service
        self.poll_seconds = poll_seconds
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None

    @classmethod
    def from_environment(cls) -> "AnalysisManager":
        runs = AnalysisRunStore(Path(os.getenv("FINAGENT_ANALYSIS_JOB_DB", str(DEFAULT_ANALYSIS_JOB_DATABASE))))
        documents = DocumentJobStore(Path(os.getenv("FINAGENT_JOB_DB", str(DEFAULT_DOCUMENT_JOB_DATABASE))))
        return cls(runs, KnowledgeAnalysisService(documents))

    def start(self) -> None:
        self.store.initialize()
        self.store.recover_interrupted()
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="finagent-analysis-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=5)
        self._thread = None

    def submit(self, request: AnalysisRequest) -> AnalysisRun:
        self.store.initialize()
        documents = self.service.document_store.list()
        required_pairs = {
            (item.company_id, item.fiscal_year) for item in required_analysis_facts(request)
        }
        relevant = sorted(
            f"{job.document.document_id}:{job.content_sha256}"
            for job in documents
            if job.document.status.value == "completed"
            and (company_id_for_name(job.document.company), job.document.reporting_year) in required_pairs
        )
        revision = hashlib.sha256("|".join(relevant).encode("utf-8")).hexdigest()
        run = self.store.create(request, revision=revision)
        if run.status == AnalysisRunStatus.QUEUED:
            self._wake.set()
        return run

    def get(self, run_id: str) -> AnalysisRun:
        return self.store.get(run_id)

    def retry(self, run_id: str) -> AnalysisRun:
        run = self.store.retry(run_id)
        self._wake.set()
        return run

    def _run(self) -> None:
        while not self._stop.is_set():
            run = self.store.claim_next()
            if run is None:
                self._wake.wait(self.poll_seconds)
                self._wake.clear()
                continue
            try:
                with request_budget("analysis"):
                    result = self.service.run(
                        run.request,
                        lambda event: self.store.set_stage(run.run_id, event.stage),
                    )
                self.store.complete(run.run_id, result)
            except Exception as exc:
                logger.error("Analysis processing failed: run=%s type=%s", run.run_id, type(exc).__name__)
                self.store.fail(run.run_id, "analysis_failed", "Financial analysis could not be completed safely.")
