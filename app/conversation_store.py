"""Small SQLite store for completed chat exchanges (never provider/tool payloads)."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.models import AskResponse, ConversationDetail, ConversationMessage, ConversationSummary
from app.model_catalog import configured_default

DEFAULT_CONVERSATION_DATABASE = Path(os.getenv(
    "FINAGENT_CONVERSATION_DATABASE", "data/state/conversations.sqlite3"
))
MAX_CONTEXT_EXCHANGES = 6
MAX_CONTEXT_BYTES = 12000
MAX_CONTEXT_ITEM_BYTES = 3000
TURN_LEASE = timedelta(hours=1)


class ConversationNotFoundError(Exception):
    pass


class ConversationConflictError(Exception):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ConversationStore:
    def __init__(self, path: Path | None = None):
        self.path = Path(path or os.getenv(
            "FINAGENT_CONVERSATION_DATABASE", str(DEFAULT_CONVERSATION_DATABASE)
        ))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    revision INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    sequence INTEGER NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    sources_json TEXT,
                    tool_trace_json TEXT,
                    report_job_json TEXT,
                    model_used TEXT,
                    reasoning_effort_used TEXT,
                    created_at TEXT NOT NULL,
                    UNIQUE(conversation_id, sequence)
                );
                CREATE INDEX IF NOT EXISTS messages_conversation_sequence
                    ON messages(conversation_id, sequence);
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(messages)")}
            if "report_job_json" not in columns:
                db.execute("ALTER TABLE messages ADD COLUMN report_job_json TEXT")
            if "model_used" not in columns:
                db.execute("ALTER TABLE messages ADD COLUMN model_used TEXT")
            if "reasoning_effort_used" not in columns:
                db.execute("ALTER TABLE messages ADD COLUMN reasoning_effort_used TEXT")
            conversation_columns = {row["name"] for row in db.execute("PRAGMA table_info(conversations)")}
            if "model_id" not in conversation_columns:
                db.execute("ALTER TABLE conversations ADD COLUMN model_id TEXT")
            if "reasoning_effort" not in conversation_columns:
                db.execute("ALTER TABLE conversations ADD COLUMN reasoning_effort TEXT")
            if "active_turn_id" not in conversation_columns:
                db.execute("ALTER TABLE conversations ADD COLUMN active_turn_id TEXT")
            if "active_turn_started_at" not in conversation_columns:
                db.execute("ALTER TABLE conversations ADD COLUMN active_turn_started_at TEXT")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=10000")
        return db

    @staticmethod
    def _validate_id(conversation_id: str) -> str:
        try:
            return str(uuid.UUID(conversation_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ConversationNotFoundError() from exc

    def create(self, title: str = "New conversation", model_id: str | None = None,
               reasoning_effort: str | None = None) -> ConversationSummary:
        conversation_id = str(uuid.uuid4())
        now = _now()
        with self._connect() as db:
            db.execute("INSERT INTO conversations (id,title,created_at,updated_at,revision,model_id,reasoning_effort) "
                       "VALUES (?, ?, ?, ?, 0, ?, ?)",
                       (conversation_id, title, now, now, model_id, reasoning_effort))
        return ConversationSummary(id=conversation_id, title=title,
                                   created_at=now, updated_at=now, message_count=0,
                                   model=model_id or configured_default(),
                                   reasoning_effort=reasoning_effort)

    def list(self) -> list[ConversationSummary]:
        with self._connect() as db:
            rows = db.execute("""
                SELECT c.*, COUNT(m.id) AS message_count FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                GROUP BY c.id ORDER BY c.updated_at DESC, c.id DESC
            """).fetchall()
        return [ConversationSummary(**{**dict(row), "model": row["model_id"] or configured_default(),
                                       "reasoning_effort": row["reasoning_effort"]})
                for row in rows]

    def get(self, conversation_id: str) -> ConversationDetail:
        conversation_id = self._validate_id(conversation_id)
        with self._connect() as db:
            row = db.execute("SELECT * FROM conversations WHERE id=?", (conversation_id,)).fetchone()
            if row is None:
                raise ConversationNotFoundError()
            messages = db.execute("SELECT * FROM messages WHERE conversation_id=? ORDER BY sequence",
                                  (conversation_id,)).fetchall()
        parsed = []
        for message in messages:
            try:
                sources = json.loads(message["sources_json"] or "[]")
                trace = json.loads(message["tool_trace_json"]) if message["tool_trace_json"] else None
                parsed.append(ConversationMessage(
                    id=message["id"], sequence=message["sequence"], role=message["role"],
                    content=message["content"], created_at=message["created_at"],
                    sources=sources, tool_trace=trace,
                    report_job=json.loads(message["report_job_json"])
                    if message["report_job_json"] else None,
                    model_used=message["model_used"],
                    reasoning_effort_used=message["reasoning_effort_used"],
                ))
            except (ValueError, TypeError):
                # A malformed historical row must not become model context.
                continue
        return ConversationDetail(id=row["id"], title=row["title"],
                                  created_at=row["created_at"], updated_at=row["updated_at"],
                                  message_count=len(parsed), messages=parsed,
                                  model=row["model_id"] or configured_default(),
                                  reasoning_effort=row["reasoning_effort"])

    def selected_model(self, conversation_id: str) -> str:
        return self.selected_settings(conversation_id)[0]

    def selected_settings(self, conversation_id: str) -> tuple[str, str | None]:
        conversation_id = self._validate_id(conversation_id)
        with self._connect() as db:
            row = db.execute("SELECT model_id, reasoning_effort FROM conversations WHERE id=?",
                             (conversation_id,)).fetchone()
        if row is None:
            raise ConversationNotFoundError()
        return row["model_id"] or configured_default(), row["reasoning_effort"]

    def set_model(self, conversation_id: str, model_id: str | None,
                  reasoning_effort: str | None = None) -> ConversationSummary:
        conversation_id = self._validate_id(conversation_id)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT active_turn_id FROM conversations WHERE id=?",
                             (conversation_id,)).fetchone()
            if row is None:
                raise ConversationNotFoundError()
            if row["active_turn_id"]:
                raise ConversationConflictError()
            cursor = db.execute("UPDATE conversations SET model_id=?,reasoning_effort=?,updated_at=? WHERE id=?",
                                (model_id, reasoning_effort, _now(), conversation_id))
            if not cursor.rowcount:
                raise ConversationNotFoundError()
        return next(item for item in self.list() if item.id == conversation_id)

    def snapshot(self, conversation_id: str) -> tuple[int, list[dict[str, str]]]:
        """Capture a bounded, completed history and revision before provider work."""
        conversation_id = self._validate_id(conversation_id)
        with self._connect() as db:
            row = db.execute("SELECT revision FROM conversations WHERE id=?", (conversation_id,)).fetchone()
            if row is None:
                raise ConversationNotFoundError()
            rows = db.execute("""SELECT role, content, sources_json, tool_trace_json FROM messages WHERE conversation_id=?
                               ORDER BY sequence DESC LIMIT ?""",
                              (conversation_id, MAX_CONTEXT_EXCHANGES * 2)).fetchall()
        history: list[dict[str, str]] = []
        remaining = MAX_CONTEXT_BYTES
        for index in range(0, len(rows) - 1, 2):
            assistant, user = rows[index], rows[index + 1]
            if (assistant["role"] != "assistant" or user["role"] != "user"
                    or not all(isinstance(row["content"], str) and row["content"].strip()
                               for row in (assistant, user))):
                continue
            try:
                # Do not pass a damaged persisted assistant record back to the model.
                ConversationMessage(
                    id="history", sequence=0, role="assistant", content=assistant["content"],
                    created_at="history", sources=json.loads(assistant["sources_json"] or "[]"),
                    tool_trace=json.loads(assistant["tool_trace_json"])
                    if assistant["tool_trace_json"] else None,
                )
            except (ValueError, TypeError):
                continue
            pair = []
            for role, content in (("user", user["content"]), ("assistant", assistant["content"])):
                encoded = content.encode("utf-8")[:MAX_CONTEXT_ITEM_BYTES]
                pair.append((role, encoded, encoded.decode("utf-8", errors="ignore")))
            pair_bytes = sum(len(item[1]) for item in pair)
            if pair_bytes > remaining:
                break
            history[0:0] = [{"role": role, "content": content} for role, _, content in pair]
            remaining -= pair_bytes
        return row["revision"], history

    def begin_turn(self, conversation_id: str) -> tuple[str, int, list[dict[str, str]], str, str | None]:
        """Reserve a turn before provider/tools run, across workers and requests."""
        conversation_id = self._validate_id(conversation_id)
        now = datetime.now(timezone.utc)
        turn_id = str(uuid.uuid4())
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT revision, model_id, reasoning_effort, active_turn_id, "
                "active_turn_started_at FROM conversations WHERE id=?", (conversation_id,)
            ).fetchone()
            if row is None:
                raise ConversationNotFoundError()
            started = row["active_turn_started_at"]
            if (row["active_turn_id"] and started
                    and now - datetime.fromisoformat(started) < TURN_LEASE):
                raise ConversationConflictError()
            db.execute(
                "UPDATE conversations SET active_turn_id=?,active_turn_started_at=? WHERE id=?",
                (turn_id, now.isoformat(), conversation_id),
            )
            revision, model, effort = row["revision"], row["model_id"], row["reasoning_effort"]
        try:
            _, history = self.snapshot(conversation_id)
        except Exception:
            self.release_turn(conversation_id, turn_id)
            raise
        return turn_id, revision, history, model or configured_default(), effort

    def release_turn(self, conversation_id: str, turn_id: str) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE conversations SET active_turn_id=NULL,active_turn_started_at=NULL "
                "WHERE id=? AND active_turn_id=?", (conversation_id, turn_id)
            )

    def append_exchange(self, conversation_id: str, revision: int, question: str,
                        answer: AskResponse, *, turn_id: str | None = None) -> None:
        conversation_id = self._validate_id(conversation_id)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT revision, title, active_turn_id FROM conversations WHERE id=?",
                             (conversation_id,)).fetchone()
            if row is None:
                raise ConversationNotFoundError()
            if row["revision"] != revision or row["active_turn_id"] != turn_id:
                raise ConversationConflictError()
            now = _now()
            sequence = revision * 2 + 1
            db.execute("""INSERT INTO messages
                       (id, conversation_id, sequence, role, content, created_at)
                       VALUES (?, ?, ?, 'user', ?, ?)""",
                       (str(uuid.uuid4()), conversation_id, sequence, question, now))
            db.execute("""INSERT INTO messages
                       (id, conversation_id, sequence, role, content, sources_json,
                        tool_trace_json, report_job_json, model_used, reasoning_effort_used, created_at)
                       VALUES (?, ?, ?, 'assistant', ?, ?, ?, ?, ?, ?, ?)""",
                       (str(uuid.uuid4()), conversation_id, sequence + 1, answer.answer,
                        json.dumps([source.model_dump(mode="json") for source in answer.sources]),
                        json.dumps([step.model_dump(mode="json") for step in answer.tool_trace])
                        if answer.tool_trace is not None else None,
                        answer.report_job.model_dump_json() if answer.report_job else None,
                        answer.model_used, answer.reasoning_effort_used, now))
            title = row["title"]
            if revision == 0 and title == "New conversation":
                title = question.strip().replace("\n", " ")[:80] or title
            db.execute("UPDATE conversations SET revision=revision+1, title=?, updated_at=?, "
                       "active_turn_id=NULL, active_turn_started_at=NULL WHERE id=?",
                       (title, now, conversation_id))

    def rename(self, conversation_id: str, title: str) -> ConversationSummary:
        conversation_id = self._validate_id(conversation_id)
        title = title.strip()
        if not title:
            raise ValueError("A title is required")
        with self._connect() as db:
            cursor = db.execute("UPDATE conversations SET title=?, updated_at=? WHERE id=?",
                                (title, _now(), conversation_id))
            if not cursor.rowcount:
                raise ConversationNotFoundError()
        return next(item for item in self.list() if item.id == conversation_id)

    def delete(self, conversation_id: str) -> None:
        conversation_id = self._validate_id(conversation_id)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT active_turn_id FROM conversations WHERE id=?",
                             (conversation_id,)).fetchone()
            if row is None:
                raise ConversationNotFoundError()
            if row["active_turn_id"]:
                raise ConversationConflictError()
            cursor = db.execute("DELETE FROM conversations WHERE id=?", (conversation_id,))
            if not cursor.rowcount:
                raise ConversationNotFoundError()
