"""Single-user, server-side sessions for private FinAgent deployments."""

from __future__ import annotations

import getpass
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

SESSION_TTL_SECONDS = 7 * 24 * 3600
IDLE_TTL_SECONDS = 12 * 3600
LOGIN_WINDOW_SECONDS = 15 * 60
MAX_LOGIN_FAILURES = 5
_SCHEMA_LOCK = threading.Lock()
_HASH_PATTERN = re.compile(r"^scrypt\$32768\$8\$1\$[0-9a-f]{32}\$[0-9a-f]{64}$")


def hash_password(password: str) -> str:
    """Generate the deploy-time password hash; never store plaintext."""
    if len(password) < 14:
        raise ValueError("Use a password of at least 14 characters")
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=32768, r=8, p=1,
                            dklen=32, maxmem=64 * 1024 * 1024)
    return f"scrypt$32768$8$1${salt.hex()}${digest.hex()}"


def verify_password(password: str, encoded: str) -> bool:
    if not _HASH_PATTERN.fullmatch(encoded) or len(password) > 1024:
        return False
    _, n, r, p, salt, expected = encoded.split("$")
    digest = hashlib.scrypt(password.encode("utf-8"), salt=bytes.fromhex(salt),
                            n=int(n), r=int(r), p=int(p), dklen=32,
                            maxmem=64 * 1024 * 1024)
    return hmac.compare_digest(digest, bytes.fromhex(expected))


@dataclass(frozen=True)
class AuthConfig:
    enabled: bool
    secure_cookie: bool
    password_hash: str
    session_secret: bytes
    database_path: Path
    allowed_hosts: frozenset[str]

    @classmethod
    def from_environment(cls) -> "AuthConfig":
        environment = os.getenv("FINAGENT_ENV", "development").strip().lower()
        if environment not in {"development", "production"}:
            raise ValueError("FINAGENT_ENV must be development or production")
        production = environment == "production"
        raw_enabled = os.getenv("FINAGENT_AUTH_ENABLED")
        if raw_enabled is not None and raw_enabled.strip().lower() not in {"1", "true", "yes", "0", "false", "no"}:
            raise ValueError("FINAGENT_AUTH_ENABLED must be true or false")
        enabled = production if raw_enabled is None else raw_enabled.strip().lower() in {"1", "true", "yes"}
        if production and not enabled:
            raise ValueError("Production requires FINAGENT_AUTH_ENABLED=true")
        raw_secure = os.getenv("FINAGENT_AUTH_SECURE_COOKIE", "true" if production else "false").strip().lower()
        if raw_secure not in {"1", "true", "yes", "0", "false", "no"}:
            raise ValueError("FINAGENT_AUTH_SECURE_COOKIE must be true or false")
        secure_cookie = raw_secure in {"1", "true", "yes"}
        if production and not secure_cookie:
            raise ValueError("Production requires secure auth cookies")
        password_hash = os.getenv("FINAGENT_AUTH_PASSWORD_HASH", "")
        secret = os.getenv("FINAGENT_AUTH_SESSION_SECRET", "")
        hosts = frozenset(part.strip().lower() for part in os.getenv("FINAGENT_ALLOWED_HOSTS", "").split(",") if part.strip())
        if enabled and (not _HASH_PATTERN.fullmatch(password_hash) or len(secret) < 32):
            raise ValueError("Authentication requires a valid password hash and session secret")
        if production and not hosts:
            raise ValueError("Production requires FINAGENT_ALLOWED_HOSTS")
        return cls(enabled, secure_cookie, password_hash, secret.encode("utf-8"),
                   Path(os.getenv("FINAGENT_AUTH_DB", "data/state/auth_sessions.sqlite3")), hosts)

    @property
    def cookie_name(self) -> str:
        return "__Host-finagent_session" if self.secure_cookie else "finagent_session"


class AuthStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout=10000")
        return connection

    def initialize(self) -> None:
        with _SCHEMA_LOCK:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as db:
                for attempt in range(8):
                    try:
                        db.execute("PRAGMA journal_mode=WAL")
                        break
                    except sqlite3.OperationalError as exc:
                        if "locked" not in str(exc).lower() or attempt == 7:
                            raise
                        time.sleep(0.05 * (attempt + 1))
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS auth_sessions (
                        token_hash TEXT PRIMARY KEY,
                        created_at INTEGER NOT NULL,
                        last_seen_at INTEGER NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS auth_attempts (
                        client_id TEXT PRIMARY KEY,
                        failures INTEGER NOT NULL,
                        window_start INTEGER NOT NULL
                    );
                """)

    @staticmethod
    def _digest(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def create(self) -> str:
        token = secrets.token_urlsafe(32)
        now = int(time.time())
        with self._connect() as db:
            db.execute("DELETE FROM auth_sessions WHERE created_at<? OR last_seen_at<?",
                       (now - SESSION_TTL_SECONDS, now - IDLE_TTL_SECONDS))
            db.execute("INSERT INTO auth_sessions VALUES(?,?,?)", (self._digest(token), now, now))
        return token

    def valid(self, token: str | None) -> bool:
        if not token or len(token) > 200:
            return False
        digest, now = self._digest(token), int(time.time())
        with self._connect() as db:
            row = db.execute("SELECT created_at,last_seen_at FROM auth_sessions WHERE token_hash=?",
                             (digest,)).fetchone()
            if row is None:
                return False
            if now - row["created_at"] >= SESSION_TTL_SECONDS or now - row["last_seen_at"] >= IDLE_TTL_SECONDS:
                db.execute("DELETE FROM auth_sessions WHERE token_hash=?", (digest,))
                return False
            if now - row["last_seen_at"] >= 60:
                db.execute("UPDATE auth_sessions SET last_seen_at=? WHERE token_hash=?", (now, digest))
        return True

    def revoke(self, token: str | None) -> None:
        if token and len(token) <= 200:
            with self._connect() as db:
                db.execute("DELETE FROM auth_sessions WHERE token_hash=?", (self._digest(token),))

    def login_blocked(self, client_id: str) -> bool:
        now = int(time.time())
        with self._connect() as db:
            row = db.execute("SELECT failures,window_start FROM auth_attempts WHERE client_id=?",
                             (client_id,)).fetchone()
        return bool(row and now - row["window_start"] < LOGIN_WINDOW_SECONDS
                    and row["failures"] >= MAX_LOGIN_FAILURES)

    def failed_login(self, client_id: str) -> None:
        now = int(time.time())
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT failures,window_start FROM auth_attempts WHERE client_id=?",
                             (client_id,)).fetchone()
            failures = row["failures"] + 1 if row and now - row["window_start"] < LOGIN_WINDOW_SECONDS else 1
            start = row["window_start"] if row and now - row["window_start"] < LOGIN_WINDOW_SECONDS else now
            db.execute("INSERT OR REPLACE INTO auth_attempts VALUES(?,?,?)",
                       (client_id, failures, start))

    def clear_failures(self, client_id: str) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM auth_attempts WHERE client_id=?", (client_id,))


@lru_cache(maxsize=8)
def auth_store(path: str) -> AuthStore:
    store = AuthStore(Path(path))
    store.initialize()
    return store


def csrf_token(secret: bytes, session_token: str) -> str:
    return hmac.new(secret, session_token.encode("utf-8"), hashlib.sha256).hexdigest()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="FinAgent authentication setup")
    parser.add_argument("command", choices=["hash-password"])
    parser.parse_args()
    print(hash_password(getpass.getpass("Private FinAgent password: ")))
