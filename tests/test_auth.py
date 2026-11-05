"""Private single-user API boundary; no external services or paid calls."""

import sqlite3
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.auth import AuthConfig, auth_store, hash_password, verify_password


PASSWORD = "private research password for testing"


@pytest.fixture
def private_auth(tmp_path, monkeypatch):
    monkeypatch.setenv("FINAGENT_AUTH_ENABLED", "true")
    monkeypatch.setenv("FINAGENT_ENV", "development")
    monkeypatch.setenv("FINAGENT_AUTH_PASSWORD_HASH", hash_password(PASSWORD))
    monkeypatch.setenv("FINAGENT_AUTH_SESSION_SECRET", "test-only-session-secret-with-adequate-length")
    monkeypatch.setenv("FINAGENT_AUTH_DB", str(tmp_path / "sessions.sqlite3"))
    monkeypatch.setenv("FINAGENT_ALLOWED_HOSTS", "testserver")
    monkeypatch.setenv("FINAGENT_AUTH_SECURE_COOKIE", "false")
    yield
    auth_store.cache_clear()


def test_scrypt_password_hash_is_salted_and_verifiable():
    first, second = hash_password(PASSWORD), hash_password(PASSWORD)
    assert first != second
    assert verify_password(PASSWORD, first)
    assert not verify_password("wrong password", first)
    assert PASSWORD not in first


def test_private_routes_documents_downloads_and_openapi_require_session(private_auth):
    client = TestClient(main.app)
    assert client.get("/health").status_code == 200
    for path in ("/companies", "/company-catalog", "/documents", "/documents/fake/file",
                 "/analysis/options", "/analysis/runs/fake", "/reports",
                 "/reports/fake/download", "/conversations", "/models", "/docs",
                 "/openapi.json"):
        assert client.get(path).status_code == 401, path
    assert client.post("/ask", json={"question": "Confidential?"}).status_code == 401
    assert client.post("/reports", json={}).status_code == 401
    assert client.get("/auth/session").json() == {
        "enabled": True, "authenticated": False, "csrf_token": None,
    }


def test_login_session_csrf_logout_and_isolation(private_auth):
    client = TestClient(main.app)
    assert client.post("/auth/login", json={"password": "wrong"}).status_code == 401
    login = client.post("/auth/login", json={"password": PASSWORD})
    assert login.status_code == 200
    cookie = login.headers["set-cookie"]
    assert "HttpOnly" in cookie and "SameSite=lax" in cookie
    assert PASSWORD not in cookie
    csrf = login.json()["csrf_token"]
    assert client.get("/auth/session").json()["csrf_token"] == csrf
    assert client.get("/companies").status_code == 200
    assert TestClient(main.app).get("/companies").status_code == 401
    assert client.post("/conversations").status_code == 403
    assert client.post("/conversations", headers={"X-CSRF-Token": "forged"}).status_code == 403
    created = client.post("/conversations", headers={"X-CSRF-Token": csrf})
    assert created.status_code == 201
    conversation_id = created.json()["id"]
    assert client.get(f"/conversations/{conversation_id}").status_code == 200
    assert client.delete(f"/conversations/{conversation_id}").status_code == 403
    assert client.delete(f"/conversations/{conversation_id}",
                         headers={"X-CSRF-Token": csrf}).status_code == 204
    assert client.post("/auth/logout").status_code == 403
    assert client.post("/auth/logout", headers={"X-CSRF-Token": csrf}).status_code == 204
    assert client.get("/companies").status_code == 401


def test_session_expiry_and_login_throttle(private_auth):
    client = TestClient(main.app)
    for _ in range(5):
        assert client.post("/auth/login", json={"password": "wrong"}).status_code == 401
    assert client.post("/auth/login", json={"password": PASSWORD}).status_code == 429
    store = auth_store(str(AuthConfig.from_environment().database_path))
    store.clear_failures("testclient")
    assert client.post("/auth/login", json={"password": PASSWORD}).status_code == 200
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE auth_sessions SET last_seen_at=?", (int(time.time()) - 13 * 3600,))
    assert client.get("/reports").status_code == 401


def test_all_sensitive_mutations_require_csrf_after_login(private_auth):
    client = TestClient(main.app)
    assert client.post("/auth/login", json={"password": PASSWORD}).status_code == 200
    for path in ("/documents", "/analysis", "/analysis/runs", "/analysis/resolve",
                 "/reports", "/conversations", "/ask"):
        assert client.post(path, json={}).status_code == 403, path
    assert client.get("/documents/fake/file", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403


def test_production_configuration_fails_closed(monkeypatch):
    monkeypatch.setenv("FINAGENT_ENV", "production")
    monkeypatch.setenv("FINAGENT_AUTH_ENABLED", "false")
    with pytest.raises(ValueError, match="requires FINAGENT_AUTH_ENABLED"):
        AuthConfig.from_environment()
    monkeypatch.setenv("FINAGENT_AUTH_ENABLED", "true")
    monkeypatch.delenv("FINAGENT_AUTH_PASSWORD_HASH", raising=False)
    with pytest.raises(ValueError, match="password hash and session secret"):
        AuthConfig.from_environment()


def test_production_requires_https_and_uses_secure_host_cookie(private_auth, monkeypatch):
    monkeypatch.setenv("FINAGENT_ENV", "production")
    monkeypatch.setenv("FINAGENT_AUTH_SECURE_COOKIE", "true")
    assert TestClient(main.app).post("/auth/login", json={"password": PASSWORD}).status_code == 400
    client = TestClient(main.app, base_url="https://testserver")
    response = client.post("/auth/login", json={"password": PASSWORD})
    assert response.status_code == 200
    assert "__Host-finagent_session=" in response.headers["set-cookie"]
    assert "Secure" in response.headers["set-cookie"]
    assert client.get("/companies").status_code == 200


def test_authenticated_source_and_report_downloads_stay_private(
    private_auth, tmp_path,
):
    """The real file routes must enforce the same session boundary as JSON APIs."""
    raw = tmp_path / "raw"
    raw.mkdir()
    source = raw / "source.pdf"
    report = tmp_path / "report.pdf"
    source.write_bytes(b"%PDF-1.4\nsource fixture")
    report.write_bytes(b"%PDF-1.4\nreport fixture")

    class Documents:
        data_root = tmp_path
        store = SimpleNamespace(get=lambda _id: SimpleNamespace(
            raw_path=source,
            document=SimpleNamespace(original_filename="source.pdf"),
        ))

    class Reports:
        def download_path(self, _id):
            return report

    main.app.dependency_overrides[main.get_document_manager] = lambda: Documents()
    main.app.dependency_overrides[main.get_report_manager] = lambda: Reports()
    try:
        client = TestClient(main.app)
        paths = ("/documents/example/file", "/reports/example/download")
        assert all(client.get(path).status_code == 401 for path in paths)
        login = client.post("/auth/login", json={"password": PASSWORD})
        assert login.status_code == 200
        for path, expected in zip(paths, (source, report)):
            response = client.get(path)
            assert response.status_code == 200
            assert response.content == expected.read_bytes()
            assert response.headers["content-type"] == "application/pdf"
            assert response.headers["cache-control"] == "no-store"
            assert client.get(path, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
        assert client.post("/auth/logout", headers={
            "X-CSRF-Token": login.json()["csrf_token"],
        }).status_code == 204
        assert all(client.get(path).status_code == 401 for path in paths)
    finally:
        main.app.dependency_overrides.clear()
