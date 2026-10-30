"""Tests for the FinAgent V1 API endpoints."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_check() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_list_companies() -> None:
    response = client.get("/companies")

    assert response.status_code == 200
    assert response.json() == [
        {
            "id": "airbus",
            "name": "Airbus",
            "industry": "Aerospace and defense",
        },
        {
            "id": "safran",
            "name": "Safran",
            "industry": "Aerospace and defense",
        },
    ]


def test_get_company() -> None:
    response = client.get("/companies/airbus")

    assert response.status_code == 200
    assert response.json()["name"] == "Airbus"
    assert response.json()["headquarters"] == "Leiden, Netherlands"


def test_get_company_is_case_insensitive() -> None:
    response = client.get("/companies/SAFRAN")

    assert response.status_code == 200
    assert response.json()["id"] == "safran"


def test_unknown_company_returns_404() -> None:
    response = client.get("/companies/unknown")

    assert response.status_code == 404
    assert response.json() == {"detail": "Company not found"}
