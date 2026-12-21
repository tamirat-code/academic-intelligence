"""Persistence and role workflow tests use isolated PostgreSQL and synthetic inputs."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from app.main import app
from tests.test_api import admission_payload, first_semester_payload
from app.db.database import session_scope
from app.db.models import User
from sqlalchemy.exc import IntegrityError


class Client:
    def request(self, method, path, **kwargs):
        async def send():
            async with app.router.lifespan_context(app):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    return await client.request(method, path, **kwargs)
        return asyncio.run(send())


@pytest.fixture
def client(postgres_database, monkeypatch):
    monkeypatch.setenv("BOOTSTRAP_ADMIN_TOKEN", "integration-test-bootstrap-token-123")
    return Client()


def auth_headers(client, role="advisor"):
    if role == "administrator":
        boot = client.request("POST", "/api/v1/auth/bootstrap", json={
            "bootstrap_token": "integration-test-bootstrap-token-123", "username": "admin", "password": "correct horse battery staple 27"
        })
        assert boot.status_code == 201, boot.text
        return {"Authorization": f"Bearer {boot.json()['access_token']}"}
    admin = auth_headers(client, "administrator")
    made = client.request("POST", "/api/v1/auth/users", headers=admin, json={
        "username": "advisor", "password": "advisor secure passphrase 2026"
    })
    assert made.status_code == 201, made.text
    login = client.request("POST", "/api/v1/auth/login", json={
        "username": "advisor", "password": "advisor secure passphrase 2026"
    })
    assert login.status_code == 200, login.text
    return {"Authorization": f"Bearer {login.json()['access_token']}"}


def test_login_student_profile_assessments_notes_and_history(client):
    headers = auth_headers(client)
    assert client.request("GET", "/api/v1/auth/me", headers=headers).json()["role"] == "advisor"
    created = client.request("POST", "/api/v1/students", headers=headers, json={
        "reference_code": "STU-2046", "profile": {"program": "Biology", "year": 1}
    })
    assert created.status_code == 201, created.text
    student_id = created.json()["id"]
    assert client.request("GET", "/api/v1/students", headers=headers, params={"q": "2046"}).json()[0]["reference_code"] == "STU-2046"
    updated = client.request("PUT", f"/api/v1/students/{student_id}", headers=headers, json={
        "reference_code": "STU-2046", "profile": {"program": "Biology", "year": 2}
    })
    assert updated.status_code == 200
    admission = client.request("POST", f"/api/v1/students/{student_id}/assessments", headers=headers, json={
        "scenario": "admission", "input": admission_payload(), "assessment_date": "2026-12-21", "advisor_observation": "Discuss course transition and available support."
    })
    assert admission.status_code == 201, admission.text
    assert admission.json()["input"] == admission_payload()
    assert admission.json()["notes"][0]["body"].startswith("Discuss")
    first = client.request("POST", f"/api/v1/students/{student_id}/assessments", headers=headers, json={
        "scenario": "first_semester", "input": first_semester_payload(), "assessment_date": "2026-12-21"
    })
    assert first.status_code == 201, first.text
    assert first.json()["scenario"] == "first_semester"
    history = client.request("GET", f"/api/v1/students/{student_id}/assessments", headers=headers)
    assert len(history.json()) == 2
    note = client.request("POST", f"/api/v1/assessments/{admission.json()['id']}/notes", headers=headers, json={"body": "Follow-up recorded independently."})
    assert note.status_code == 201 and len(note.json()["notes"]) == 2


def test_admin_cohorts_analytics_export_and_role_controls(client):
    admin = auth_headers(client, "administrator")
    advisor_create = client.request("POST", "/api/v1/auth/users", headers=admin, json={
        "username": "advisor2", "password": "another secure passphrase 2026"
    })
    assert advisor_create.status_code == 201
    advisor_login = client.request("POST", "/api/v1/auth/login", json={"username": "advisor2", "password": "another secure passphrase 2026"})
    advisor = {"Authorization": f"Bearer {advisor_login.json()['access_token']}"}
    assert client.request("POST", "/api/v1/cohorts", headers=advisor, json={"name": "Science 2026", "academic_year": "2026/27", "department": "Science"}).status_code == 403
    cohort = client.request("POST", "/api/v1/cohorts", headers=admin, json={"name": "Science 2026", "academic_year": "2026/27", "department": "Science"})
    assert cohort.status_code == 201, cohort.text
    duplicate_cohort = client.request("POST", "/api/v1/cohorts", headers=admin, json={"name": "science 2026", "academic_year": "2027/28", "department": "Science"})
    assert duplicate_cohort.status_code == 409
    student = client.request("POST", "/api/v1/students", headers=advisor, json={"reference_code": "SCI-001", "cohort_id": cohort.json()["id"]})
    assert student.status_code == 201
    duplicate_student = client.request("POST", "/api/v1/students", headers=advisor, json={"reference_code": "sci-001"})
    assert duplicate_student.status_code == 409
    assessment = client.request("POST", f"/api/v1/students/{student.json()['id']}/assessments", headers=advisor, json={
        "scenario": "admission", "input": admission_payload(), "assessment_date": "2026-12-21"
    })
    assert assessment.status_code == 201
    analytics = client.request("GET", "/api/v1/analytics", headers=admin)
    assert analytics.status_code == 200
    assert analytics.json()["total_students"] == 1
    assert analytics.json()["assessment_count"] == 1
    assert sum(analytics.json()["prediction_distribution"].values()) == 1
    exported = client.request("GET", "/api/v1/assessments/export.csv", headers=admin)
    assert exported.status_code == 200 and "SCI-001" in exported.text
    assert client.request("GET", "/api/v1/analytics", headers=advisor).status_code == 403


def test_auth_rejects_bad_credentials_duplicate_bootstrap_and_missing_token(client):
    assert client.request("GET", "/api/v1/students").status_code == 401
    assert client.request("POST", "/api/v1/auth/login", json={"username": "nope", "password": "wrong"}).status_code == 401
    auth_headers(client, "administrator")
    duplicate = client.request("POST", "/api/v1/auth/bootstrap", json={
        "bootstrap_token": "integration-test-bootstrap-token-123", "username": "second", "password": "second administrator passphrase 2026"
    })
    assert duplicate.status_code == 409


def test_logout_revokes_a_session(client):
    headers = auth_headers(client, "administrator")
    response = client.request("POST", "/api/v1/auth/logout", headers=headers)
    assert response.status_code == 204
    assert client.request("GET", "/api/v1/auth/me", headers=headers).status_code == 401


def test_postgres_role_check_constraint_rejects_invalid_role(postgres_database):
    with session_scope() as session:
        session.add(User(username="not-a-real-role", password_hash="test", role="student"))
        with pytest.raises(IntegrityError):
            session.commit()
