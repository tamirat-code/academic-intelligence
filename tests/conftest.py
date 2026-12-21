"""PostgreSQL-only database fixtures for persistence tests."""

from __future__ import annotations

import os

import pytest
from sqlalchemy import text

from app.db.database import get_engine
from app.db.models import Base


@pytest.fixture
def postgres_database(monkeypatch):
    database_url = os.getenv("TEST_DATABASE_URL", "").strip()
    if not database_url.startswith("postgresql+psycopg://"):
        pytest.skip("Set TEST_DATABASE_URL to a dedicated disposable PostgreSQL test database.")
    monkeypatch.setenv("DATABASE_URL", database_url)
    engine = get_engine()
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE IF NOT EXISTS alembic_version (version_num VARCHAR(32) PRIMARY KEY)"))
        connection.execute(text("DELETE FROM alembic_version"))
        connection.execute(text("INSERT INTO alembic_version(version_num) VALUES ('20261221_0001')"))
        connection.execute(text("TRUNCATE advisor_notes, assessments, students, cohorts, sessions, users RESTART IDENTITY CASCADE"))
    yield database_url
    with engine.begin() as connection:
        connection.execute(text("TRUNCATE advisor_notes, assessments, students, cohorts, sessions, users RESTART IDENTITY CASCADE"))
