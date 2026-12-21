"""Alembic lifecycle tests against a dedicated disposable PostgreSQL database."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect


def test_upgrade_downgrade_and_upgrade_again(monkeypatch):
    database_url = os.getenv("ALEMBIC_TEST_DATABASE_URL", "").strip()
    if not database_url.startswith("postgresql+psycopg://"):
        pytest.skip("Set ALEMBIC_TEST_DATABASE_URL to a separate disposable PostgreSQL database.")
    monkeypatch.setenv("DATABASE_URL", database_url)
    project_root = Path(__file__).resolve().parents[1]
    config = Config(str(project_root / "alembic.ini"))

    command.downgrade(config, "base")
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    expected_tables = {"users", "sessions", "cohorts", "students", "assessments", "advisor_notes"}
    with engine.connect() as connection:
        assert expected_tables.issubset(set(inspect(connection).get_table_names()))
        version = connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one()
        assert version == "20261221_0001"
    engine.dispose()

    command.downgrade(config, "base")
    engine = create_engine(database_url)
    with engine.connect() as connection:
        assert not expected_tables.intersection(set(inspect(connection).get_table_names()))
    engine.dispose()

    command.upgrade(config, "head")
    engine = create_engine(database_url)
    with engine.connect() as connection:
        assert expected_tables.issubset(set(inspect(connection).get_table_names()))
    engine.dispose()
