"""SQLAlchemy engine and session helpers for PostgreSQL."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterator

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker
from alembic.config import Config
from alembic.script import ScriptDirectory

from app.core.config import get_settings


def _database_url() -> str:
    url = get_settings().database_url
    if not url:
        raise RuntimeError("DATABASE_URL must be configured with PostgreSQL connection credentials.")
    if not url.startswith("postgresql+psycopg://"):
        raise RuntimeError("DATABASE_URL must use the psycopg PostgreSQL driver (postgresql+psycopg://...).")
    parsed_url = make_url(url)
    if "@" in (parsed_url.host or ""):
        raise RuntimeError(
            "DATABASE_URL appears malformed: URL-encode reserved characters in the database "
            "username or password (for example, replace @ with %40)."
        )
    return url


@lru_cache(maxsize=4)
def _engine_for_url(url: str) -> Engine:
    return create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=10, future=True)


@lru_cache(maxsize=4)
def _session_factory_for_url(url: str) -> sessionmaker[Session]:
    return sessionmaker(bind=_engine_for_url(url), autoflush=False, expire_on_commit=False)


def get_engine() -> Engine:
    return _engine_for_url(_database_url())


def get_session_factory() -> sessionmaker[Session]:
    return _session_factory_for_url(_database_url())


def get_session() -> Iterator[Session]:
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


def session_scope() -> Session:
    """Return a session; callers must close it or use it as a context manager."""
    return get_session_factory()()


def verify_database_connection() -> None:
    project_root = Path(__file__).resolve().parents[2]
    expected_heads = set(ScriptDirectory.from_config(Config(str(project_root / "alembic.ini"))).get_heads())
    with get_engine().connect() as connection:
        connection.execute(text("SELECT 1"))
        try:
            revisions = set(connection.execute(text("SELECT version_num FROM alembic_version")).scalars().all())
        except Exception as exc:
            raise RuntimeError("PostgreSQL schema is not initialized; run `alembic upgrade head` before startup.") from exc
        if revisions != expected_heads:
            raise RuntimeError(f"Database migrations are at {sorted(revisions)!r}; expected Alembic heads {sorted(expected_heads)!r}. Run `alembic upgrade head` before startup.")
