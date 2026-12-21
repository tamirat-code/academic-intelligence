"""Copy legacy SQLite workspace records into a migrated PostgreSQL database.

The source database is opened read-only, backed up with SQLite's backup API,
and never deleted or changed. Import refuses a non-empty PostgreSQL target.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path

from sqlalchemy import func, select, text

from app.db.database import session_scope
from app.db.models import AdvisorNote, Assessment, Cohort, LoginSession, Student, User

TABLES = ("users", "sessions", "cohorts", "students", "assessments", "advisor_notes")
MODEL_BY_TABLE = {
    "users": User,
    "sessions": LoginSession,
    "cohorts": Cohort,
    "students": Student,
    "assessments": Assessment,
    "advisor_notes": AdvisorNote,
}


def _datetime(value: str | None) -> datetime | None:
    if value is None:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _load_row(table: str, row: sqlite3.Row) -> dict:
    values = dict(row)
    if table in {"users", "cohorts", "students", "assessments", "advisor_notes"}:
        values["created_at"] = _datetime(values["created_at"])
    if table == "users":
        values["active"] = bool(values["active"])
    elif table == "sessions":
        values["expires_at"] = _datetime(values["expires_at"])
        values["revoked_at"] = _datetime(values["revoked_at"])
        values["created_at"] = _datetime(values["created_at"])
    elif table == "students":
        values["profile"] = json.loads(values.pop("profile_json"))
        values["updated_at"] = _datetime(values["updated_at"])
    elif table == "assessments":
        values["input_data"] = json.loads(values.pop("input_json"))
        probabilities = values.pop("probabilities_json")
        values["class_probabilities"] = json.loads(probabilities) if probabilities else None
        values["assessment_date"] = date.fromisoformat(values["assessment_date"])
    return values


def _backup(source_path: Path) -> Path:
    suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup_path = source_path.with_name(f"{source_path.name}.{suffix}.bak")
    source = sqlite3.connect(f"file:{source_path}?mode=ro", uri=True)
    target = sqlite3.connect(backup_path)
    try:
        source.backup(target)
        integrity = target.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise RuntimeError(f"SQLite backup integrity check failed: {integrity}")
    finally:
        target.close()
        source.close()
    os.chmod(backup_path, 0o600)
    return backup_path


def migrate(source_path: Path) -> dict:
    if not source_path.is_file():
        raise FileNotFoundError(f"SQLite source does not exist: {source_path}")
    backup_path = _backup(source_path)
    sqlite = sqlite3.connect(f"file:{source_path}?mode=ro", uri=True)
    sqlite.row_factory = sqlite3.Row
    try:
        violations = sqlite.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise RuntimeError(f"SQLite source has {len(violations)} foreign-key violations; import stopped.")
        source_counts = {table: sqlite.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0] for table in TABLES}
        rows = {table: sqlite.execute(f'SELECT * FROM "{table}"').fetchall() for table in TABLES}
    finally:
        sqlite.close()

    backup_db = sqlite3.connect(f"file:{backup_path}?mode=ro", uri=True)
    try:
        backup_counts = {table: backup_db.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0] for table in TABLES}
    finally:
        backup_db.close()
    if source_counts != backup_counts:
        raise RuntimeError(f"SQLite backup verification failed: source={source_counts}, backup={backup_counts}.")

    with session_scope() as session:
        target_counts = {
            table: session.scalar(select(func.count()).select_from(MODEL_BY_TABLE[table])) or 0
            for table in TABLES
        }
        if any(target_counts.values()):
            raise RuntimeError(f"PostgreSQL target is not empty: {target_counts}. Refusing duplicate or conflicting import.")
        try:
            for table in TABLES:
                model = MODEL_BY_TABLE[table]
                session.add_all(model(**_load_row(table, row)) for row in rows[table])
                session.flush()
            session.commit()
        except Exception:
            session.rollback()
            raise

        for table in ("users", "cohorts", "students", "assessments", "advisor_notes"):
            session.execute(
                text("SELECT setval(pg_get_serial_sequence(:table_name, 'id'), COALESCE((SELECT MAX(id) FROM " + table + "), 1), EXISTS (SELECT 1 FROM " + table + "))"),
                {"table_name": table},
            )
        session.commit()
        imported_counts = {
            table: session.scalar(select(func.count()).select_from(MODEL_BY_TABLE[table])) or 0
            for table in TABLES
        }
        if source_counts != imported_counts:
            raise RuntimeError(f"Record-count verification failed: SQLite={source_counts}, PostgreSQL={imported_counts}.")
        orphan_checks = {
            "sessions_without_user": session.scalar(select(func.count()).select_from(LoginSession).outerjoin(User).where(User.id.is_(None))) or 0,
            "cohorts_without_creator": session.scalar(select(func.count()).select_from(Cohort).outerjoin(User, Cohort.created_by == User.id).where(User.id.is_(None))) or 0,
            "students_without_cohort": session.scalar(select(func.count()).select_from(Student).where(Student.cohort_id.is_not(None)).outerjoin(Cohort).where(Cohort.id.is_(None))) or 0,
            "students_without_creator": session.scalar(select(func.count()).select_from(Student).outerjoin(User, Student.created_by == User.id).where(User.id.is_(None))) or 0,
            "students_without_updater": session.scalar(select(func.count()).select_from(Student).outerjoin(User, Student.updated_by == User.id).where(User.id.is_(None))) or 0,
            "assessments_without_student": session.scalar(select(func.count()).select_from(Assessment).outerjoin(Student).where(Student.id.is_(None))) or 0,
            "assessments_without_advisor": session.scalar(select(func.count()).select_from(Assessment).outerjoin(User, Assessment.advisor_id == User.id).where(User.id.is_(None))) or 0,
            "notes_without_assessment": session.scalar(select(func.count()).select_from(AdvisorNote).outerjoin(Assessment).where(Assessment.id.is_(None))) or 0,
            "notes_without_advisor": session.scalar(select(func.count()).select_from(AdvisorNote).outerjoin(User, AdvisorNote.advisor_id == User.id).where(User.id.is_(None))) or 0,
        }
        if any(orphan_checks.values()):
            raise RuntimeError(f"Relationship verification failed: {orphan_checks}.")
    return {"source": str(source_path), "backup": str(backup_path), "counts": imported_counts, "relationship_checks": orphan_checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite-path", type=Path, default=Path("instance/student_intelligence.sqlite3"))
    args = parser.parse_args()
    print(json.dumps(migrate(args.sqlite_path), indent=2))


if __name__ == "__main__":
    main()
