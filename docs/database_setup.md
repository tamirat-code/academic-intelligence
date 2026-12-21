# PostgreSQL database setup

PostgreSQL is the application’s primary and final database. FastAPI uses SQLAlchemy 2.x ORM models and sessions; Alembic owns schema changes; `psycopg` is the PostgreSQL driver. The API refuses to start if `DATABASE_URL` is missing or does not use `postgresql+psycopg://`.

## Install PostgreSQL locally

On Ubuntu/Debian:

```bash
sudo apt update
sudo apt install postgresql postgresql-contrib
sudo systemctl enable --now postgresql
```

Create a local role and project database. Run these commands as a PostgreSQL administrator (the password prompt is interactive):

```bash
sudo -u postgres createuser --pwprompt student_ai
sudo -u postgres createdb --owner=student_ai student_academic_intelligence
```

For tests, create a separate disposable database owned by the same role:

```bash
sudo -u postgres createdb --owner=student_ai student_academic_intelligence_test
sudo -u postgres createdb --owner=student_ai student_academic_intelligence_migrations_test
```

## Configure credentials

Copy the template and edit it with the local credentials. `.env` is ignored by Git; `.env.example` contains placeholders only.

```bash
cp .env.example .env
```

Set `DATABASE_URL` to a SQLAlchemy psycopg URL, for example:

```text
postgresql+psycopg://student_ai:your-local-password@localhost:5432/student_academic_intelligence
```

URL-encode reserved characters in the password. The application does not automatically load `.env`; export its variables in the shell before running commands:

```bash
set -a
. ./.env
set +a
```

Keep `BOOTSTRAP_ADMIN_TOKEN` set only while creating the initial administrator, then remove it from the shell environment. The bootstrap route becomes unavailable after the first account exists.

## Apply and inspect migrations

With `.env` values exported from the project root:

```bash
PYTHONPATH=src .venv/bin/alembic upgrade head
PYTHONPATH=src .venv/bin/alembic current
PYTHONPATH=src .venv/bin/alembic history
```

The initial revision creates `users`, `sessions`, `cohorts`, `students`, `assessments`, and `advisor_notes`, plus their foreign keys, indexes, unique lower-case username/reference/cohort indexes, and outcome/role checks. Downgrade is supported for development and migration testing:

```bash
PYTHONPATH=src .venv/bin/alembic downgrade -1
PYTHONPATH=src .venv/bin/alembic upgrade head
```

Downgrading to `base` drops the workspace tables and their records. Do not use downgrade as a production data cleanup command; back up first.

The API checks PostgreSQL connectivity during startup. It does not create or modify tables at startup; run Alembic before starting FastAPI.

## Preserve records from the former SQLite database

The former file is `instance/student_intelligence.sqlite3`. The migration utility reads it read-only and first creates a timestamped, permission-restricted SQLite backup next to the source. It preserves primary keys and relationships, imports in dependency order, refuses to write into a non-empty PostgreSQL target, resets integer sequences, and compares table counts and relationship integrity. It never deletes the original SQLite database.

Use an empty, Alembic-migrated PostgreSQL database. Then run:

```bash
PYTHONPATH=src .venv/bin/python scripts/migrate_sqlite_to_postgres.py \
  --sqlite-path instance/student_intelligence.sqlite3
```

The utility prints only source/backup paths, counts, and relationship-check totals; it does not print password hashes, session tokens, profiles, or notes. Keep the SQLite source and generated backup until you have reviewed the printed verification and separately confirmed application records in PostgreSQL. The current local SQLite file was inspected during this migration: users, sessions, cohorts, students, assessments, and notes each contained zero records, with no foreign-key violations.

## Run PostgreSQL-backed tests

The database integration fixtures do not use SQLite. They require a dedicated disposable PostgreSQL database. Set the test database URL and a separate Alembic migration test database URL:

```bash
export TEST_DATABASE_URL="postgresql+psycopg://student_ai:your-local-password@localhost:5432/student_academic_intelligence_test"
export ALEMBIC_TEST_DATABASE_URL="postgresql+psycopg://student_ai:your-local-password@localhost:5432/student_academic_intelligence_migrations_test"
PYTHONPATH=src .venv/bin/pytest -q
```

API persistence tests clear workspace tables in that dedicated test database before each test. The Alembic lifecycle test upgrades, downgrades to base, and upgrades again in the database named by `ALEMBIC_TEST_DATABASE_URL`. Never point either variable at a database containing user data.

## Start the application

After migrations and account bootstrap configuration:

```bash
PYTHONPATH=src .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In another terminal, start the frontend as documented in the root README. PostgreSQL must be available before FastAPI starts. Local research predictions continue loading the existing saved ML pipelines; this database change does not alter or retrain them.

## Current limits

SQLite-to-PostgreSQL import is a one-time empty-target tool, not continuous replication or automatic schema conversion. It intentionally preserves old records as-is and does not re-hash passwords or re-run predictions. Production use still needs managed secret storage, encrypted transport and backups, database least-privilege roles, retention rules, access auditing, and an institution-approved privacy review.
