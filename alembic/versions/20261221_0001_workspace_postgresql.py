"""Create the PostgreSQL academic workspace schema.

Revision ID: 20261221_0001
Revises:
Create Date: 2026-12-21
"""

from __future__ import annotations

from typing import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "20261221_0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("username", sa.String(length=64), nullable=False),
        sa.Column("password_hash", sa.String(length=512), nullable=False),
        sa.Column("role", sa.String(length=20), nullable=False),
        sa.Column("active", sa.Boolean(), server_default=sa.text("true"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("role IN ('advisor', 'administrator')", name="ck_users_role"),
    )
    op.create_index("ix_users_username_lower", "users", [sa.text("lower(username)")], unique=True)

    op.create_table(
        "sessions",
        sa.Column("token_hash", sa.String(length=64), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_sessions_user_id", "sessions", ["user_id"])

    op.create_table(
        "cohorts",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("academic_year", sa.String(length=30), nullable=False),
        sa.Column("department", sa.String(length=120), nullable=False),
        sa.Column("created_by", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_cohorts_name_lower", "cohorts", [sa.text("lower(name)")], unique=True)

    op.create_table(
        "students",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("reference_code", sa.String(length=80), nullable=False),
        sa.Column("cohort_id", sa.Integer(), sa.ForeignKey("cohorts.id", ondelete="SET NULL")),
        sa.Column("profile", sa.JSON(), server_default=sa.text("'{}'"), nullable=False),
        sa.Column("created_by", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("updated_by", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_students_reference_code_lower", "students", [sa.text("lower(reference_code)")], unique=True)
    op.create_index("ix_students_cohort_id", "students", ["cohort_id"])

    op.create_table(
        "assessments",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("student_id", sa.Integer(), sa.ForeignKey("students.id", ondelete="CASCADE"), nullable=False),
        sa.Column("advisor_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("scenario", sa.String(length=20), nullable=False),
        sa.Column("input_json", sa.JSON(), nullable=False),
        sa.Column("predicted_class", sa.String(length=20), nullable=False),
        sa.Column("model_name", sa.String(length=100), nullable=False),
        sa.Column("model_version", sa.String(length=100), nullable=False),
        sa.Column("artifact_id", sa.String(length=64), nullable=False),
        sa.Column("probabilities_json", sa.JSON()),
        sa.Column("assessment_date", sa.Date(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("scenario IN ('admission', 'first_semester')", name="ck_assessments_scenario"),
        sa.CheckConstraint("predicted_class IN ('Dropout', 'Enrolled', 'Graduate')", name="ck_assessments_outcome"),
    )
    op.create_index("ix_assessments_student_date", "assessments", ["student_id", "assessment_date"])
    op.create_index("ix_assessments_scenario_date", "assessments", ["scenario", "assessment_date"])

    op.create_table(
        "advisor_notes",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("assessment_id", sa.Integer(), sa.ForeignKey("assessments.id", ondelete="CASCADE"), nullable=False),
        sa.Column("advisor_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("body", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("length(trim(body)) > 0", name="ck_advisor_notes_nonempty"),
    )
    op.create_index("ix_advisor_notes_assessment_id", "advisor_notes", ["assessment_id"])


def downgrade() -> None:
    op.drop_index("ix_advisor_notes_assessment_id", table_name="advisor_notes")
    op.drop_table("advisor_notes")
    op.drop_index("ix_assessments_scenario_date", table_name="assessments")
    op.drop_index("ix_assessments_student_date", table_name="assessments")
    op.drop_table("assessments")
    op.drop_index("ix_students_cohort_id", table_name="students")
    op.drop_index("ix_students_reference_code_lower", table_name="students")
    op.drop_table("students")
    op.drop_index("ix_cohorts_name_lower", table_name="cohorts")
    op.drop_table("cohorts")
    op.drop_index("ix_sessions_user_id", table_name="sessions")
    op.drop_table("sessions")
    op.drop_index("ix_users_username_lower", table_name="users")
    op.drop_table("users")
