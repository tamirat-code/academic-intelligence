"""SQLAlchemy ORM schema for workspace users, records, and predictions."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

from sqlalchemy import Boolean, CheckConstraint, Date, DateTime, ForeignKey, Index, Integer, JSON, String, Text, func, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint("role IN ('advisor', 'administrator')", name="ck_users_role"),
        Index("ix_users_username_lower", text("lower(username)"), unique=True),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(64), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(512), nullable=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default="true")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, server_default=func.now())

    sessions: Mapped[list["LoginSession"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    created_cohorts: Mapped[list["Cohort"]] = relationship(back_populates="creator")
    created_students: Mapped[list["Student"]] = relationship(foreign_keys="Student.created_by", back_populates="creator")
    updated_students: Mapped[list["Student"]] = relationship(foreign_keys="Student.updated_by", back_populates="updater")
    assessments: Mapped[list["Assessment"]] = relationship(back_populates="advisor")
    notes: Mapped[list["AdvisorNote"]] = relationship(back_populates="advisor")


class LoginSession(Base):
    __tablename__ = "sessions"

    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, server_default=func.now())

    user: Mapped[User] = relationship(back_populates="sessions")


class Cohort(Base):
    __tablename__ = "cohorts"
    __table_args__ = (Index("ix_cohorts_name_lower", text("lower(name)"), unique=True),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    academic_year: Mapped[str] = mapped_column(String(30), nullable=False)
    department: Mapped[str] = mapped_column(String(120), nullable=False)
    created_by: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, server_default=func.now())

    creator: Mapped[User] = relationship(back_populates="created_cohorts")
    students: Mapped[list["Student"]] = relationship(back_populates="cohort")


class Student(Base):
    __tablename__ = "students"
    __table_args__ = (Index("ix_students_reference_code_lower", text("lower(reference_code)"), unique=True),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    reference_code: Mapped[str] = mapped_column(String(80), nullable=False)
    cohort_id: Mapped[int | None] = mapped_column(ForeignKey("cohorts.id", ondelete="SET NULL"), index=True)
    profile: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict, server_default="{}")
    created_by: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    updated_by: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now, server_default=func.now())

    creator: Mapped[User] = relationship(foreign_keys=[created_by], back_populates="created_students")
    updater: Mapped[User] = relationship(foreign_keys=[updated_by], back_populates="updated_students")
    cohort: Mapped[Cohort | None] = relationship(back_populates="students")
    assessments: Mapped[list["Assessment"]] = relationship(back_populates="student", cascade="all, delete-orphan")


class Assessment(Base):
    __tablename__ = "assessments"
    __table_args__ = (
        CheckConstraint("scenario IN ('admission', 'first_semester')", name="ck_assessments_scenario"),
        CheckConstraint("predicted_class IN ('Dropout', 'Enrolled', 'Graduate')", name="ck_assessments_outcome"),
        Index("ix_assessments_student_date", "student_id", "assessment_date"),
        Index("ix_assessments_scenario_date", "scenario", "assessment_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("students.id", ondelete="CASCADE"), nullable=False)
    advisor_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    scenario: Mapped[str] = mapped_column(String(20), nullable=False)
    input_data: Mapped[dict[str, Any]] = mapped_column("input_json", JSON, nullable=False)
    predicted_class: Mapped[str] = mapped_column(String(20), nullable=False)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    model_version: Mapped[str] = mapped_column(String(100), nullable=False)
    artifact_id: Mapped[str] = mapped_column(String(64), nullable=False)
    class_probabilities: Mapped[dict[str, float] | None] = mapped_column("probabilities_json", JSON)
    assessment_date: Mapped[date] = mapped_column(Date, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, server_default=func.now())

    student: Mapped[Student] = relationship(back_populates="assessments")
    advisor: Mapped[User] = relationship(back_populates="assessments")
    notes: Mapped[list["AdvisorNote"]] = relationship(back_populates="assessment", cascade="all, delete-orphan", order_by="AdvisorNote.id")


class AdvisorNote(Base):
    __tablename__ = "advisor_notes"
    __table_args__ = (CheckConstraint("length(trim(body)) > 0", name="ck_advisor_notes_nonempty"), Index("ix_advisor_notes_assessment_id", "assessment_id"))

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    assessment_id: Mapped[int] = mapped_column(ForeignKey("assessments.id", ondelete="CASCADE"), nullable=False)
    advisor_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, server_default=func.now())

    assessment: Mapped[Assessment] = relationship(back_populates="notes")
    advisor: Mapped[User] = relationship(back_populates="notes")
