"""Authenticated student, cohort, assessment, batch, and analytics workflows."""

from __future__ import annotations

import csv
import io
from datetime import date, datetime, timezone
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import selectinload

from app.core.auth import require_roles
from app.db.database import session_scope
from app.db.models import AdvisorNote, Assessment, Cohort, Student, User
from app.schemas.platform import (
    AssessmentCreateRequest,
    AssessmentResponse,
    CohortCreateRequest,
    CohortResponse,
    NoteCreateRequest,
    StudentCreateRequest,
    StudentResponse,
)
from app.schemas.requests import AdmissionRequest, FirstSemesterRequest
from app.services.prediction import PredictionError, make_prediction

router = APIRouter(prefix="/api/v1", tags=["academic workspace"])
AdvisorOrAdmin = Annotated[dict, Depends(require_roles("advisor", "administrator"))]
Admin = Annotated[dict, Depends(require_roles("administrator"))]


def _not_found(entity: str):
    raise HTTPException(status_code=404, detail=f"{entity} was not found.")


def _student_payload(student: Student, assessment_count: int = 0) -> dict:
    return {
        "id": student.id,
        "reference_code": student.reference_code,
        "cohort_id": student.cohort_id,
        "profile": student.profile,
        "created_at": student.created_at.isoformat(),
        "updated_at": student.updated_at.isoformat(),
        "assessment_count": assessment_count,
    }


def _assessment_payload(assessment: Assessment) -> dict:
    return {
        "id": assessment.id,
        "student_id": assessment.student_id,
        "student_reference": assessment.student.reference_code,
        "advisor_username": assessment.advisor.username,
        "scenario": assessment.scenario,
        "input": assessment.input_data,
        "predicted_class": assessment.predicted_class,
        "model_name": assessment.model_name,
        "model_version": assessment.model_version,
        "artifact_id": assessment.artifact_id,
        "class_probabilities": assessment.class_probabilities,
        "assessment_date": assessment.assessment_date.isoformat(),
        "created_at": assessment.created_at.isoformat(),
        "notes": [
            {"id": note.id, "body": note.body, "created_at": note.created_at.isoformat(), "advisor_username": note.advisor.username}
            for note in assessment.notes
        ],
    }


@router.get("/students", response_model=list[StudentResponse])
async def list_students(
    user: AdvisorOrAdmin,
    q: str = Query(default="", max_length=80),
    cohort_id: int | None = Query(default=None, gt=0),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    statement = select(Student).order_by(Student.reference_code).limit(limit).offset(offset)
    if q.strip():
        statement = statement.where(Student.reference_code.ilike(f"%{q.strip()}%", escape="\\"))
    if cohort_id is not None:
        statement = statement.where(Student.cohort_id == cohort_id)
    with session_scope() as session:
        students = session.scalars(statement).all()
        return [_student_payload(student, session.scalar(select(func.count(Assessment.id)).where(Assessment.student_id == student.id)) or 0) for student in students]


@router.post("/students", response_model=StudentResponse, status_code=201)
async def create_student(body: StudentCreateRequest, user: AdvisorOrAdmin):
    try:
        with session_scope() as session:
            student = Student(reference_code=body.reference_code, cohort_id=body.cohort_id, profile=body.profile, created_by=user["id"], updated_by=user["id"])
            session.add(student)
            session.commit()
            session.refresh(student)
            return _student_payload(student)
    except IntegrityError as exc:
        raise HTTPException(status_code=409, detail="Reference code is already in use or cohort is invalid.") from exc


@router.get("/students/{student_id}", response_model=StudentResponse)
async def get_student(student_id: int, user: AdvisorOrAdmin):
    with session_scope() as session:
        student = session.get(Student, student_id)
        if student is None:
            _not_found("Student")
        count = session.scalar(select(func.count(Assessment.id)).where(Assessment.student_id == student_id)) or 0
        return _student_payload(student, count)


@router.put("/students/{student_id}", response_model=StudentResponse)
async def update_student(student_id: int, body: StudentCreateRequest, user: AdvisorOrAdmin):
    try:
        with session_scope() as session:
            student = session.get(Student, student_id)
            if student is None:
                _not_found("Student")
            student.reference_code = body.reference_code
            student.cohort_id = body.cohort_id
            student.profile = body.profile
            student.updated_by = user["id"]
            session.commit()
            session.refresh(student)
            count = session.scalar(select(func.count(Assessment.id)).where(Assessment.student_id == student_id)) or 0
            return _student_payload(student, count)
    except IntegrityError as exc:
        raise HTTPException(status_code=409, detail="Reference code is already in use or cohort is invalid.") from exc


@router.get("/cohorts", response_model=list[CohortResponse])
async def list_cohorts(user: AdvisorOrAdmin):
    statement = (
        select(Cohort, func.count(Student.id).label("student_count"))
        .outerjoin(Student, Student.cohort_id == Cohort.id)
        .group_by(Cohort.id)
        .order_by(Cohort.academic_year.desc(), Cohort.name)
    )
    with session_scope() as session:
        return [
            CohortResponse(id=cohort.id, name=cohort.name, academic_year=cohort.academic_year, department=cohort.department, student_count=count)
            for cohort, count in session.execute(statement)
        ]


@router.post("/cohorts", response_model=CohortResponse, status_code=201)
async def create_cohort(body: CohortCreateRequest, user: Admin):
    try:
        with session_scope() as session:
            cohort = Cohort(name=body.name, academic_year=body.academic_year, department=body.department, created_by=user["id"])
            session.add(cohort)
            session.commit()
            session.refresh(cohort)
            return CohortResponse(id=cohort.id, name=cohort.name, academic_year=cohort.academic_year, department=cohort.department, student_count=0)
    except IntegrityError as exc:
        raise HTTPException(status_code=409, detail="A cohort with this name already exists.") from exc


@router.post("/students/{student_id}/assessments", response_model=AssessmentResponse, status_code=201)
async def create_assessment(student_id: int, body: AssessmentCreateRequest, request: Request, user: AdvisorOrAdmin):
    registry = getattr(request.app.state, "model_registry", {})
    scenario = body.scenario
    schema = AdmissionRequest if scenario == "admission" else FirstSemesterRequest
    try:
        model_input = schema.model_validate(body.input)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors(include_input=False)) from exc
    try:
        prediction = make_prediction(registry[scenario], model_input)
    except (KeyError, PredictionError) as exc:
        raise HTTPException(status_code=503, detail="Selected fitted model is unavailable.") from exc
    try:
        with session_scope() as session:
            student = session.get(Student, student_id)
            if student is None:
                _not_found("Student")
            assessment = Assessment(
                student_id=student_id,
                advisor_id=user["id"],
                scenario=scenario,
                input_data=body.input,
                predicted_class=prediction.predicted_class,
                model_name=prediction.model_name,
                model_version=prediction.model_version,
                artifact_id=prediction.artifact_id,
                class_probabilities=prediction.class_probabilities,
                assessment_date=body.assessment_date,
            )
            session.add(assessment)
            session.flush()
            if body.advisor_observation.strip():
                session.add(AdvisorNote(assessment_id=assessment.id, advisor_id=user["id"], body=body.advisor_observation.strip()))
            session.commit()
            saved = session.scalar(
                select(Assessment).where(Assessment.id == assessment.id).options(
                    selectinload(Assessment.student),
                    selectinload(Assessment.advisor),
                    selectinload(Assessment.notes).selectinload(AdvisorNote.advisor),
                )
            )
            return _assessment_payload(saved)
    except IntegrityError as exc:
        raise HTTPException(status_code=409, detail="Assessment could not be saved because a related record is invalid.") from exc


def _assessment_query():
    return select(Assessment).options(
        selectinload(Assessment.student),
        selectinload(Assessment.advisor),
        selectinload(Assessment.notes).selectinload(AdvisorNote.advisor),
    )


@router.get("/students/{student_id}/assessments", response_model=list[AssessmentResponse])
async def student_assessments(student_id: int, user: AdvisorOrAdmin):
    with session_scope() as session:
        if session.get(Student, student_id) is None:
            _not_found("Student")
        statement = _assessment_query().where(Assessment.student_id == student_id).order_by(Assessment.assessment_date.desc(), Assessment.id.desc())
        return [_assessment_payload(item) for item in session.scalars(statement).all()]


@router.get("/assessments", response_model=list[AssessmentResponse])
async def assessment_history(
    user: AdvisorOrAdmin,
    q: str = Query(default="", max_length=80),
    scenario: Literal["admission", "first_semester"] | None = None,
    predicted_class: Literal["Dropout", "Enrolled", "Graduate"] | None = None,
    limit: int = Query(default=100, ge=1, le=500),
):
    statement = _assessment_query().join(Assessment.student).order_by(Assessment.assessment_date.desc(), Assessment.id.desc()).limit(limit)
    if q:
        statement = statement.where(Student.reference_code.ilike(f"%{q.strip()}%"))
    if scenario:
        statement = statement.where(Assessment.scenario == scenario)
    if predicted_class:
        statement = statement.where(Assessment.predicted_class == predicted_class)
    with session_scope() as session:
        return [_assessment_payload(item) for item in session.scalars(statement).all()]


@router.get("/assessments/export.csv")
async def export_assessments(user: Admin):
    statement = select(Student.reference_code, Assessment.assessment_date, Assessment.scenario, Assessment.predicted_class, Assessment.model_name, Assessment.model_version, Assessment.artifact_id).join(Assessment, Assessment.student_id == Student.id).order_by(Assessment.assessment_date, Assessment.id)
    with session_scope() as session:
        rows = session.execute(statement).all()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["student_reference", "assessment_date", "scenario", "predicted_class", "model_name", "model_version", "artifact_id"])
    writer.writerows([row[0], row[1].isoformat(), *row[2:]] for row in rows)
    return Response(output.getvalue(), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=assessment-history.csv"})


@router.get("/assessments/{assessment_id}", response_model=AssessmentResponse)
async def get_assessment(assessment_id: int, user: AdvisorOrAdmin):
    with session_scope() as session:
        assessment = session.scalar(_assessment_query().where(Assessment.id == assessment_id))
        if assessment is None:
            _not_found("Assessment")
        return _assessment_payload(assessment)


@router.post("/assessments/{assessment_id}/notes", response_model=AssessmentResponse, status_code=201)
async def add_note(assessment_id: int, body: NoteCreateRequest, user: AdvisorOrAdmin):
    with session_scope() as session:
        assessment = session.get(Assessment, assessment_id)
        if assessment is None:
            _not_found("Assessment")
        session.add(AdvisorNote(assessment_id=assessment_id, advisor_id=user["id"], body=body.body))
        session.commit()
        saved = session.scalar(_assessment_query().where(Assessment.id == assessment_id))
        return _assessment_payload(saved)


@router.get("/analytics")
async def aggregate_analytics(user: Admin, cohort_id: int | None = Query(default=None, gt=0)):
    with session_scope() as session:
        if cohort_id is not None and session.get(Cohort, cohort_id) is None:
            _not_found("Cohort")
        student_query = select(func.count(Student.id))
        assessment_query = select(func.count(Assessment.id)).join(Assessment.student)
        counts_query = select(Assessment.predicted_class, func.count(Assessment.id)).join(Assessment.student).group_by(Assessment.predicted_class)
        if cohort_id is not None:
            student_query = student_query.where(Student.cohort_id == cohort_id)
            assessment_query = assessment_query.where(Student.cohort_id == cohort_id)
            counts_query = counts_query.where(Student.cohort_id == cohort_id)
        distribution = {label: 0 for label in ("Dropout", "Enrolled", "Graduate")}
        distribution.update({label: count for label, count in session.execute(counts_query).all()})
        cohort_statement = (
            select(
                Cohort.id,
                Cohort.name,
                Cohort.academic_year,
                func.count(func.distinct(Student.id)).label("total_students"),
                func.count(Assessment.id).label("assessments"),
                func.count(Assessment.id).filter(Assessment.predicted_class == "Dropout").label("dropout"),
                func.count(Assessment.id).filter(Assessment.predicted_class == "Enrolled").label("enrolled"),
                func.count(Assessment.id).filter(Assessment.predicted_class == "Graduate").label("graduate"),
            )
            .outerjoin(Student, Student.cohort_id == Cohort.id)
            .outerjoin(Assessment, Assessment.student_id == Student.id)
            .group_by(Cohort.id)
            .order_by(Cohort.academic_year.desc(), Cohort.name)
        )
        cohorts = [dict(row._mapping) for row in session.execute(cohort_statement).all()]
        return {
            "total_students": session.scalar(student_query) or 0,
            "assessment_count": session.scalar(assessment_query) or 0,
            "prediction_distribution": distribution,
            "cohorts": cohorts,
        }


@router.get("/workspace-summary")
async def workspace_summary(user: AdvisorOrAdmin):
    with session_scope() as session:
        return {
            "total_students": session.scalar(select(func.count(Student.id))) or 0,
            "assessment_count": session.scalar(select(func.count(Assessment.id))) or 0,
        }
