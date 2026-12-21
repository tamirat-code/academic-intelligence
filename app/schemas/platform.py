"""Request and response schemas for account and academic record workflows."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing_extensions import Annotated

Username = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")]
Password = Annotated[str, StringConstraints(min_length=12, max_length=256)]
ReferenceCode = Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=80, pattern=r"^[A-Za-z0-9_.-]+$")]
NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BootstrapRequest(StrictRequest):
    bootstrap_token: Annotated[str, StringConstraints(min_length=24, max_length=256)]
    username: Username
    password: Password


class LoginRequest(StrictRequest):
    username: Username
    password: Annotated[str, StringConstraints(min_length=1, max_length=256)]


class UserCreateRequest(StrictRequest):
    username: Username
    password: Password
    role: Literal["advisor"] = "advisor"


class UserResponse(BaseModel):
    id: int
    username: str
    role: Literal["advisor", "administrator"]


class SessionResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_at: str
    user: UserResponse


class StudentCreateRequest(StrictRequest):
    reference_code: ReferenceCode
    cohort_id: int | None = Field(default=None, gt=0)
    profile: dict[str, object] = Field(default_factory=dict, max_length=50)


class StudentUpdateRequest(StudentCreateRequest):
    pass


class StudentResponse(BaseModel):
    id: int
    reference_code: str
    cohort_id: int | None
    profile: dict[str, object]
    created_at: str
    updated_at: str
    assessment_count: int = 0


class CohortCreateRequest(StrictRequest):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=120)]
    academic_year: Annotated[str, StringConstraints(strip_whitespace=True, min_length=4, max_length=30)]
    department: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=120)]


class CohortResponse(BaseModel):
    id: int
    name: str
    academic_year: str
    department: str
    student_count: int = 0


class AssessmentCreateRequest(StrictRequest):
    scenario: Literal["admission", "first_semester"]
    input: dict[str, object]
    assessment_date: date
    advisor_observation: Annotated[str, StringConstraints(strip_whitespace=True, max_length=4000)] = ""


class NoteCreateRequest(StrictRequest):
    body: NonEmptyText


class AssessmentResponse(BaseModel):
    id: int
    student_id: int
    student_reference: str
    advisor_username: str
    scenario: str
    input: dict[str, object]
    predicted_class: str
    model_name: str
    model_version: str
    artifact_id: str
    class_probabilities: dict[str, float] | None
    probabilities_calibrated: Literal[False] = False
    assessment_date: str
    created_at: str
    notes: list[dict[str, object]] = Field(default_factory=list)


class AnalyticsResponse(BaseModel):
    total_students: int
    assessment_count: int
    prediction_distribution: dict[str, int]
    cohorts: list[dict[str, object]]

