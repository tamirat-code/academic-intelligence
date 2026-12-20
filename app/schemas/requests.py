"""Strict request schemas matching the fitted model input names."""

from __future__ import annotations

import math
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StrictInt


def _json_number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("must be a JSON number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("must be a finite number")
    return number


FiniteNumber = Annotated[float, BeforeValidator(_json_number), Field(allow_inf_nan=False)]
NonNegativeNumber = Annotated[FiniteNumber, Field(ge=0)]
NonNegativeInt = Annotated[StrictInt, Field(ge=0)]


class RequestBase(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AdmissionRequest(RequestBase):
    marital_status: StrictInt = Field(alias="Marital status")
    application_mode: StrictInt = Field(alias="Application mode")
    application_order: StrictInt = Field(alias="Application order")
    course: StrictInt = Field(alias="Course")
    attendance_mode: StrictInt = Field(alias="Daytime/evening attendance")
    previous_qualification: StrictInt = Field(alias="Previous qualification")
    previous_qualification_grade: NonNegativeNumber = Field(alias="Previous qualification (grade)")
    nationality: StrictInt = Field(alias="Nacionality")
    mothers_qualification: StrictInt = Field(alias="Mother's qualification")
    fathers_qualification: StrictInt = Field(alias="Father's qualification")
    mothers_occupation: StrictInt = Field(alias="Mother's occupation")
    fathers_occupation: StrictInt = Field(alias="Father's occupation")
    admission_grade: NonNegativeNumber = Field(alias="Admission grade")
    displaced: StrictInt = Field(alias="Displaced")
    educational_special_needs: StrictInt = Field(alias="Educational special needs")
    debtor: StrictInt = Field(alias="Debtor")
    tuition_fees_up_to_date: StrictInt = Field(alias="Tuition fees up to date")
    gender: StrictInt = Field(alias="Gender")
    scholarship_holder: StrictInt = Field(alias="Scholarship holder")
    age_at_enrollment: NonNegativeInt = Field(alias="Age at enrollment")
    international: StrictInt = Field(alias="International")
    unemployment_rate: FiniteNumber = Field(alias="Unemployment rate")
    inflation_rate: FiniteNumber = Field(alias="Inflation rate")
    gdp: FiniteNumber = Field(alias="GDP")


class FirstSemesterRequest(AdmissionRequest):
    first_semester_credited: NonNegativeInt = Field(alias="Curricular units 1st sem (credited)")
    first_semester_enrolled: NonNegativeInt = Field(alias="Curricular units 1st sem (enrolled)")
    first_semester_evaluations: NonNegativeInt = Field(alias="Curricular units 1st sem (evaluations)")
    first_semester_approved: NonNegativeInt = Field(alias="Curricular units 1st sem (approved)")
    first_semester_grade: NonNegativeNumber = Field(alias="Curricular units 1st sem (grade)")
    first_semester_without_evaluations: NonNegativeInt = Field(alias="Curricular units 1st sem (without evaluations)")

