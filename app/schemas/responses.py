"""Stable response schemas for metadata and prediction endpoints."""

from typing import Literal

from pydantic import BaseModel

Outcome = Literal["Dropout", "Enrolled", "Graduate"]
Scenario = Literal["admission", "first_semester"]


class HealthResponse(BaseModel):
    status: Literal["ok", "not_ready"]
    models_loaded: bool


class ModelMetadata(BaseModel):
    scenario: Scenario
    model_name: str
    model_version: str
    artifact_id: str
    artifact_sha256: str
    feature_count: int
    feature_names: list[str]
    categorical_options: dict[str, list[int | float]]
    classes: list[Outcome]
    probabilities_calibrated: Literal[False]
    scikit_learn_version: str


class ModelsResponse(BaseModel):
    models: list[ModelMetadata]
    usage_warning: str


class PredictionResponse(BaseModel):
    predicted_class: Outcome
    scenario: Scenario
    model_name: str
    model_version: str
    artifact_id: str
    class_probabilities: dict[Outcome, float] | None
    probability_note: str | None
    usage_warning: str

