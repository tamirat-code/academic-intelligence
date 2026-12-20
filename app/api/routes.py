"""Versioned REST endpoints."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from app.core.model_registry import LoadedModel
from app.schemas.requests import AdmissionRequest, FirstSemesterRequest
from app.schemas.responses import HealthResponse, ModelMetadata, ModelsResponse, PredictionResponse
from app.services.prediction import PredictionError, USAGE_WARNING, make_prediction

logger = logging.getLogger(__name__)
router = APIRouter()


async def _registry(request: Request) -> dict[str, LoadedModel]:
    registry = getattr(request.app.state, "model_registry", None)
    if not registry:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Models are not loaded")
    return registry


@router.get("/health", response_model=HealthResponse, tags=["health"])
async def health(request: Request) -> HealthResponse:
    registry = getattr(request.app.state, "model_registry", None)
    loaded = bool(registry)
    return HealthResponse(status="ok" if loaded else "not_ready", models_loaded=loaded)


@router.get("/api/v1/models", response_model=ModelsResponse, tags=["models"])
async def list_models(registry: Annotated[dict[str, LoadedModel], Depends(_registry)]) -> ModelsResponse:
    return ModelsResponse(
        models=[ModelMetadata(**registry[key].metadata()) for key in ("admission", "first_semester")],
        usage_warning=USAGE_WARNING,
    )


def _predict(
    scenario: str,
    body: AdmissionRequest | FirstSemesterRequest,
    registry: dict[str, LoadedModel],
    include_probabilities: bool,
) -> PredictionResponse:
    try:
        return make_prediction(registry[scenario], body, include_probabilities=include_probabilities)
    except PredictionError as exc:
        # Error text is schema/model oriented and never includes submitted values.
        logger.error("Prediction request failed for %s (%s)", scenario, type(exc).__name__)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/api/v1/predict/admission", response_model=PredictionResponse, tags=["prediction"])
async def predict_admission(
    body: AdmissionRequest,
    registry: Annotated[dict[str, LoadedModel], Depends(_registry)],
    include_probabilities: bool = Query(default=True),
) -> PredictionResponse:
    return _predict("admission", body, registry, include_probabilities)


@router.post("/api/v1/predict/first-semester", response_model=PredictionResponse, tags=["prediction"])
async def predict_first_semester(
    body: FirstSemesterRequest,
    registry: Annotated[dict[str, LoadedModel], Depends(_registry)],
    include_probabilities: bool = Query(default=True),
) -> PredictionResponse:
    return _predict("first_semester", body, registry, include_probabilities)

