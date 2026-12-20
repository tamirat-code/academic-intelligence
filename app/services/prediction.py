"""Prediction orchestration over already-loaded fitted pipelines."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from app.core.model_registry import LoadedModel
from app.schemas.requests import RequestBase
from app.schemas.responses import PredictionResponse

logger = logging.getLogger(__name__)

USAGE_WARNING = (
    "Research output only. Do not use this prediction for automated punitive, "
    "eligibility, or other high-stakes student decisions. Human review is required."
)
PROBABILITY_NOTE = (
    "These are uncalibrated model probability outputs and must not be interpreted "
    "as validated individual risk estimates."
)


class PredictionError(RuntimeError):
    """Raised when a verified loaded model cannot produce a response."""


def make_prediction(
    loaded: LoadedModel,
    request: RequestBase,
    *,
    include_probabilities: bool = True,
) -> PredictionResponse:
    """Map an aliased request to the exact saved feature order and predict."""
    values: dict[str, Any] = request.model_dump(by_alias=True)
    if set(values) != set(loaded.features):
        raise PredictionError("Request feature names do not match the selected model schema")
    frame = pd.DataFrame([{feature: values[feature] for feature in loaded.features}], columns=loaded.features)
    try:
        predicted = str(loaded.pipeline.predict(frame)[0])
        if predicted not in {"Dropout", "Enrolled", "Graduate"}:
            raise PredictionError("Loaded model returned an unmapped outcome class")
        probabilities = None
        if include_probabilities:
            raw = loaded.pipeline.predict_proba(frame)[0]
            model_classes = [str(value) for value in loaded.pipeline.classes_]
            probabilities = {name: float(raw[index]) for index, name in enumerate(model_classes)}
    except PredictionError:
        raise
    except Exception as exc:
        # Do not include request fields or values in logs/errors.
        logger.error("Prediction failed for %s (%s)", loaded.artifact.scenario, type(exc).__name__)
        raise PredictionError("Prediction failed for the selected model") from exc

    return PredictionResponse(
        predicted_class=predicted,
        scenario=loaded.artifact.scenario,
        model_name=loaded.artifact.name,
        model_version=loaded.artifact.version,
        artifact_id=loaded.artifact_id,
        class_probabilities=probabilities,
        probability_note=PROBABILITY_NOTE if include_probabilities else None,
        usage_warning=USAGE_WARNING,
    )

