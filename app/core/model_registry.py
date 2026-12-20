"""Load and validate the trusted, already-fitted local sklearn pipelines."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import sklearn
from sklearn.pipeline import Pipeline

from student_performance.config import CLASS_NAMES, EXPERIMENTS

from .config import MODEL_ARTIFACTS, PROJECT_ROOT, ModelArtifact

logger = logging.getLogger(__name__)
EXPECTED_SKLEARN_VERSION = "1.10.0"


class ModelLoadError(RuntimeError):
    """Raised when a configured model artifact cannot safely be loaded."""


@dataclass(frozen=True)
class LoadedModel:
    artifact: ModelArtifact
    pipeline: Pipeline
    features: tuple[str, ...]
    artifact_id: str
    artifact_sha256: str

    def metadata(self) -> dict[str, Any]:
        preprocessor = self.pipeline.named_steps["preprocessor"]
        categorical_transformer = preprocessor.named_transformers_["categorical"]
        encoder = categorical_transformer.named_steps["onehot"]
        categorical_features = preprocessor.transformers_[1][2]
        categorical_options = {
            feature: [value.item() if hasattr(value, "item") else value for value in categories]
            for feature, categories in zip(categorical_features, encoder.categories_, strict=True)
        }
        return {
            "scenario": self.artifact.scenario,
            "model_name": self.artifact.name,
            "model_version": self.artifact.version,
            "artifact_id": self.artifact_id,
            "artifact_sha256": self.artifact_sha256,
            "feature_count": len(self.features),
            "feature_names": list(self.features),
            "categorical_options": categorical_options,
            "classes": list(CLASS_NAMES),
            "probabilities_calibrated": False,
            "scikit_learn_version": sklearn.__version__,
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_pipeline(pipeline: Any, artifact: ModelArtifact) -> tuple[str, ...]:
    expected_features = tuple(EXPERIMENTS[artifact.scenario])
    if not isinstance(pipeline, Pipeline):
        raise ModelLoadError(f"Configured {artifact.scenario} artifact is not an sklearn Pipeline")
    if not {"preprocessor", "classifier"}.issubset(pipeline.named_steps):
        raise ModelLoadError(f"Configured {artifact.scenario} pipeline has unexpected steps")
    expected_classifier = {
        "admission": "RandomForestClassifier",
        "first_semester": "LogisticRegression",
    }[artifact.scenario]
    if type(pipeline.named_steps["classifier"]).__name__ != expected_classifier:
        raise ModelLoadError(f"Configured {artifact.scenario} pipeline classifier does not match selection")
    actual_features = tuple(str(value) for value in getattr(pipeline, "feature_names_in_", ()))
    if actual_features != expected_features:
        raise ModelLoadError(f"Configured {artifact.scenario} pipeline feature order does not match project config")
    if len(expected_features) not in (24, 30):
        raise ModelLoadError(f"Unexpected feature count for {artifact.scenario}")
    actual_classes = tuple(str(value) for value in getattr(pipeline, "classes_", ()))
    if actual_classes != tuple(CLASS_NAMES):
        raise ModelLoadError(f"Configured {artifact.scenario} pipeline class order does not match API mapping")
    if not callable(getattr(pipeline, "predict", None)) or not callable(getattr(pipeline, "predict_proba", None)):
        raise ModelLoadError(f"Configured {artifact.scenario} pipeline lacks prediction methods")
    return expected_features


def load_model_registry(project_root: Path = PROJECT_ROOT) -> dict[str, LoadedModel]:
    """Load both pinned artifacts once and fail startup on any mismatch.

    Joblib can execute code while deserializing. This loader is intentionally
    restricted to the known repository-local artifacts whose hashes are pinned
    above; it must not be used with user-supplied files.
    """
    if sklearn.__version__ != EXPECTED_SKLEARN_VERSION:
        raise ModelLoadError(
            f"Saved pipelines require scikit-learn {EXPECTED_SKLEARN_VERSION}; "
            f"runtime has {sklearn.__version__}"
        )
    registry: dict[str, LoadedModel] = {}
    for scenario, artifact in MODEL_ARTIFACTS.items():
        path = project_root / artifact.relative_path
        if not path.is_file():
            raise ModelLoadError(f"Missing configured {scenario} model artifact: {path}")
        actual_hash = _sha256(path)
        if actual_hash != artifact.sha256:
            raise ModelLoadError(f"SHA-256 mismatch for configured {scenario} model artifact: {path}")
        try:
            pipeline = joblib.load(path)
        except Exception as exc:
            logger.error("Could not load %s model artifact (%s)", scenario, type(exc).__name__)
            raise ModelLoadError(f"Could not load configured {scenario} model artifact") from exc
        features = _validate_pipeline(pipeline, artifact)
        registry[scenario] = LoadedModel(
            artifact=artifact,
            pipeline=pipeline,
            features=features,
            artifact_id=actual_hash[:16],
            artifact_sha256=actual_hash,
        )
        logger.info("Loaded verified %s model artifact %s", scenario, actual_hash[:16])
    return registry

