"""API and model integration tests using synthetic payloads only."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from app.core.config import MODEL_ARTIFACTS
from app.core.model_registry import LoadedModel, ModelLoadError, load_model_registry
import app.main as main_module
from app.main import app
from app.db.database import get_engine
from app.db.models import Base
from app.schemas.requests import AdmissionRequest
from app.services.prediction import make_prediction
from student_performance.config import ADMISSION_FEATURES, CLASS_NAMES, FIRST_SEMESTER_FEATURES


def admission_payload() -> dict:
    categorical = {
        "Marital status": 1,
        "Application mode": 1,
        "Application order": 1,
        "Course": 33,
        "Daytime/evening attendance": 1,
        "Previous qualification": 1,
        "Nacionality": 1,
        "Mother's qualification": 1,
        "Father's qualification": 1,
        "Mother's occupation": 1,
        "Father's occupation": 1,
        "Displaced": 0,
        "Educational special needs": 0,
        "Debtor": 0,
        "Tuition fees up to date": 1,
        "Gender": 1,
        "Scholarship holder": 0,
        "International": 0,
    }
    numeric = {
        "Previous qualification (grade)": 125.0,
        "Admission grade": 130.0,
        "Age at enrollment": 20,
        "Unemployment rate": 10.8,
        "Inflation rate": 1.4,
        "GDP": 1.7,
    }
    return {**categorical, **numeric}


def first_semester_payload() -> dict:
    return {
        **admission_payload(),
        "Curricular units 1st sem (credited)": 0,
        "Curricular units 1st sem (enrolled)": 6,
        "Curricular units 1st sem (evaluations)": 6,
        "Curricular units 1st sem (approved)": 5,
        "Curricular units 1st sem (grade)": 13.2,
        "Curricular units 1st sem (without evaluations)": 0,
    }


class LocalASGIClient:
    """Synchronous test facade around HTTPX's async in-process ASGI transport."""

    token: str | None = None

    def _request(self, method: str, url: str, **kwargs):
        headers = dict(kwargs.pop("headers", {}))
        if self.token and "Authorization" not in headers:
            headers["Authorization"] = f"Bearer {self.token}"
        if headers:
            kwargs["headers"] = headers
        async def send():
            # Entering the explicit app lifespan verifies startup/model loading.
            async with app.router.lifespan_context(app):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    return await client.request(method, url, **kwargs)

        return asyncio.run(send())

    def get(self, url: str, **kwargs):
        return self._request("GET", url, **kwargs)

    def post(self, url: str, **kwargs):
        return self._request("POST", url, **kwargs)

    def options(self, url: str, **kwargs):
        return self._request("OPTIONS", url, **kwargs)


@pytest.fixture
def client(postgres_database, monkeypatch):
    monkeypatch.setenv("BOOTSTRAP_ADMIN_TOKEN", "api-tests-one-time-token-2026-long")
    Base.metadata.create_all(get_engine())
    test_client = LocalASGIClient()
    response = test_client.post("/api/v1/auth/bootstrap", json={
        "bootstrap_token": "api-tests-one-time-token-2026-long",
        "username": "api_test_admin",
        "password": "api test administrator password 2026",
    })
    assert response.status_code == 201, response.text
    test_client.token = response.json()["access_token"]
    return test_client


def test_application_lifespan_loads_models_once(monkeypatch, postgres_database):
    original = main_module.load_model_registry
    calls = []

    def counted_loader():
        calls.append(True)
        return original()

    monkeypatch.setattr(main_module, "load_model_registry", counted_loader)

    async def enter_lifespan():
        async with app.router.lifespan_context(app):
            assert app.state.model_registry is not None

    asyncio.run(enter_lifespan())
    assert len(calls) == 1


def test_model_registry_loads_only_verified_selected_pipelines():
    registry = load_model_registry()
    assert set(registry) == {"admission", "first_semester"}
    assert registry["admission"].features == tuple(ADMISSION_FEATURES)
    assert registry["first_semester"].features == tuple(ADMISSION_FEATURES + FIRST_SEMESTER_FEATURES)
    assert tuple(registry["admission"].pipeline.classes_) == CLASS_NAMES
    assert tuple(registry["first_semester"].pipeline.classes_) == CLASS_NAMES


def test_missing_model_file_is_reported_clearly(tmp_path):
    with pytest.raises(ModelLoadError, match="Missing configured admission model artifact"):
        load_model_registry(project_root=tmp_path)


def test_modified_model_artifact_is_rejected_before_deserialization(tmp_path):
    path = tmp_path / MODEL_ARTIFACTS["admission"].relative_path
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not a model")
    with pytest.raises(ModelLoadError, match="SHA-256 mismatch for configured admission model artifact"):
        load_model_registry(project_root=tmp_path)


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "models_loaded": True}


def test_models_endpoint_reports_paths_as_hash_identifiers_and_feature_names(client):
    response = client.get("/api/v1/models")
    assert response.status_code == 200
    models = {item["scenario"]: item for item in response.json()["models"]}
    assert models["admission"]["model_name"] == "Random Forest"
    assert models["first_semester"]["model_name"] == "Logistic Regression"
    assert models["admission"]["feature_count"] == 24
    assert models["first_semester"]["feature_count"] == 30
    assert models["admission"]["classes"] == list(CLASS_NAMES)
    assert models["admission"]["artifact_sha256"] == MODEL_ARTIFACTS["admission"].sha256
    assert models["admission"]["categorical_options"]["Course"] == [
        33, 171, 8014, 9003, 9070, 9085, 9119, 9130, 9147, 9238,
        9254, 9500, 9556, 9670, 9773, 9853, 9991,
    ]
    assert models["first_semester"]["probabilities_calibrated"] is False


def test_cors_preflight_allows_configured_vite_development_origin(client):
    response = client._request(
        "OPTIONS",
        "/api/v1/models",
        headers={
            "Origin": "http://127.0.0.1:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://127.0.0.1:5173"


@pytest.mark.parametrize(
    ("path", "payload", "scenario", "model"),
    [
        ("/api/v1/predict/admission", admission_payload, "admission", "Random Forest"),
        ("/api/v1/predict/first-semester", first_semester_payload, "first_semester", "Logistic Regression"),
    ],
)
def test_prediction_endpoints_return_expected_response_shape(client, path, payload, scenario, model):
    response = client.post(path, json=payload())
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["predicted_class"] in CLASS_NAMES
    assert result["scenario"] == scenario
    assert result["model_name"] == model
    assert result["artifact_id"]
    assert set(result["class_probabilities"]) == set(CLASS_NAMES)
    assert abs(sum(result["class_probabilities"].values()) - 1.0) < 1e-6
    assert "uncalibrated" in result["probability_note"]
    assert "Research output only" in result["usage_warning"]


def test_probability_output_can_be_omitted(client):
    response = client.post(
        "/api/v1/predict/admission?include_probabilities=false",
        json=admission_payload(),
    )
    assert response.status_code == 200
    assert response.json()["class_probabilities"] is None
    assert response.json()["probability_note"] is None


def test_missing_required_feature_returns_422(client):
    payload = admission_payload()
    payload.pop("Course")
    response = client.post("/api/v1/predict/admission", json=payload)
    assert response.status_code == 422
    assert any(item["loc"][-1] == "Course" for item in response.json()["detail"])


def test_invalid_categorical_or_numerical_values_return_422(client):
    payload = admission_payload()
    payload["Gender"] = "female"
    assert client.post("/api/v1/predict/admission", json=payload).status_code == 422

    payload = admission_payload()
    payload["Admission grade"] = None
    assert client.post("/api/v1/predict/admission", json=payload).status_code == 422

    payload = first_semester_payload()
    payload["Curricular units 1st sem (approved)"] = -1
    assert client.post("/api/v1/predict/first-semester", json=payload).status_code == 422


def test_extra_second_semester_or_wrong_scenario_features_return_422(client):
    payload = admission_payload()
    payload["Curricular units 2nd sem (grade)"] = 11.0
    response = client.post("/api/v1/predict/admission", json=payload)
    assert response.status_code == 422
    assert "extra_forbidden" in str(response.json())

    payload = first_semester_payload()
    payload.pop("Curricular units 1st sem (approved)")
    assert client.post("/api/v1/predict/first-semester", json=payload).status_code == 422


def test_request_feature_names_are_reordered_to_saved_pipeline_order():
    # A recording synthetic pipeline proves the service uses config/pipeline
    # order regardless of JSON key insertion order; no dataset rows are used.
    class RecordingPipeline:
        classes_ = list(CLASS_NAMES)

        def predict(self, frame):
            self.columns = tuple(frame.columns)
            self.row = frame.iloc[0].to_dict()
            return ["Graduate"]

        def predict_proba(self, frame):
            return [[0.1, 0.2, 0.7]]

    pipeline = RecordingPipeline()
    loaded = LoadedModel(
        artifact=MODEL_ARTIFACTS["admission"],
        pipeline=pipeline,
        features=tuple(ADMISSION_FEATURES),
        artifact_id="synthetic-test",
        artifact_sha256=MODEL_ARTIFACTS["admission"].sha256,
    )
    payload = admission_payload()
    reversed_payload = dict(reversed(list(payload.items())))
    request = AdmissionRequest.model_validate(reversed_payload)
    response = make_prediction(loaded, request)
    assert pipeline.columns == tuple(ADMISSION_FEATURES)
    assert pipeline.row["Course"] == payload["Course"]
    assert response.predicted_class == "Graduate"
    assert response.class_probabilities == {"Dropout": 0.1, "Enrolled": 0.2, "Graduate": 0.7}

