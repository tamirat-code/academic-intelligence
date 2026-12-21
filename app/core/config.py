"""Environment-backed settings and immutable model artifact manifest."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load local development settings for both the API and CLI tools such as Alembic.
# Existing shell variables take precedence over values in the file.
load_dotenv(PROJECT_ROOT / ".env", override=False)


@dataclass(frozen=True)
class ModelArtifact:
    scenario: str
    name: str
    relative_path: str
    sha256: str
    version: str


MODEL_ARTIFACTS = {
    "admission": ModelArtifact(
        scenario="admission",
        name="Random Forest",
        relative_path="results/tuning/admission/models/selected_model.joblib",
        sha256="3d493ee197552fd848d589676b2d955ff64c206510e9a5ff6cc2c653d06b78d6",
        version="phase3-selected",
    ),
    "first_semester": ModelArtifact(
        scenario="first_semester",
        name="Logistic Regression",
        relative_path="results/tuning/first_semester/models/selected_model.joblib",
        sha256="628e17bce25945fea80c4edaadc2adea3d8bd9d7ad178ca54aa3742580b44a6e",
        version="phase3-selected",
    ),
}


@dataclass(frozen=True)
class Settings:
    cors_allowed_origins: tuple[str, ...]
    database_url: str
    session_ttl_hours: int


def get_settings() -> Settings:
    raw_origins = os.getenv(
        "CORS_ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )
    origins = tuple(origin.strip() for origin in raw_origins.split(",") if origin.strip())
    database_url = os.getenv("DATABASE_URL", "").strip()
    return Settings(
        cors_allowed_origins=origins,
        database_url=database_url,
        session_ttl_hours=max(1, int(os.getenv("SESSION_TTL_HOURS", "12"))),
    )

