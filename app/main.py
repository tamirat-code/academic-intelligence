"""FastAPI application entry point."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.api.auth_routes import router as auth_router
from app.api.platform_routes import router as platform_router
from app.core.config import get_settings
from app.core.model_registry import load_model_registry
from app.db.database import verify_database_connection

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Load and verify both trusted artifacts once before serving requests."""
    try:
        verify_database_connection()
        if getattr(application.state, "model_registry", None) is None:
            application.state.model_registry = load_model_registry()
    except Exception:
        logger.exception("Model startup verification failed; application will not serve requests")
        raise
    yield


app = FastAPI(
    title="Student Academic Intelligence API",
    summary="Research-only predictions from saved student outcome pipelines",
    description=(
        "Provides admission-time and first-semester outcome predictions using the existing fitted "
        "Phase 3 pipelines. Outputs are research results and must not drive automated punitive or "
        "high-stakes student decisions. Class probabilities are uncalibrated."
    ),
    version="1.0.0",
    lifespan=lifespan,
)
if settings.cors_allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Authorization"],
    )
app.include_router(router)
app.include_router(auth_router)
app.include_router(platform_router)

