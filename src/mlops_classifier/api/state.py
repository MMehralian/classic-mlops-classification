"""Model lifecycle: load once at startup, share across requests.

The artifact is deserialised exactly once, in the lifespan handler, and held on
``app.state``. Requests only read it. Nothing here retrains, refits, or reloads
the model, and no request path touches the filesystem.

A missing or unusable artifact aborts startup rather than degrading quietly: a
service that answers ``/health`` while being unable to predict is worse than one
that visibly fails to boot, because an orchestrator can act on a crash.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, status

from mlops_classifier.artifact import ModelArtifactError, load_artifact
from mlops_classifier.config import Settings
from mlops_classifier.logging_config import get_logger
from mlops_classifier.service import PredictionError, PredictionService

logger = get_logger(__name__)

SERVICE_ATTR = "prediction_service"


def artifact_path(settings: Settings) -> Path:
    """The artifact location as an absolute path.

    ``resolve`` is applied even though the configured default is already
    absolute, because a relative ``MODEL_PATH`` from the environment would
    otherwise be interpreted against the server's working directory -- which
    differs between a shell, a process manager, and a container.
    """
    return settings.model_path.expanduser().resolve()


def load_service(settings: Settings) -> PredictionService:
    """Load the artifact and wrap it in a prediction service."""
    return PredictionService(load_artifact(artifact_path(settings)))


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model before the first request; release it on shutdown."""
    settings: Settings = app.state.settings

    try:
        service = load_service(settings)
    except (ModelArtifactError, PredictionError):
        logger.exception(
            "model could not be loaded; refusing to start",
            extra={"model_path": str(artifact_path(settings))},
        )
        raise

    setattr(app.state, SERVICE_ATTR, service)
    logger.info(
        "api startup complete",
        extra={
            "app_env": settings.app_env,
            "model_version": service.artifact.model_version,
            "model_type": service.model_type,
            "n_features": len(service.artifact.feature_names),
        },
    )

    yield

    setattr(app.state, SERVICE_ATTR, None)
    logger.info("api shutdown complete")


def get_loaded_service(request: Request) -> PredictionService | None:
    """The loaded service, or ``None`` before startup or after shutdown."""
    return getattr(request.app.state, SERVICE_ATTR, None)


def get_service(request: Request) -> PredictionService:
    """FastAPI dependency for endpoints that cannot work without a model."""
    service = get_loaded_service(request)
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="model is not loaded",
        )
    return service
