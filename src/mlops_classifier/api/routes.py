"""Endpoint definitions.

Routes stay thin on purpose: they validate (via the schemas), delegate to
``PredictionService``, and shape the response. No scoring logic lives here.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from mlops_classifier import __version__
from mlops_classifier.api.schemas import (
    ErrorResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)
from mlops_classifier.api.state import get_loaded_service, get_service
from mlops_classifier.service import PredictionService

router = APIRouter()

ServiceDep = Annotated[PredictionService, Depends(get_service)]

UNAVAILABLE = {503: {"model": ErrorResponse, "description": "Model is not loaded"}}


@router.get("/health", response_model=HealthResponse, tags=["operations"])
def health(request: Request) -> HealthResponse:
    """Report whether the service is up and holding a usable model.

    Deliberately returns 200 even when the model is absent, and does not depend
    on ``get_service``: a probe needs to distinguish "process is dead" from
    "process is alive but not ready", and a 503 here would conflate them.
    """
    service = get_loaded_service(request)
    settings = request.app.state.settings

    return HealthResponse(
        status="ok" if service is not None else "degraded",
        model_loaded=service is not None,
        app_name=settings.app_name,
        app_version=__version__,
    )


@router.get(
    "/model-info",
    response_model=ModelInfoResponse,
    responses=UNAVAILABLE,
    tags=["model"],
)
def model_info(service: ServiceDep) -> ModelInfoResponse:
    """Describe the loaded model, its expected input, and its class mapping."""
    return ModelInfoResponse.model_validate(service.describe())


@router.post(
    "/predict",
    response_model=PredictResponse,
    responses=UNAVAILABLE,
    tags=["model"],
)
def predict(payload: PredictRequest, service: ServiceDep) -> PredictResponse:  # type: ignore[valid-type]
    """Score one sample.

    Validation has already happened by the time this runs: the schema enforces
    the exact set of 30 numeric, finite features, so malformed input never
    reaches the model.
    """
    prediction = service.predict(payload.model_dump())
    return PredictResponse(
        prediction=prediction.prediction,
        predicted_label=prediction.predicted_label,
        probabilities=prediction.probabilities,
        model_version=prediction.model_version,
    )
