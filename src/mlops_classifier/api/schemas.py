"""Request and response payloads.

The request model is generated from ``data.feature_names()`` rather than written
out by hand. Thirty literal field declarations would be a second copy of the
column contract, free to drift from the model that was actually fitted; deriving
them keeps one source of truth and still yields a fully documented schema in
OpenAPI. ``test_api.py`` asserts the generated fields match the artifact.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from mlops_classifier.data import feature_names

# ``strict`` rejects anything that is not already a JSON number -- notably
# strings and booleans, which lax coercion would otherwise accept.
# ``allow_inf_nan`` rejects NaN and +/-Infinity, which are not valid JSON but
# arrive via Python clients and would propagate silently into the scaler.
Measurement = Annotated[float, Field(strict=True, allow_inf_nan=False)]


class ApiModel(BaseModel):
    """Base for API payloads.

    ``protected_namespaces`` is cleared because several fields are legitimately
    named ``model_*`` (``model_version``, ``model_type``, ``model_loaded``);
    Pydantic warns about those by default to protect its own attributes.
    """

    model_config = ConfigDict(protected_namespaces=())


#: One float per dataset feature. ``extra="forbid"`` turns an unknown or
#: misspelled column into a 422 instead of a silently ignored value, and any
#: omitted column is reported as missing.
PredictRequest = create_model(
    "PredictRequest",
    __doc__="The 30 Breast Cancer Wisconsin measurements for a single sample.",
    __config__=ConfigDict(extra="forbid", protected_namespaces=()),
    # Safe to share one definition across fields: the value is an immutable
    # (type, default) pair, which is how create_model expects fields to be given.
    **dict.fromkeys(feature_names(), (Measurement, ...)),
)


class PredictResponse(ApiModel):
    """A scored sample.

    ``prediction`` is this project's encoding, where ``1`` is malignant --
    inverted from the raw scikit-learn dataset so that the positive class is the
    clinically costly one. ``predicted_label`` is included so a client never has
    to depend on that convention, and ``probabilities`` is keyed by label name
    for the same reason.
    """

    prediction: int
    predicted_label: str
    probabilities: dict[str, float]
    model_version: str


class HealthResponse(ApiModel):
    """Liveness and readiness in one payload."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    app_name: str
    app_version: str


class ModelInfoResponse(ApiModel):
    """What is currently loaded, and the contract it expects."""

    model_type: str
    model_version: str
    n_features: int
    feature_names: list[str]
    classes: dict[str, str]
    positive_class: str
    threshold: float
    pipeline_steps: list[str]
    run_id: str | None
    trained_at: str
    package_version: str
    sklearn_version: str
    metrics: dict[str, float]


class ErrorResponse(ApiModel):
    """Error body for failures this application raises deliberately."""

    detail: str
