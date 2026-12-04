"""HTTP behaviour of the serving layer.

Every test runs against a locally fitted artifact, so the suite needs no MLflow
server, no network, and no prior training run.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from mlops_classifier import __version__
from mlops_classifier.api import state
from mlops_classifier.api.app import create_app
from mlops_classifier.api.schemas import PredictRequest
from mlops_classifier.api.state import get_service
from mlops_classifier.artifact import ModelArtifact, ModelArtifactError, save_artifact
from mlops_classifier.config import Settings
from mlops_classifier.service import PredictionError

pytestmark = pytest.mark.usefixtures("_restore_root_logger")


def settings_for(artifact_file: Path) -> Settings:
    """Settings pointing at a given artifact, immune to any on-disk ``.env``."""
    return Settings(_env_file=None, model_path=artifact_file)


@pytest.fixture
def client(artifact_file: Path) -> Iterator[TestClient]:
    """A client whose application has completed startup, so the model is loaded."""
    with TestClient(create_app(settings_for(artifact_file))) as test_client:
        yield test_client


# --- GET /health --------------------------------------------------------------


def test_health_reports_a_loaded_model(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
        "app_name": "mlops-classifier",
        "app_version": __version__,
    }


def test_health_stays_200_but_degraded_without_a_model(client: TestClient) -> None:
    """A probe must tell "alive but not ready" apart from "dead"."""
    setattr(client.app.state, state.SERVICE_ATTR, None)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "degraded"
    assert response.json()["model_loaded"] is False


# --- GET /model-info ----------------------------------------------------------


def test_model_info_describes_the_loaded_model(client: TestClient) -> None:
    body = client.get("/model-info").json()

    assert body["model_type"] == "LogisticRegression"
    assert body["model_version"] == "0.1.0+testrun"
    assert body["n_features"] == 30
    assert len(body["feature_names"]) == 30
    assert body["pipeline_steps"] == ["scaler", "classifier"]
    assert body["threshold"] == 0.5


def test_model_info_publishes_the_class_mapping(client: TestClient) -> None:
    """The encoding is inverted from scikit-learn's, so it must be explicit."""
    body = client.get("/model-info").json()

    assert body["classes"] == {"0": "benign", "1": "malignant"}
    assert body["positive_class"] == "malignant"


def test_model_info_is_unavailable_without_a_model(client: TestClient) -> None:
    setattr(client.app.state, state.SERVICE_ATTR, None)

    response = client.get("/model-info")

    assert response.status_code == 503
    assert response.json() == {"detail": "model is not loaded"}


# --- POST /predict, valid input ----------------------------------------------


def test_valid_request_returns_a_prediction(
    client: TestClient, malignant_sample: dict[str, float]
) -> None:
    response = client.post("/predict", json=malignant_sample)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"prediction", "predicted_label", "probabilities", "model_version"}
    assert body["model_version"] == "0.1.0+testrun"


def test_malignant_sample_is_predicted_malignant(
    client: TestClient, malignant_sample: dict[str, float]
) -> None:
    body = client.post("/predict", json=malignant_sample).json()

    assert body["prediction"] == 1
    assert body["predicted_label"] == "malignant"
    assert body["probabilities"]["malignant"] > body["probabilities"]["benign"]


def test_benign_sample_is_predicted_benign(
    client: TestClient, benign_sample: dict[str, float]
) -> None:
    body = client.post("/predict", json=benign_sample).json()

    assert body["prediction"] == 0
    assert body["predicted_label"] == "benign"
    assert body["probabilities"]["benign"] > body["probabilities"]["malignant"]


def test_probabilities_are_labelled_and_sum_to_one(
    client: TestClient, benign_sample: dict[str, float]
) -> None:
    probabilities = client.post("/predict", json=benign_sample).json()["probabilities"]

    assert set(probabilities) == {"malignant", "benign"}
    assert sum(probabilities.values()) == pytest.approx(1.0)


def test_feature_order_in_the_request_is_irrelevant(
    client: TestClient, malignant_sample: dict[str, float]
) -> None:
    """The service reorders into the fitted column order before predicting."""
    shuffled = dict(reversed(list(malignant_sample.items())))

    assert client.post("/predict", json=shuffled).json() == (
        client.post("/predict", json=malignant_sample).json()
    )


# --- POST /predict, rejected input -------------------------------------------


def error_types(response: object) -> set[str]:
    """The distinct Pydantic error types in a 422 body."""
    body = response.json()  # type: ignore[attr-defined]
    return {detail["type"] for detail in body["detail"]}


def test_missing_feature_is_rejected(
    client: TestClient, malignant_sample: dict[str, float]
) -> None:
    incomplete = {k: v for k, v in malignant_sample.items() if k != "mean_radius"}

    response = client.post("/predict", json=incomplete)

    assert response.status_code == 422
    assert error_types(response) == {"missing"}
    assert ["body", "mean_radius"] in [d["loc"] for d in response.json()["detail"]]


def test_empty_body_reports_every_missing_feature(client: TestClient) -> None:
    response = client.post("/predict", json={})

    assert response.status_code == 422
    assert len(response.json()["detail"]) == 30


def test_extra_feature_is_rejected(client: TestClient, malignant_sample: dict[str, float]) -> None:
    """A misspelled or unknown column must fail loudly, not be ignored."""
    response = client.post("/predict", json={**malignant_sample, "mean_radius_typo": 1.0})

    assert response.status_code == 422
    assert error_types(response) == {"extra_forbidden"}


@pytest.mark.parametrize("value", ["12.5", True, None, [1.0], {"v": 1.0}])
def test_non_numeric_feature_is_rejected(
    client: TestClient, malignant_sample: dict[str, float], value: object
) -> None:
    """Strict floats: a quoted number or a boolean is not a measurement."""
    response = client.post("/predict", json={**malignant_sample, "mean_radius": value})

    assert response.status_code == 422
    assert error_types(response) == {"float_type"}


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_nan_and_infinity_are_rejected(
    client: TestClient, malignant_sample: dict[str, float], literal: str
) -> None:
    """Not valid JSON, but Python clients emit them and ``json.loads`` accepts them.

    Left unchecked they reach StandardScaler and yield a degenerate probability
    rather than an error, so the request is posted as a raw body to exercise the
    path a real client would take.
    """
    body = json.dumps({**malignant_sample, "mean_radius": 0.0}).replace(
        '"mean_radius": 0.0', f'"mean_radius": {literal}'
    )

    response = client.post("/predict", content=body, headers={"content-type": "application/json"})

    assert response.status_code == 422
    assert error_types(response) == {"finite_number"}


def test_validation_errors_do_not_echo_the_submitted_values(
    client: TestClient, malignant_sample: dict[str, float]
) -> None:
    """Rejected input must not come back in the body.

    These are patient measurements. It also keeps the handler serialisable:
    FastAPI's default 422 includes the offending ``input``, and a rejected NaN
    makes rendering that response raise, turning the 422 into a 500.
    """
    response = client.post("/predict", json={**malignant_sample, "mean_radius": "nope"})

    assert response.status_code == 422
    assert all(set(detail) == {"type", "loc", "msg"} for detail in response.json()["detail"])
    assert "nope" not in response.text


def test_a_scoring_failure_returns_500_not_a_traceback(
    artifact_file: Path, malignant_sample: dict[str, float]
) -> None:
    """Covers input the schema accepts but the model cannot score."""

    class FailingService:
        def predict(self, features: dict[str, float]) -> None:
            msg = "synthetic scoring failure"
            raise PredictionError(msg)

    app = create_app(settings_for(artifact_file))
    app.dependency_overrides[get_service] = FailingService

    with TestClient(app) as test_client:
        response = test_client.post("/predict", json=malignant_sample)

    assert response.status_code == 500
    assert response.json() == {"detail": "synthetic scoring failure"}


def test_malformed_json_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/predict", content="{not json", headers={"content-type": "application/json"}
    )

    assert response.status_code == 422


def test_predict_is_unavailable_without_a_model(
    client: TestClient, malignant_sample: dict[str, float]
) -> None:
    setattr(client.app.state, state.SERVICE_ATTR, None)

    response = client.post("/predict", json=malignant_sample)

    assert response.status_code == 503


# --- The request schema tracks the model -------------------------------------


def test_request_schema_fields_match_the_artifact(artifact: ModelArtifact) -> None:
    """The guard that makes generating the schema from the dataset safe."""
    assert set(PredictRequest.model_fields) == set(artifact.feature_names)


def test_openapi_documents_every_feature(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    properties = schema["components"]["schemas"]["PredictRequest"]["properties"]

    assert len(properties) == 30
    assert properties["mean_radius"]["type"] == "number"


# --- Model loading --------------------------------------------------------


def test_the_model_is_loaded_once_not_per_request(
    artifact_file: Path, malignant_sample: dict[str, float], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The requirement that the artifact is never deserialised on a request path."""
    calls = 0
    original = state.load_artifact

    def counting_load(path: Path) -> ModelArtifact:
        nonlocal calls
        calls += 1
        return original(path)

    monkeypatch.setattr(state, "load_artifact", counting_load)

    with TestClient(create_app(settings_for(artifact_file))) as client:
        for _ in range(3):
            assert client.post("/predict", json=malignant_sample).status_code == 200
        assert client.get("/model-info").status_code == 200

    assert calls == 1


def test_a_relative_model_path_is_resolved_to_an_absolute_one(artifact_file: Path) -> None:
    """The server's working directory must not decide where the model comes from."""
    relative = Path("artifacts/models/logistic_regression/model.joblib")

    assert state.artifact_path(Settings(_env_file=None, model_path=relative)).is_absolute()


# --- Model loading failure ---------------------------------------------------


def test_startup_fails_when_the_artifact_is_missing(tmp_path: Path) -> None:
    """Fail visibly at boot rather than serving a model-less API."""
    app = create_app(settings_for(tmp_path / "absent.joblib"))

    with pytest.raises(ModelArtifactError, match="run training first"), TestClient(app):
        pass  # pragma: no cover - startup raises before the body runs


def test_startup_fails_when_the_artifact_is_not_deserialisable(tmp_path: Path) -> None:
    corrupt = tmp_path / "model.joblib"
    corrupt.write_bytes(b"not a joblib payload")

    app = create_app(settings_for(corrupt))

    with pytest.raises(ModelArtifactError, match="could not deserialise"), TestClient(app):
        pass  # pragma: no cover - startup raises before the body runs


def test_startup_fails_when_the_artifact_is_the_wrong_object(tmp_path: Path) -> None:
    path = tmp_path / "model.joblib"
    joblib.dump({"not": "an artifact"}, path)

    app = create_app(settings_for(path))

    with pytest.raises(ModelArtifactError, match="expected ModelArtifact"), TestClient(app):
        pass  # pragma: no cover - startup raises before the body runs


def test_startup_fails_when_the_artifact_features_do_not_match(
    artifact: ModelArtifact, tmp_path: Path
) -> None:
    """A model fitted on different columns is skew, not a servable artifact."""
    path = save_artifact(
        dataclasses.replace(artifact, feature_names=("mean_radius",)),
        tmp_path / "model.joblib",
    )

    app = create_app(settings_for(path))

    with pytest.raises(PredictionError, match="feature names do not match"), TestClient(app):
        pass  # pragma: no cover - startup raises before the body runs
