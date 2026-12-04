"""Behaviour of the training-to-serving artifact contract."""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pytest
import sklearn
from sklearn.pipeline import Pipeline

from mlops_classifier import __version__
from mlops_classifier.artifact import (
    ModelArtifact,
    ModelArtifactError,
    load_artifact,
    save_artifact,
)
from mlops_classifier.data import POSITIVE_CLASS, DataSplits
from mlops_classifier.evaluation import DECISION_THRESHOLD


@pytest.fixture
def artifact(fitted_pipeline: Pipeline, training_splits: DataSplits) -> ModelArtifact:
    return ModelArtifact(
        pipeline=fitted_pipeline,
        model_version="0.1.0+abc12345",
        feature_names=training_splits.train.feature_names,
        metrics={"roc_auc": 0.99},
        params={"c": 1.0},
        positive_class=POSITIVE_CLASS,
        run_id="abc12345",
    )


def test_defaults_record_the_runtime(artifact: ModelArtifact) -> None:
    assert artifact.sklearn_version == sklearn.__version__
    assert artifact.package_version == __version__
    assert artifact.threshold == DECISION_THRESHOLD
    assert artifact.trained_at.endswith("+00:00")


def test_round_trip_preserves_metadata(artifact: ModelArtifact, tmp_path: Path) -> None:
    path = save_artifact(artifact, tmp_path / "model.joblib")

    loaded = load_artifact(path)

    assert loaded.model_version == artifact.model_version
    assert loaded.run_id == artifact.run_id
    assert loaded.feature_names == artifact.feature_names
    assert loaded.metrics == artifact.metrics
    assert loaded.positive_class == POSITIVE_CLASS
    assert loaded.trained_at == artifact.trained_at


def test_round_trip_preserves_predictions(
    artifact: ModelArtifact, training_splits: DataSplits, tmp_path: Path
) -> None:
    """The point of the artifact: identical inference after a save/load cycle."""
    features = training_splits.test.features
    before = artifact.pipeline.predict_proba(features)

    loaded = load_artifact(save_artifact(artifact, tmp_path / "model.joblib"))

    np.testing.assert_allclose(loaded.pipeline.predict_proba(features), before)


def test_save_creates_missing_parent_directories(artifact: ModelArtifact, tmp_path: Path) -> None:
    path = save_artifact(artifact, tmp_path / "nested" / "deeper" / "model.joblib")

    assert path.is_file()


def test_feature_order_survives_the_round_trip(
    artifact: ModelArtifact, training_splits: DataSplits, tmp_path: Path
) -> None:
    """Column order is the serving contract; a reordering would skew predictions."""
    loaded = load_artifact(save_artifact(artifact, tmp_path / "model.joblib"))

    assert list(loaded.feature_names) == list(training_splits.train.features.columns)


def test_describe_omits_the_pipeline(artifact: ModelArtifact) -> None:
    described = artifact.describe()

    assert "pipeline" not in described
    assert described["model_version"] == artifact.model_version
    assert described["n_features"] == len(artifact.feature_names)
    assert described["positive_class"] == POSITIVE_CLASS
    assert described["threshold"] == DECISION_THRESHOLD
    assert described["sklearn_version"] == sklearn.__version__


def test_missing_file_raises_a_typed_error(tmp_path: Path) -> None:
    with pytest.raises(ModelArtifactError, match="no model artifact"):
        load_artifact(tmp_path / "absent.joblib")


def test_directory_in_place_of_a_file_raises(tmp_path: Path) -> None:
    (tmp_path / "model.joblib").mkdir()

    with pytest.raises(ModelArtifactError, match="no model artifact"):
        load_artifact(tmp_path / "model.joblib")


def test_corrupt_file_raises_a_typed_error(tmp_path: Path) -> None:
    path = tmp_path / "model.joblib"
    path.write_bytes(b"not a pickle at all")

    with pytest.raises(ModelArtifactError, match="could not deserialise"):
        load_artifact(path)


def test_wrong_payload_type_raises(tmp_path: Path) -> None:
    path = tmp_path / "model.joblib"
    joblib.dump({"pipeline": "nope"}, path)

    with pytest.raises(ModelArtifactError, match="expected ModelArtifact"):
        load_artifact(path)


def test_sklearn_version_mismatch_is_warned_not_fatal(
    artifact: ModelArtifact, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Version skew is the likeliest silent inference bug, so it must be visible."""
    stale = ModelArtifact(
        pipeline=artifact.pipeline,
        model_version=artifact.model_version,
        feature_names=artifact.feature_names,
        metrics=artifact.metrics,
        params=artifact.params,
        positive_class=artifact.positive_class,
        sklearn_version="0.0.1-ancient",
    )
    path = save_artifact(stale, tmp_path / "model.joblib")

    with caplog.at_level(logging.WARNING):
        loaded = load_artifact(path)

    assert loaded.sklearn_version == "0.0.1-ancient"
    assert "scikit-learn version differs" in caplog.text


def test_matching_sklearn_version_does_not_warn(
    artifact: ModelArtifact, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = save_artifact(artifact, tmp_path / "model.joblib")

    with caplog.at_level(logging.WARNING):
        load_artifact(path)

    assert "scikit-learn version differs" not in caplog.text


def test_artifact_is_immutable(artifact: ModelArtifact) -> None:
    with pytest.raises(AttributeError):
        artifact.model_version = "tampered"  # type: ignore[misc]
