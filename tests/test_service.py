"""Scoring behaviour of the prediction service, without an HTTP layer."""

from __future__ import annotations

import dataclasses

import pytest
from sklearn.pipeline import Pipeline

from mlops_classifier.artifact import ModelArtifact
from mlops_classifier.config import Settings
from mlops_classifier.data import DataSplits, feature_names
from mlops_classifier.evaluation import positive_probabilities
from mlops_classifier.model import ModelParams, build_pipeline
from mlops_classifier.service import CLASS_LABELS, PredictionError, PredictionService


def test_class_labels_make_malignant_the_positive_class() -> None:
    """The project inverts scikit-learn's encoding; this is the whole point of it."""
    assert CLASS_LABELS == {0: "benign", 1: "malignant"}


def test_model_type_reports_the_estimator(service: PredictionService) -> None:
    assert service.model_type == "LogisticRegression"


def test_describe_publishes_the_contract(service: PredictionService) -> None:
    described = service.describe()

    assert described["classes"] == {"0": "benign", "1": "malignant"}
    assert described["n_features"] == 30
    assert described["positive_class"] == "malignant"
    assert described["pipeline_steps"] == ["scaler", "classifier"]


def test_probabilities_are_keyed_by_label_and_sum_to_one(
    service: PredictionService, malignant_sample: dict[str, float]
) -> None:
    prediction = service.predict(malignant_sample)

    assert set(prediction.probabilities) == {"malignant", "benign"}
    assert sum(prediction.probabilities.values()) == pytest.approx(1.0)


def test_probability_mapping_matches_the_fitted_class_order(
    service: PredictionService,
    fitted_pipeline: Pipeline,
    training_splits: DataSplits,
) -> None:
    """Cross-check against the independent ``classes_``-aware helper.

    If either implementation assumed a column position, the two would disagree.
    """
    rows = training_splits.test.features.head(10)
    expected = positive_probabilities(fitted_pipeline, rows)

    actual = [service.predict(row).probabilities["malignant"] for _, row in rows.iterrows()]

    assert actual == pytest.approx(list(expected))


def test_key_order_does_not_change_the_result(
    service: PredictionService, malignant_sample: dict[str, float]
) -> None:
    """The frame is built in the fitted column order, not the caller's order."""
    reversed_order = dict(reversed(list(malignant_sample.items())))

    assert service.predict(reversed_order) == service.predict(malignant_sample)


def test_missing_features_are_rejected(
    service: PredictionService, malignant_sample: dict[str, float]
) -> None:
    incomplete = {k: v for k, v in malignant_sample.items() if k != "mean_radius"}

    with pytest.raises(PredictionError, match="mean_radius"):
        service.predict(incomplete)


# --- The stored threshold, not an implicit 0.5 --------------------------------


def test_threshold_comes_from_the_artifact(
    artifact: ModelArtifact, malignant_sample: dict[str, float]
) -> None:
    """A threshold above P(malignant) must flip the decision to benign.

    Guards against a future refactor reaching for ``pipeline.predict``, which
    would silently ignore the artifact's threshold.
    """
    baseline = PredictionService(artifact).predict(malignant_sample)
    assert baseline.prediction == 1

    strict = dataclasses.replace(artifact, threshold=baseline.probabilities["malignant"] + 1e-9)
    flipped = PredictionService(strict).predict(malignant_sample)

    assert flipped.prediction == 0
    assert flipped.predicted_label == "benign"
    # Only the decision changes; the probabilities are threshold-independent.
    assert flipped.probabilities == baseline.probabilities


# --- Artifact validation at construction time --------------------------------


def test_artifact_with_unexpected_features_is_rejected(artifact: ModelArtifact) -> None:
    broken = dataclasses.replace(artifact, feature_names=("mean_radius", "not_a_feature"))

    with pytest.raises(PredictionError, match="feature names do not match"):
        PredictionService(broken)


def test_artifact_with_unmappable_classes_is_rejected(
    artifact: ModelArtifact, training_splits: DataSplits, default_settings: Settings
) -> None:
    """A model predicting codes outside the label map cannot be served.

    Doubling the target relabels malignant from 1 to 2, which no longer
    corresponds to any entry in ``CLASS_LABELS``.
    """
    pipeline = build_pipeline(ModelParams(), random_seed=default_settings.random_seed)
    pipeline.fit(training_splits.train.features, training_splits.train.target * 2)

    with pytest.raises(PredictionError, match="no label mapping"):
        PredictionService(dataclasses.replace(artifact, pipeline=pipeline))


def test_artifact_matching_the_dataset_contract_is_accepted(artifact: ModelArtifact) -> None:
    assert set(artifact.feature_names) == set(feature_names())
    assert PredictionService(artifact).artifact is artifact
