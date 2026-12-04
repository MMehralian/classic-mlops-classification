"""Behaviour of metric computation and evaluation reports.

A stub estimator is used for the arithmetic so expected metric values can be
computed by hand; the real fitted pipeline covers the integration.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from mlops_classifier.data import NEGATIVE_CLASS, POSITIVE_CLASS, Dataset, DataSplits
from mlops_classifier.evaluation import (
    DECISION_THRESHOLD,
    classification_report_text,
    confusion_matrix_frame,
    evaluate,
    positive_probabilities,
)


class StubPipeline:
    """Minimal stand-in exposing the two attributes the evaluation code uses."""

    def __init__(self, probabilities: list[float], classes: list[int]) -> None:
        self.classes_ = np.array(classes)
        positive = np.asarray(probabilities)
        columns = [1.0 - positive, positive] if classes[0] == 0 else [positive, 1.0 - positive]
        self._probabilities = np.column_stack(columns)

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        assert len(features) == len(self._probabilities)
        return self._probabilities


def make_data(targets: list[int]) -> Dataset:
    features = pd.DataFrame({"mean_radius": [float(i) for i in range(len(targets))]})
    return Dataset(features=features, target=pd.Series(targets, name="malignant"))


def as_pipeline(stub: StubPipeline) -> Pipeline:
    """Satisfy the annotation; only duck-typed attributes are touched."""
    return stub  # type: ignore[return-value]


# --- Probability column selection --------------------------------------------


def test_positive_probabilities_uses_class_ordering() -> None:
    """The column is found via classes_, not assumed to be index 1."""
    probabilities = [0.1, 0.9, 0.6]
    data = make_data([0, 1, 1])

    normal = positive_probabilities(as_pipeline(StubPipeline(probabilities, [0, 1])), data.features)
    reversed_order = positive_probabilities(
        as_pipeline(StubPipeline(probabilities, [1, 0])), data.features
    )

    np.testing.assert_allclose(normal, probabilities)
    np.testing.assert_allclose(reversed_order, probabilities)


# --- Metrics ------------------------------------------------------------------


def test_perfect_predictions_score_one() -> None:
    data = make_data([0, 1, 0, 1])
    stub = StubPipeline([0.01, 0.99, 0.02, 0.98], [0, 1])

    metrics = evaluate(as_pipeline(stub), data)

    assert metrics.accuracy == 1.0
    assert metrics.precision == 1.0
    assert metrics.recall == 1.0
    assert metrics.f1 == 1.0
    assert metrics.roc_auc == 1.0


def test_metrics_describe_the_malignant_class() -> None:
    """Two malignant cases, one detected: recall must be 0.5, not 1.0."""
    data = make_data([1, 1, 0, 0])
    stub = StubPipeline([0.9, 0.1, 0.1, 0.1], [0, 1])

    metrics = evaluate(as_pipeline(stub), data)

    assert metrics.recall == pytest.approx(0.5)
    assert metrics.precision == pytest.approx(1.0)
    assert metrics.accuracy == pytest.approx(0.75)
    assert metrics.f1 == pytest.approx(2 / 3)


def test_threshold_shifts_recall_and_precision() -> None:
    data = make_data([1, 1, 0, 0])
    stub = StubPipeline([0.9, 0.6, 0.4, 0.1], [0, 1])

    strict = evaluate(as_pipeline(stub), data, threshold=0.8)
    lenient = evaluate(as_pipeline(stub), data, threshold=0.3)

    assert strict.recall == pytest.approx(0.5)
    assert lenient.recall == pytest.approx(1.0)
    assert lenient.precision == pytest.approx(2 / 3)


def test_roc_auc_is_independent_of_threshold() -> None:
    data = make_data([1, 1, 0, 0])
    stub = StubPipeline([0.9, 0.6, 0.4, 0.1], [0, 1])

    assert evaluate(as_pipeline(stub), data, threshold=0.8).roc_auc == pytest.approx(
        evaluate(as_pipeline(stub), data, threshold=0.3).roc_auc
    )


def test_threshold_is_inclusive_at_the_boundary() -> None:
    """A probability exactly at the threshold counts as malignant."""
    data = make_data([1, 0])
    stub = StubPipeline([DECISION_THRESHOLD, 0.0], [0, 1])

    metrics = evaluate(as_pipeline(stub), data)

    assert metrics.recall == pytest.approx(1.0)
    assert metrics.accuracy == pytest.approx(1.0)


def test_metrics_as_dict_exposes_all_five() -> None:
    data = make_data([0, 1])
    metrics = evaluate(as_pipeline(StubPipeline([0.1, 0.9], [0, 1])), data)

    assert set(metrics.as_dict()) == {"accuracy", "precision", "recall", "f1", "roc_auc"}


# --- Reports ------------------------------------------------------------------


def test_confusion_matrix_orientation_is_labelled() -> None:
    data = make_data([1, 1, 0, 0])
    stub = StubPipeline([0.9, 0.1, 0.1, 0.9], [0, 1])

    matrix = confusion_matrix_frame(as_pipeline(stub), data)

    assert list(matrix.index) == [f"actual_{NEGATIVE_CLASS}", f"actual_{POSITIVE_CLASS}"]
    assert list(matrix.columns) == [
        f"predicted_{NEGATIVE_CLASS}",
        f"predicted_{POSITIVE_CLASS}",
    ]
    # One false positive, one false negative, one of each correct.
    assert matrix.loc[f"actual_{POSITIVE_CLASS}", f"predicted_{POSITIVE_CLASS}"] == 1
    assert matrix.loc[f"actual_{POSITIVE_CLASS}", f"predicted_{NEGATIVE_CLASS}"] == 1
    assert matrix.loc[f"actual_{NEGATIVE_CLASS}", f"predicted_{POSITIVE_CLASS}"] == 1
    assert matrix.loc[f"actual_{NEGATIVE_CLASS}", f"predicted_{NEGATIVE_CLASS}"] == 1
    assert int(matrix.to_numpy().sum()) == 4


def test_confusion_matrix_keeps_both_classes_when_one_is_absent() -> None:
    """A split-free single-class batch must still produce a 2x2 matrix."""
    data = make_data([1, 1])
    stub = StubPipeline([0.9, 0.8], [0, 1])

    matrix = confusion_matrix_frame(as_pipeline(stub), data)

    assert matrix.shape == (2, 2)


def test_classification_report_names_both_classes() -> None:
    data = make_data([0, 1])
    stub = StubPipeline([0.1, 0.9], [0, 1])

    report = classification_report_text(as_pipeline(stub), data)

    assert POSITIVE_CLASS in report
    assert NEGATIVE_CLASS in report
    assert "precision" in report


# --- Integration with the real pipeline ---------------------------------------


def test_real_pipeline_scores_within_expected_range(
    fitted_pipeline: Pipeline, training_splits: DataSplits
) -> None:
    metrics = evaluate(fitted_pipeline, training_splits.validation)

    assert 0.9 < metrics.accuracy <= 1.0
    assert 0.9 < metrics.roc_auc <= 1.0
    assert 0.8 < metrics.recall <= 1.0


def test_real_confusion_matrix_totals_match_the_split(
    fitted_pipeline: Pipeline, training_splits: DataSplits
) -> None:
    matrix = confusion_matrix_frame(fitted_pipeline, training_splits.validation)

    assert int(matrix.to_numpy().sum()) == training_splits.validation.n_samples
