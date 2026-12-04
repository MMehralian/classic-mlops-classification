"""Behaviour of the model pipeline definition.

The load-bearing test here is that the scaler derives its statistics from the
rows it was fitted on and nothing else: that is the property which makes the
Pipeline leakage-safe.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from mlops_classifier.config import Settings
from mlops_classifier.data import DataSplits, load_dataset
from mlops_classifier.model import (
    CANDIDATE_PARAMS,
    CLASSIFIER_STEP,
    SCALER_STEP,
    ModelParams,
    build_pipeline,
)


def test_pipeline_structure() -> None:
    pipeline = build_pipeline(ModelParams(), random_seed=42)

    assert list(pipeline.named_steps) == [SCALER_STEP, CLASSIFIER_STEP]
    assert isinstance(pipeline.named_steps[SCALER_STEP], StandardScaler)
    assert isinstance(pipeline.named_steps[CLASSIFIER_STEP], LogisticRegression)


def test_params_reach_the_estimator() -> None:
    params = ModelParams(c=0.25, class_weight="balanced", max_iter=500)

    classifier = build_pipeline(params, random_seed=7).named_steps[CLASSIFIER_STEP]

    assert classifier.C == 0.25
    assert classifier.class_weight == "balanced"
    assert classifier.max_iter == 500
    assert classifier.solver == "lbfgs"
    assert classifier.random_state == 7


def test_pipeline_is_returned_unfitted() -> None:
    pipeline = build_pipeline(ModelParams(), random_seed=42)

    assert not hasattr(pipeline.named_steps[SCALER_STEP], "mean_")


def test_candidate_grid_is_distinct_and_ordered() -> None:
    assert len(CANDIDATE_PARAMS) == 8
    assert len(set(CANDIDATE_PARAMS)) == len(CANDIDATE_PARAMS)
    assert {p.class_weight for p in CANDIDATE_PARAMS} == {None, "balanced"}
    assert {p.c for p in CANDIDATE_PARAMS} == {0.01, 0.1, 1.0, 10.0}


def test_params_as_dict_is_flat() -> None:
    values = ModelParams().as_dict()

    assert values == {
        "c": 1.0,
        "class_weight": None,
        "solver": "lbfgs",
        "max_iter": 1000,
    }


def test_scaler_statistics_come_only_from_the_fitted_rows(
    training_splits: DataSplits, default_settings: Settings
) -> None:
    """Scaling inside the Pipeline is what prevents preprocessing leakage."""
    train = training_splits.train
    pipeline = build_pipeline(ModelParams(), random_seed=default_settings.random_seed)
    pipeline.fit(train.features, train.target)

    scaler = pipeline.named_steps[SCALER_STEP]
    np.testing.assert_allclose(scaler.mean_, train.features.to_numpy().mean(axis=0))

    # The same statistics must not match the full dataset, which would mean
    # validation and test rows had influenced the transformation.
    full_mean = load_dataset().features.to_numpy().mean(axis=0)
    assert not np.allclose(scaler.mean_, full_mean)


def test_fitting_is_reproducible(training_splits: DataSplits) -> None:
    train = training_splits.train

    first = build_pipeline(ModelParams(), random_seed=42).fit(train.features, train.target)
    second = build_pipeline(ModelParams(), random_seed=42).fit(train.features, train.target)

    np.testing.assert_allclose(
        first.named_steps[CLASSIFIER_STEP].coef_,
        second.named_steps[CLASSIFIER_STEP].coef_,
    )


def test_classes_are_ordered_negative_then_positive(training_splits: DataSplits) -> None:
    """Serving relies on this ordering when locating the probability column."""
    train = training_splits.train
    pipeline = build_pipeline(ModelParams(), random_seed=42).fit(train.features, train.target)

    assert list(pipeline.classes_) == [0, 1]


def test_params_are_immutable() -> None:
    params = ModelParams()

    with pytest.raises(AttributeError):
        params.c = 2.0  # type: ignore[misc]
