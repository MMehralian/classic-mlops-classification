"""Behaviour of dataset loading and splitting.

The assertions that matter most here are the positive-class encoding, the absence
of overlap between splits, and the realised split proportions: each is a silent
failure mode that would otherwise only surface as misleading metrics.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer

from mlops_classifier.config import Settings
from mlops_classifier.data import (
    POSITIVE_CLASS,
    TARGET_NAME,
    Dataset,
    DataSplits,
    load_dataset,
    load_splits,
    split_dataset,
    summarise_splits,
)

EXPECTED_SAMPLES = 569
EXPECTED_FEATURES = 30
EXPECTED_MALIGNANT = 212
EXPECTED_BENIGN = 357


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    return load_dataset()


@pytest.fixture(scope="module")
def splits(dataset: Dataset) -> DataSplits:
    return split_dataset(dataset, test_size=0.2, validation_size=0.2, random_seed=42)


# --- Loading -----------------------------------------------------------------


def test_dataset_shape_and_quality(dataset: Dataset) -> None:
    assert dataset.n_samples == EXPECTED_SAMPLES
    assert dataset.features.shape == (EXPECTED_SAMPLES, EXPECTED_FEATURES)
    assert not dataset.features.isna().to_numpy().any()
    assert dataset.target.notna().all()
    assert dataset.target.name == TARGET_NAME


def test_malignant_is_the_positive_class(dataset: Dataset) -> None:
    """scikit-learn encodes malignant as 0; this must be inverted to 1."""
    raw = load_breast_cancer()
    assert next(iter(raw.target_names)) == POSITIVE_CLASS

    expected = (raw.target == 0).astype("int64")
    assert np.array_equal(dataset.target.to_numpy(), expected)
    assert int(dataset.target.sum()) == EXPECTED_MALIGNANT
    assert int((dataset.target == 0).sum()) == EXPECTED_BENIGN


def test_target_is_binary_integer(dataset: Dataset) -> None:
    assert dataset.target.dtype == np.int64
    assert set(dataset.target.unique()) == {0, 1}


def test_feature_names_are_valid_identifiers(dataset: Dataset) -> None:
    names = dataset.feature_names

    assert len(names) == EXPECTED_FEATURES
    assert all(name.isidentifier() for name in names)
    assert not any(" " in name for name in names)
    assert names[0] == "mean_radius"
    assert names[-1] == "worst_fractal_dimension"


def test_feature_order_matches_upstream(dataset: Dataset) -> None:
    """Column order is the serving contract, so it must track the source exactly."""
    upstream = [str(name).replace(" ", "_") for name in load_breast_cancer().feature_names]
    assert list(dataset.feature_names) == upstream


def test_positive_rate_matches_class_counts(dataset: Dataset) -> None:
    assert dataset.positive_rate == pytest.approx(EXPECTED_MALIGNANT / EXPECTED_SAMPLES)


# --- Splitting ---------------------------------------------------------------


def test_splits_are_disjoint_and_exhaustive(splits: DataSplits, dataset: Dataset) -> None:
    """No row may appear in more than one split: the basic leakage check."""
    train = set(splits.train.features.index)
    validation = set(splits.validation.features.index)
    test = set(splits.test.features.index)

    assert train.isdisjoint(validation)
    assert train.isdisjoint(test)
    assert validation.isdisjoint(test)
    assert train | validation | test == set(dataset.features.index)


def test_features_and_target_stay_aligned(splits: DataSplits) -> None:
    """A row's features and its label must not drift apart during splitting."""
    for split in (splits.train, splits.validation, splits.test):
        assert list(split.features.index) == list(split.target.index)


def test_realised_proportions_match_configured_fractions(splits: DataSplits) -> None:
    """Both fractions are of the full dataset, not of the post-test remainder.

    Taking validation_size directly from the remainder would yield 0.16 here and
    fail this assertion.
    """
    total = EXPECTED_SAMPLES
    assert splits.test.n_samples / total == pytest.approx(0.2, abs=0.01)
    assert splits.validation.n_samples / total == pytest.approx(0.2, abs=0.01)
    assert splits.train.n_samples / total == pytest.approx(0.6, abs=0.01)
    assert splits.train.n_samples + splits.validation.n_samples + splits.test.n_samples == total


def test_splits_preserve_class_balance(splits: DataSplits, dataset: Dataset) -> None:
    for split in (splits.train, splits.validation, splits.test):
        assert split.positive_rate == pytest.approx(dataset.positive_rate, abs=0.02)


def test_split_is_reproducible_for_a_fixed_seed(dataset: Dataset) -> None:
    first = split_dataset(dataset, test_size=0.2, validation_size=0.2, random_seed=42)
    second = split_dataset(dataset, test_size=0.2, validation_size=0.2, random_seed=42)

    for a, b in (
        (first.train, second.train),
        (first.validation, second.validation),
        (first.test, second.test),
    ):
        assert list(a.features.index) == list(b.features.index)
        assert np.array_equal(a.target.to_numpy(), b.target.to_numpy())


def test_different_seeds_produce_different_assignments(dataset: Dataset) -> None:
    first = split_dataset(dataset, test_size=0.2, validation_size=0.2, random_seed=42)
    other = split_dataset(dataset, test_size=0.2, validation_size=0.2, random_seed=7)

    assert list(first.test.features.index) != list(other.test.features.index)


def test_split_keeps_all_feature_columns(splits: DataSplits, dataset: Dataset) -> None:
    for split in (splits.train, splits.validation, splits.test):
        assert split.feature_names == dataset.feature_names


@pytest.mark.parametrize(
    ("test_size", "validation_size"),
    [
        (0.0, 0.2),
        (1.0, 0.2),
        (-0.1, 0.2),
        (0.2, 0.0),
        (0.2, 1.0),
        (0.6, 0.5),
        (0.5, 0.5),
    ],
)
def test_invalid_split_sizes_are_rejected(
    dataset: Dataset, test_size: float, validation_size: float
) -> None:
    with pytest.raises(ValueError, match="must be"):
        split_dataset(
            dataset,
            test_size=test_size,
            validation_size=validation_size,
            random_seed=42,
        )


# --- Wiring and summary ------------------------------------------------------


def test_load_splits_uses_supplied_settings() -> None:
    settings = Settings(_env_file=None, test_size=0.1, validation_size=0.1, random_seed=123)

    splits = load_splits(settings)

    assert splits.test.n_samples / EXPECTED_SAMPLES == pytest.approx(0.1, abs=0.01)
    assert splits.validation.n_samples / EXPECTED_SAMPLES == pytest.approx(0.1, abs=0.01)
    assert splits.train.n_samples / EXPECTED_SAMPLES == pytest.approx(0.8, abs=0.01)


def test_summarise_splits_reports_sizes_and_balance(splits: DataSplits) -> None:
    summary = summarise_splits(splits)

    assert summary["n_features"] == EXPECTED_FEATURES
    assert summary["n_train"] == splits.train.n_samples
    assert summary["n_validation"] == splits.validation.n_samples
    assert summary["n_test"] == splits.test.n_samples
    assert summary["positive_rate_train"] == pytest.approx(splits.train.positive_rate, abs=1e-4)
    assert all(isinstance(value, int | float) for value in summary.values())


def test_dataset_is_immutable(dataset: Dataset) -> None:
    with pytest.raises(AttributeError):
        dataset.target = dataset.target  # type: ignore[misc]
