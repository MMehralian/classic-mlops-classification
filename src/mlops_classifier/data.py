"""Dataset loading and deterministic splitting for the breast cancer task.

Two deliberate contracts are established here.

**The positive class is malignant.** scikit-learn ships the Breast Cancer
Wisconsin target encoded as ``0 = malignant, 1 = benign``. This module inverts
that encoding so ``1`` means malignant, making recall and precision describe the
clinically costly class without any downstream reinterpretation.

**Column names are snake_case.** The upstream feature names contain spaces
("mean radius"), which cannot be Pydantic field names. Normalising once at load
time gives training and serving a single column contract and removes a source of
training-serving skew.

No transformation is fitted in this module. Splitting operates on raw features,
so there is no path for validation or test information to reach the training
split; preprocessing is fitted inside the training pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from mlops_classifier.config import Settings, get_settings
from mlops_classifier.logging_config import get_logger

logger = get_logger(__name__)

POSITIVE_CLASS = "malignant"
NEGATIVE_CLASS = "benign"
TARGET_NAME = "malignant"


@dataclass(frozen=True, slots=True)
class Dataset:
    """Features and binary target held together, used for the full set and each split."""

    features: pd.DataFrame
    target: pd.Series

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Column names in their fitted order."""
        return tuple(self.features.columns)

    @property
    def n_samples(self) -> int:
        return len(self.features)

    @property
    def positive_rate(self) -> float:
        """Proportion of malignant cases, used to verify stratification."""
        return float(self.target.mean())


@dataclass(frozen=True, slots=True)
class DataSplits:
    """The three disjoint splits produced from one dataset."""

    train: Dataset
    validation: Dataset
    test: Dataset


@lru_cache(maxsize=1)
def feature_names() -> tuple[str, ...]:
    """The 30 feature columns, snake_cased, in the order the loader produces them.

    The single source of truth for the column contract: training builds its frame
    from this, and the serving layer builds its request schema from it, so the two
    cannot drift apart. Cached because the loader parses a bundled CSV.
    """
    return tuple(str(name).replace(" ", "_") for name in load_breast_cancer().feature_names)


def load_dataset() -> Dataset:
    """Load the dataset with malignant as the positive class and snake_case columns."""
    bunch = load_breast_cancer()

    features = pd.DataFrame(bunch.data, columns=list(feature_names()))

    # Resolved from target_names rather than hardcoded, so an upstream change to
    # the label order cannot silently invert the positive class.
    positive_code = list(bunch.target_names).index(POSITIVE_CLASS)
    target = pd.Series(
        (bunch.target == positive_code).astype("int64"),
        name=TARGET_NAME,
    )

    logger.info(
        "dataset loaded",
        extra={
            "n_samples": len(features),
            "n_features": features.shape[1],
            "positive_class": POSITIVE_CLASS,
            "positive_rate": round(float(target.mean()), 4),
        },
    )
    return Dataset(features=features, target=target)


def split_dataset(
    dataset: Dataset,
    *,
    test_size: float,
    validation_size: float,
    random_seed: int,
) -> DataSplits:
    """Split into train, validation, and test sets, stratified and reproducible.

    ``test_size`` and ``validation_size`` are both fractions of the **full**
    dataset. The validation hold-out is therefore taken as
    ``validation_size / (1 - test_size)`` of the post-test remainder, so the
    realised proportions match the configured ones rather than being scaled down
    by the first split.

    Both stages stratify on the target and use ``random_seed``, so repeated calls
    with the same seed return identical row assignments.
    """
    if not 0.0 < test_size < 1.0:
        msg = f"test_size must be in (0, 1), got {test_size}"
        raise ValueError(msg)
    if not 0.0 < validation_size < 1.0:
        msg = f"validation_size must be in (0, 1), got {validation_size}"
        raise ValueError(msg)
    if test_size + validation_size >= 1.0:
        msg = (
            "test_size + validation_size must be < 1.0 to leave a training split, "
            f"got {test_size} + {validation_size}"
        )
        raise ValueError(msg)

    features_remaining, features_test, target_remaining, target_test = train_test_split(
        dataset.features,
        dataset.target,
        test_size=test_size,
        stratify=dataset.target,
        random_state=random_seed,
    )

    validation_share_of_remainder = validation_size / (1.0 - test_size)
    features_train, features_validation, target_train, target_validation = train_test_split(
        features_remaining,
        target_remaining,
        test_size=validation_share_of_remainder,
        stratify=target_remaining,
        random_state=random_seed,
    )

    splits = DataSplits(
        train=Dataset(features=features_train, target=target_train),
        validation=Dataset(features=features_validation, target=target_validation),
        test=Dataset(features=features_test, target=target_test),
    )

    logger.info("dataset split", extra=summarise_splits(splits))
    return splits


def load_splits(settings: Settings | None = None) -> DataSplits:
    """Load and split the dataset using the configured sizes and seed."""
    settings = settings or get_settings()
    return split_dataset(
        load_dataset(),
        test_size=settings.test_size,
        validation_size=settings.validation_size,
        random_seed=settings.random_seed,
    )


def summarise_splits(splits: DataSplits) -> dict[str, int | float]:
    """Flat split summary, suitable for structured logs and MLflow parameters."""
    summary: dict[str, int | float] = {"n_features": len(splits.train.feature_names)}
    for name, split in (
        ("train", splits.train),
        ("validation", splits.validation),
        ("test", splits.test),
    ):
        summary[f"n_{name}"] = split.n_samples
        summary[f"positive_rate_{name}"] = round(split.positive_rate, 4)
    return summary
