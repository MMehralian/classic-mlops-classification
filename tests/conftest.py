"""Shared fixtures that keep configuration and logging tests hermetic."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from mlops_classifier.artifact import ModelArtifact, save_artifact
from mlops_classifier.config import Settings, get_settings
from mlops_classifier.data import POSITIVE_CLASS, DataSplits, load_splits
from mlops_classifier.model import ModelParams, build_pipeline
from mlops_classifier.service import PredictionService

# Every environment variable the Settings model reads. Cleared per test so a
# developer's local shell or .env cannot change assertions.
SETTING_ENV_VARS = (
    "APP_NAME",
    "APP_ENV",
    "LOG_LEVEL",
    "LOG_FORMAT",
    "RANDOM_SEED",
    "TEST_SIZE",
    "VALIDATION_SIZE",
    "MLFLOW_TRACKING_URI",
    "MLFLOW_ARTIFACTS_DIR",
    "MLFLOW_EXPERIMENT_NAME",
    "MODEL_PATH",
    "REPORTS_DIR",
)


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Remove setting env vars and reset the settings cache around each test."""
    for name in SETTING_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def _restore_root_logger() -> Iterator[None]:
    """Snapshot and restore root logger state mutated by ``configure_logging``."""
    root = logging.getLogger()
    handlers = root.handlers[:]
    level = root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)


@pytest.fixture(scope="session")
def default_settings() -> Settings:
    """Settings with defaults only, immune to any on-disk ``.env``."""
    return Settings(_env_file=None)


@pytest.fixture(scope="session")
def training_splits(default_settings: Settings) -> DataSplits:
    """The 341/114/114 split, loaded once for the whole session."""
    return load_splits(default_settings)


@pytest.fixture(scope="session")
def fitted_pipeline(training_splits: DataSplits, default_settings: Settings) -> Pipeline:
    """A pipeline fitted on the training split only, for evaluation tests."""
    pipeline = build_pipeline(ModelParams(), random_seed=default_settings.random_seed)
    pipeline.fit(training_splits.train.features, training_splits.train.target)
    return pipeline


# --- Serving fixtures ---------------------------------------------------------
#
# Built from a locally fitted pipeline rather than from a training run, so the
# serving tests need neither MLflow nor a previously trained artifact on disk.


@pytest.fixture(scope="session")
def artifact(fitted_pipeline: Pipeline, training_splits: DataSplits) -> ModelArtifact:
    """A serving artifact wrapping the session's fitted pipeline."""
    return ModelArtifact(
        pipeline=fitted_pipeline,
        model_version="0.1.0+testrun",
        feature_names=tuple(training_splits.train.feature_names),
        metrics={"accuracy": 0.9737, "recall": 0.9524},
        params=ModelParams().as_dict(),
        positive_class=POSITIVE_CLASS,
        run_id="0123456789abcdef",
    )


@pytest.fixture(scope="session")
def artifact_file(artifact: ModelArtifact, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The artifact serialised to disk, as the API loads it."""
    path = tmp_path_factory.mktemp("models") / "model.joblib"
    return save_artifact(artifact, path)


@pytest.fixture
def service(artifact: ModelArtifact) -> PredictionService:
    return PredictionService(artifact)


def _sample_of_class(splits: DataSplits, target: int) -> dict[str, float]:
    """One test-split row of the requested class, as a JSON-safe dict.

    Values are cast to built-in floats because numpy scalars are not JSON
    serialisable, and these dicts are posted as request bodies.
    """
    rows = splits.test.features[splits.test.target == target]
    row: pd.Series = rows.iloc[0]
    return {name: float(value) for name, value in row.items()}


@pytest.fixture(scope="session")
def malignant_sample(training_splits: DataSplits) -> dict[str, float]:
    """A real malignant row from the held-out test split."""
    return _sample_of_class(training_splits, 1)


@pytest.fixture(scope="session")
def benign_sample(training_splits: DataSplits) -> dict[str, float]:
    """A real benign row from the held-out test split."""
    return _sample_of_class(training_splits, 0)
