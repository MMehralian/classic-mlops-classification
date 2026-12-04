"""Shared fixtures that keep configuration and logging tests hermetic."""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest
from sklearn.pipeline import Pipeline

from mlops_classifier.config import Settings, get_settings
from mlops_classifier.data import DataSplits, load_splits
from mlops_classifier.model import ModelParams, build_pipeline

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
