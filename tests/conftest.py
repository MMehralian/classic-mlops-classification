"""Shared fixtures that keep configuration and logging tests hermetic."""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest

from mlops_classifier.config import get_settings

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
    "MLFLOW_EXPERIMENT_NAME",
    "MODEL_PATH",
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
