"""Behaviour of the environment-driven settings model."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from mlops_classifier.config import Settings, get_settings


def build_settings(**overrides: object) -> Settings:
    """Construct settings ignoring any on-disk ``.env`` file."""
    return Settings(_env_file=None, **overrides)


def test_defaults_are_usable_without_any_environment() -> None:
    settings = build_settings()

    assert settings.app_env == "local"
    assert settings.log_level == "INFO"
    assert settings.log_format == "json"
    assert settings.random_seed == 42
    assert settings.is_production is False
    assert settings.model_path.name == "model.joblib"


def test_default_output_paths_are_relative_to_the_working_directory() -> None:
    """Absolute defaults derived from the source tree break once installed non-editable."""
    settings = build_settings()

    assert not settings.model_path.is_absolute()
    assert not settings.reports_dir.is_absolute()
    assert settings.model_path == Path("artifacts/models/logistic_regression/model.joblib")
    assert settings.reports_dir == Path("artifacts/metrics")


def test_output_paths_accept_absolute_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deployments mount a volume and point both at it."""
    monkeypatch.setenv("MODEL_PATH", "/mnt/models/current.joblib")
    monkeypatch.setenv("REPORTS_DIR", "/mnt/metrics")

    settings = build_settings()

    assert settings.model_path == Path("/mnt/models/current.joblib")
    assert settings.reports_dir == Path("/mnt/metrics")


def test_environment_variables_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("LOG_LEVEL", "warning")
    monkeypatch.setenv("RANDOM_SEED", "7")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")

    settings = build_settings()

    assert settings.app_env == "production"
    assert settings.is_production is True
    assert settings.log_level == "WARNING"
    assert settings.random_seed == 7
    assert settings.mlflow_tracking_uri == "http://mlflow:5000"


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("LOG_LEVEL", "verbose"),
        ("LOG_FORMAT", "yaml"),
        ("APP_ENV", "staging"),
        ("RANDOM_SEED", "not-an-int"),
        ("TEST_SIZE", "1.5"),
        ("TEST_SIZE", "0"),
        ("VALIDATION_SIZE", "-0.1"),
    ],
)
def test_invalid_values_are_rejected(
    monkeypatch: pytest.MonkeyPatch, variable: str, value: str
) -> None:
    monkeypatch.setenv(variable, value)

    with pytest.raises(ValidationError):
        build_settings()


def test_split_sizes_must_leave_a_training_set() -> None:
    with pytest.raises(ValidationError, match=re.escape("must be < 1.0")):
        build_settings(test_size=0.5, validation_size=0.5)


def test_settings_are_immutable() -> None:
    settings = build_settings()

    with pytest.raises(ValidationError):
        settings.log_level = "DEBUG"


def test_get_settings_is_cached_until_cleared(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_NAME", "first")
    first = get_settings()

    monkeypatch.setenv("APP_NAME", "second")
    assert get_settings() is first

    get_settings.cache_clear()
    assert get_settings().app_name == "second"
