"""Behaviour of the environment-driven settings model."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from mlops_classifier import config as config_module
from mlops_classifier.config import Settings, find_project_root, get_settings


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


def test_default_output_paths_are_anchored_to_the_repository_root() -> None:
    """Relative defaults scatter the model into whichever directory you ran from."""
    settings = build_settings()
    root = find_project_root()

    assert settings.model_path == root / "artifacts/models/logistic_regression/model.joblib"
    assert settings.reports_dir == root / "artifacts/metrics"
    assert settings.model_path.is_absolute()
    assert settings.reports_dir.is_absolute()


def test_output_paths_are_independent_of_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from_root = build_settings()

    nested = tmp_path / "some" / "subdir"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)

    assert build_settings().model_path == from_root.model_path
    assert build_settings().reports_dir == from_root.reports_dir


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
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:////srv/mlflow/store.db")

    settings = build_settings()

    assert settings.app_env == "production"
    assert settings.is_production is True
    assert settings.log_level == "WARNING"
    assert settings.random_seed == 7
    assert settings.mlflow_tracking_uri == "sqlite:////srv/mlflow/store.db"


# --- Local MLflow tracking ----------------------------------------------------


def test_tracking_defaults_to_local_sqlite() -> None:
    """Regression test: an http default makes MLflow use its REST client.

    That is what produced ``403`` from the unrelated service occupying port
    5000, instead of tracking locally.
    """
    settings = build_settings()

    assert settings.mlflow_tracking_uri.startswith("sqlite:///")
    assert settings.mlflow_tracking_uri.endswith("mlflow.db")
    assert "http://" not in settings.mlflow_tracking_uri
    assert "https://" not in settings.mlflow_tracking_uri
    assert settings.uses_local_tracking is True


def test_default_tracking_uri_points_at_the_repository_root() -> None:
    settings = build_settings()
    expected = find_project_root() / "mlflow.db"

    assert settings.mlflow_tracking_uri == f"sqlite:///{expected}"
    assert Path(settings.mlflow_tracking_uri.removeprefix("sqlite:///")).is_absolute()


def test_artifacts_default_to_a_local_directory_in_the_project() -> None:
    settings = build_settings()

    assert settings.mlflow_artifacts_dir == find_project_root() / "mlartifacts"
    assert settings.mlflow_artifacts_dir.is_absolute()
    assert settings.mlflow_artifact_uri.startswith("file://")
    assert settings.mlflow_artifact_uri.endswith("mlartifacts")


def test_tracking_configuration_is_independent_of_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Running from a subdirectory must not create a second, empty store."""
    from_root = build_settings()

    nested = tmp_path / "deeply" / "nested"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    from_elsewhere = build_settings()

    assert from_elsewhere.mlflow_tracking_uri == from_root.mlflow_tracking_uri
    assert from_elsewhere.mlflow_artifacts_dir == from_root.mlflow_artifacts_dir


def test_find_project_root_detects_the_repository() -> None:
    root = find_project_root()

    assert (root / "pyproject.toml").is_file()
    assert (root / "src" / "mlops_classifier").is_dir()


def test_find_project_root_falls_back_to_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A container installing the package non-editable has no repo markers."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config_module, "ROOT_MARKERS", ("definitely-not-present.toml",))

    assert find_project_root() == tmp_path.resolve()


def test_remote_tracking_is_still_possible_through_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Local by default, not local by force: phase 5 needs a server URI."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")

    settings = build_settings()

    assert settings.mlflow_tracking_uri == "http://mlflow:5000"
    assert settings.uses_local_tracking is False


def test_relative_artifacts_override_is_resolved_to_an_absolute_uri(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``Path.as_uri`` rejects relative paths, so they must be resolved first."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_ARTIFACTS_DIR", "mlartifacts")

    settings = build_settings()

    assert settings.mlflow_artifact_uri == (tmp_path.resolve() / "mlartifacts").as_uri()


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
