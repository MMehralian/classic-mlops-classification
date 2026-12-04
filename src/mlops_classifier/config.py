"""Application configuration, read exclusively from environment variables.

Every setting has a safe local default so the project runs out of the box, while
deployments override values through the environment. Secrets are never defaulted
to a usable value and never committed.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Environment = Literal["local", "ci", "production"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
LogFormat = Literal["json", "text"]

# Files that mark the repository root. Used to anchor the MLflow store so that
# training and the MLflow UI agree on its location no matter where either is
# launched from.
ROOT_MARKERS = ("pyproject.toml", ".git")


def find_project_root() -> Path:
    """Locate the repository root, independent of the current directory.

    Searches upward from the working directory first, since that reflects where
    the user invoked the command, then upward from this module, which covers an
    editable install invoked from an unrelated directory. Falls back to the
    working directory when no marker exists, which is the right answer for a
    container that installs the package non-editable into a known WORKDIR.
    """
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        resolved = start.resolve()
        for directory in (resolved, *resolved.parents):
            if any((directory / marker).exists() for marker in ROOT_MARKERS):
                return directory
    return Path.cwd().resolve()


def default_tracking_uri() -> str:
    """Local SQLite tracking store at the repository root.

    SQLite rather than a bare directory because the MLflow UI needs a backend
    store it can query, and an absolute path because ``sqlite:///mlflow.db`` is
    resolved relative to the process working directory -- running training from
    a subdirectory would otherwise silently create a second, empty database.
    """
    return f"sqlite:///{find_project_root() / 'mlflow.db'}"


def default_artifacts_dir() -> Path:
    """Local artifact directory at the repository root."""
    return find_project_root() / "mlartifacts"


class Settings(BaseSettings):
    """Typed, validated application settings.

    Field names map directly to upper-case environment variables, e.g.
    ``log_level`` is set by ``LOG_LEVEL``. ``MLFLOW_TRACKING_URI`` intentionally
    matches the variable MLflow itself reads, so a single value configures both
    this application and the MLflow client.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        frozen=True,
    )

    app_name: str = "mlops-classifier"
    app_env: Environment = "local"

    log_level: LogLevel = "INFO"
    log_format: LogFormat = "json"

    # Reproducibility: a single seed drives splitting and model training.
    random_seed: int = 42

    # Fractions of the full dataset held out for test and validation.
    test_size: float = Field(default=0.2, gt=0.0, lt=1.0)
    validation_size: float = Field(default=0.2, gt=0.0, lt=1.0)

    # Local-only by default: a SQLite backend store and a project-local artifact
    # directory, so training needs no server and no external service. Any
    # scheme MLflow understands can be supplied through the environment; an
    # ``http(s)://`` value is what selects MLflow's REST client.
    mlflow_tracking_uri: str = Field(default_factory=default_tracking_uri)
    mlflow_artifacts_dir: Path = Field(default_factory=default_artifacts_dir)
    mlflow_experiment_name: str = "breast-cancer-classification"

    # Training outputs, anchored to the repository root like the MLflow store so
    # that running training from a subdirectory does not scatter the model and
    # metrics into that subdirectory. An absolute path from the environment
    # overrides them for deployments that mount a volume.
    #
    # The model directory is named after the algorithm so a second model type can
    # be added later without either one having to move.
    model_path: Path = Field(
        default_factory=lambda: (
            find_project_root() / "artifacts" / "models" / "logistic_regression" / "model.joblib"
        )
    )

    # Evaluation outputs: evaluation.json, classification_report.txt,
    # confusion_matrix.csv.
    reports_dir: Path = Field(default_factory=lambda: find_project_root() / "artifacts" / "metrics")

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper(cls, value: object) -> object:
        """Accept ``info`` as well as ``INFO`` from the environment."""
        return value.strip().upper() if isinstance(value, str) else value

    @field_validator("app_env", "log_format", mode="before")
    @classmethod
    def _lower(cls, value: object) -> object:
        """Accept ``Local`` or ``JSON`` as well as their lower-case forms."""
        return value.strip().lower() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _check_split_sizes(self) -> Self:
        """Guarantee a non-empty training split remains after both hold-outs."""
        if self.test_size + self.validation_size >= 1.0:
            msg = (
                "test_size + validation_size must be < 1.0 to leave a training split, "
                f"got {self.test_size} + {self.validation_size}"
            )
            raise ValueError(msg)
        return self

    @property
    def is_production(self) -> bool:
        """Whether the application runs in its deployed configuration."""
        return self.app_env == "production"

    @property
    def mlflow_artifact_uri(self) -> str:
        """Artifact directory as the ``file://`` URI MLflow expects.

        Resolved to an absolute path first: ``Path.as_uri`` rejects relative
        paths, so a relative value from the environment would otherwise fail
        here rather than at startup.
        """
        return self.mlflow_artifacts_dir.expanduser().resolve().as_uri()

    @property
    def uses_local_tracking(self) -> bool:
        """Whether tracking stays on this machine with no server involved."""
        return not self.mlflow_tracking_uri.startswith(("http://", "https://"))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings instance.

    Cached so configuration is parsed and validated exactly once. Tests that
    manipulate the environment must call ``get_settings.cache_clear()``.
    """
    return Settings()
