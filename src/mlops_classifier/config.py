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

    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "breast-cancer-classification"

    # Training outputs. Both defaults are deliberately relative: they resolve
    # against the working directory, which keeps them correct inside a container
    # regardless of where the package itself is installed. An absolute path from
    # the environment overrides them for deployments that mount a volume.
    #
    # The model directory is named after the algorithm so a second model type can
    # be added later without either one having to move.
    model_path: Path = Path("artifacts/models/logistic_regression/model.joblib")

    # Evaluation outputs: evaluation.json, classification_report.txt,
    # confusion_matrix.csv.
    reports_dir: Path = Path("artifacts/metrics")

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


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings instance.

    Cached so configuration is parsed and validated exactly once. Tests that
    manipulate the environment must call ``get_settings.cache_clear()``.
    """
    return Settings()
