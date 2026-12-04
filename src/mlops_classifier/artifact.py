"""The serving artifact: the contract between training and inference.

The artifact carries more than the fitted pipeline. It records the feature order,
the decision threshold, the positive class and the scikit-learn version used to
fit it. Serving can therefore reconstruct the exact training-time inference
behaviour and detect skew instead of silently mispredicting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import joblib
import sklearn
from sklearn.pipeline import Pipeline

from mlops_classifier import __version__
from mlops_classifier.evaluation import DECISION_THRESHOLD
from mlops_classifier.logging_config import get_logger

logger = get_logger(__name__)


class ModelArtifactError(RuntimeError):
    """Raised when an artifact is missing, unreadable, or not a model artifact."""


@dataclass(frozen=True, slots=True)
class ModelArtifact:
    """A fitted pipeline plus everything needed to serve it reproducibly."""

    pipeline: Pipeline
    model_version: str
    feature_names: tuple[str, ...]
    metrics: dict[str, float]
    params: dict[str, object]
    positive_class: str
    threshold: float = DECISION_THRESHOLD
    run_id: str | None = None
    package_version: str = __version__
    sklearn_version: str = field(default_factory=lambda: sklearn.__version__)
    trained_at: str = field(default_factory=lambda: datetime.now(tz=UTC).isoformat())

    def describe(self) -> dict[str, object]:
        """Metadata without the pipeline, for the ``/model-info`` endpoint and logs."""
        return {
            "model_version": self.model_version,
            "run_id": self.run_id,
            "trained_at": self.trained_at,
            "positive_class": self.positive_class,
            "threshold": self.threshold,
            "n_features": len(self.feature_names),
            "feature_names": list(self.feature_names),
            "metrics": dict(self.metrics),
            "params": dict(self.params),
            "package_version": self.package_version,
            "sklearn_version": self.sklearn_version,
        }


def save_artifact(artifact: ModelArtifact, path: Path) -> Path:
    """Serialise the artifact, creating the parent directory if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)

    logger.info(
        "model artifact saved",
        extra={
            "path": str(path),
            "model_version": artifact.model_version,
            "size_bytes": path.stat().st_size,
        },
    )
    return path


def load_artifact(path: Path) -> ModelArtifact:
    """Load and sanity-check an artifact.

    Raises ``ModelArtifactError`` for a missing or unusable file so the caller can
    fail startup with a clear cause rather than a bare pickle traceback.
    """
    if not path.is_file():
        msg = f"no model artifact at {path}; run training first"
        raise ModelArtifactError(msg)

    try:
        loaded = joblib.load(path)
    except Exception as error:
        msg = f"could not deserialise model artifact at {path}: {error}"
        raise ModelArtifactError(msg) from error

    if not isinstance(loaded, ModelArtifact):
        msg = f"{path} contains {type(loaded).__name__}, expected ModelArtifact"
        raise ModelArtifactError(msg)

    if loaded.sklearn_version != sklearn.__version__:
        # Not fatal, but the single most likely cause of training-serving skew.
        logger.warning(
            "scikit-learn version differs from the one that fitted this model",
            extra={
                "artifact_sklearn_version": loaded.sklearn_version,
                "runtime_sklearn_version": sklearn.__version__,
                "model_version": loaded.model_version,
            },
        )

    logger.info(
        "model artifact loaded",
        extra={"path": str(path), "model_version": loaded.model_version},
    )
    return loaded
