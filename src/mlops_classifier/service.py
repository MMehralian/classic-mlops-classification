"""Prediction service: the inference business logic, independent of the web layer.

Nothing here imports FastAPI, so the scoring behaviour can be tested and reused
without an HTTP stack. Three training-time decisions are reproduced exactly:

**The label encoding is the project's, not scikit-learn's.** The raw dataset
encodes ``0 = malignant``; ``data.py`` inverts it so malignant is the positive
class. ``CLASS_LABELS`` is the authoritative mapping and ``/model-info``
publishes it, so a client never has to infer which integer means what.

**Probability columns are located through ``classes_``.** ``predict_proba``
returns columns ordered by ``pipeline.classes_``, which is a property of the
fitted estimator rather than a constant. Reading them positionally would
silently invert every probability if that order ever changed.

**The decision uses the artifact's threshold.** ``pipeline.predict`` hard-codes
an implicit 0.5 cut-off; training thresholded ``P(malignant)`` explicitly, and
the value it used travels on the artifact. Using it here keeps the served
decision identical to the evaluated one even if the threshold is later tuned.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from mlops_classifier.artifact import ModelArtifact
from mlops_classifier.data import NEGATIVE_CLASS, POSITIVE_CLASS, feature_names
from mlops_classifier.evaluation import NEGATIVE_LABEL, POSITIVE_LABEL
from mlops_classifier.logging_config import get_logger
from mlops_classifier.model import CLASSIFIER_STEP

logger = get_logger(__name__)

# The project's label encoding, inverted from the raw scikit-learn dataset so
# that malignant is the positive class.
CLASS_LABELS: dict[int, str] = {
    NEGATIVE_LABEL: NEGATIVE_CLASS,
    POSITIVE_LABEL: POSITIVE_CLASS,
}


class PredictionError(RuntimeError):
    """Raised when an artifact cannot serve predictions, or a sample cannot be scored."""


@dataclass(frozen=True, slots=True)
class Prediction:
    """A single scored sample."""

    prediction: int
    predicted_label: str
    probabilities: dict[str, float]
    model_version: str


class PredictionService:
    """Scores one sample at a time against a loaded artifact.

    The artifact is validated once on construction rather than per request, so a
    mismatch between the model and the expected column contract surfaces at
    startup instead of as a run of wrong answers.
    """

    def __init__(self, artifact: ModelArtifact) -> None:
        self._artifact = artifact
        self._validate(artifact)

    @staticmethod
    def _validate(artifact: ModelArtifact) -> None:
        """Reject an artifact whose columns or classes do not match this codebase."""
        expected = set(feature_names())
        actual = set(artifact.feature_names)
        if actual != expected:
            missing = sorted(expected - actual)
            unexpected = sorted(actual - expected)
            msg = (
                "model artifact feature names do not match the dataset contract; "
                f"missing={missing} unexpected={unexpected}"
            )
            raise PredictionError(msg)

        unmapped = sorted(set(artifact.pipeline.classes_) - set(CLASS_LABELS))
        if unmapped:
            msg = f"model predicts classes with no label mapping: {unmapped}"
            raise PredictionError(msg)

    @property
    def artifact(self) -> ModelArtifact:
        """The loaded artifact, for metadata endpoints."""
        return self._artifact

    @property
    def model_type(self) -> str:
        """The estimator class name, e.g. ``LogisticRegression``."""
        return type(self._artifact.pipeline.named_steps[CLASSIFIER_STEP]).__name__

    def describe(self) -> dict[str, object]:
        """Serving metadata for ``/model-info``."""
        return {
            **self._artifact.describe(),
            "model_type": self.model_type,
            "pipeline_steps": list(self._artifact.pipeline.named_steps),
            "classes": {str(code): label for code, label in sorted(CLASS_LABELS.items())},
        }

    def predict(self, features: Mapping[str, float]) -> Prediction:
        """Score one sample given its features keyed by column name.

        The frame is built in the artifact's own column order, so a caller may
        supply the keys in any order without changing the result.
        """
        frame = self._to_frame(features)

        probabilities = {
            CLASS_LABELS[int(code)]: float(probability)
            for code, probability in zip(
                self._artifact.pipeline.classes_,
                self._artifact.pipeline.predict_proba(frame)[0],
                strict=True,
            )
        }

        malignant = probabilities[POSITIVE_CLASS]
        label = int(malignant >= self._artifact.threshold)

        logger.info(
            "prediction served",
            extra={
                "model_version": self._artifact.model_version,
                "prediction": label,
                "predicted_label": CLASS_LABELS[label],
                "probability_malignant": round(malignant, 6),
            },
        )
        return Prediction(
            prediction=label,
            predicted_label=CLASS_LABELS[label],
            probabilities=probabilities,
            model_version=self._artifact.model_version,
        )

    def _to_frame(self, features: Mapping[str, float]) -> pd.DataFrame:
        """Build a one-row frame in the fitted column order.

        The request schema already guarantees the key set, but non-HTTP callers
        reach this directly, so the contract is enforced rather than assumed.
        """
        missing = [name for name in self._artifact.feature_names if name not in features]
        if missing:
            msg = f"missing features: {missing}"
            raise PredictionError(msg)

        columns = list(self._artifact.feature_names)
        return pd.DataFrame([[float(features[name]) for name in columns]], columns=columns)
