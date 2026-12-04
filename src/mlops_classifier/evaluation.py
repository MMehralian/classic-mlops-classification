"""Metric computation and human-readable evaluation reports.

Every metric here treats malignant (label ``1``) as the positive class, matching
the encoding established at load time, so recall describes missed malignant
cases.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from mlops_classifier.data import NEGATIVE_CLASS, POSITIVE_CLASS, Dataset

POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0

# Shared by training and serving: stored on the artifact so both apply the same
# cut-off to predicted probabilities.
DECISION_THRESHOLD = 0.5


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    """The five metrics the project reports, all for the malignant class."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float

    def as_dict(self) -> dict[str, float]:
        """Flat representation for MLflow metric logging."""
        return asdict(self)


def positive_probabilities(pipeline: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Return P(malignant) for each row.

    The column is located via ``classes_`` rather than assuming index ``1``, so a
    change in class ordering cannot silently invert every probability.
    """
    probabilities = pipeline.predict_proba(features)
    positive_column = list(pipeline.classes_).index(POSITIVE_LABEL)
    return np.asarray(probabilities[:, positive_column])


def evaluate(
    pipeline: Pipeline,
    data: Dataset,
    *,
    threshold: float = DECISION_THRESHOLD,
) -> ClassificationMetrics:
    """Score a fitted pipeline against a labelled split."""
    probabilities = positive_probabilities(pipeline, data.features)
    predictions = (probabilities >= threshold).astype("int64")
    truth = data.target.to_numpy()

    return ClassificationMetrics(
        accuracy=float(accuracy_score(truth, predictions)),
        precision=float(precision_score(truth, predictions, pos_label=POSITIVE_LABEL)),
        recall=float(recall_score(truth, predictions, pos_label=POSITIVE_LABEL)),
        f1=float(f1_score(truth, predictions, pos_label=POSITIVE_LABEL)),
        # Computed from probabilities, so it is independent of the threshold.
        roc_auc=float(roc_auc_score(truth, probabilities)),
    )


def confusion_matrix_frame(
    pipeline: Pipeline,
    data: Dataset,
    *,
    threshold: float = DECISION_THRESHOLD,
) -> pd.DataFrame:
    """Confusion matrix with named axes, so the orientation is unambiguous."""
    probabilities = positive_probabilities(pipeline, data.features)
    predictions = (probabilities >= threshold).astype("int64")

    matrix = confusion_matrix(
        data.target.to_numpy(),
        predictions,
        labels=[NEGATIVE_LABEL, POSITIVE_LABEL],
    )
    labels = [NEGATIVE_CLASS, POSITIVE_CLASS]
    return pd.DataFrame(
        matrix,
        index=pd.Index([f"actual_{label}" for label in labels], name="actual"),
        columns=[f"predicted_{label}" for label in labels],
    )


def classification_report_text(
    pipeline: Pipeline,
    data: Dataset,
    *,
    threshold: float = DECISION_THRESHOLD,
) -> str:
    """Per-class precision/recall/F1 table as text."""
    probabilities = positive_probabilities(pipeline, data.features)
    predictions = (probabilities >= threshold).astype("int64")

    return classification_report(
        data.target.to_numpy(),
        predictions,
        labels=[NEGATIVE_LABEL, POSITIVE_LABEL],
        target_names=[NEGATIVE_CLASS, POSITIVE_CLASS],
        digits=4,
        zero_division=0,
    )
