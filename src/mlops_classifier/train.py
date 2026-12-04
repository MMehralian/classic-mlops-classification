"""Training orchestration with MLflow tracking.

The model-selection strategy is deliberate: each candidate is fitted on the
training split and ranked by ROC-AUC on the *validation* split. The test split is
read exactly once, at the end, to produce the reported generalisation metrics. It
never influences which model is chosen.

The selected configuration is then refitted on train plus validation before the
final test evaluation, so the shipped model uses all data that is not held out
for reporting. Scaling still happens inside the pipeline, so its statistics come
from those rows only and never from the test split.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import sklearn
from mlflow.models import infer_signature
from sklearn.pipeline import Pipeline

from mlops_classifier import __version__
from mlops_classifier.artifact import ModelArtifact, save_artifact
from mlops_classifier.config import Settings, get_settings
from mlops_classifier.data import POSITIVE_CLASS, Dataset, DataSplits, load_splits, summarise_splits
from mlops_classifier.evaluation import (
    DECISION_THRESHOLD,
    ClassificationMetrics,
    classification_report_text,
    confusion_matrix_frame,
    evaluate,
)
from mlops_classifier.logging_config import configure_logging, get_logger
from mlops_classifier.model import CANDIDATE_PARAMS, ModelParams, build_pipeline

logger = get_logger(__name__)

SELECTION_METRIC = "roc_auc"
MLFLOW_MODEL_ARTIFACT_PATH = "model"
DATASET_NAME = "breast_cancer_wisconsin"


@dataclass(frozen=True, slots=True)
class SelectionResult:
    """Outcome of validation-based model selection."""

    params: ModelParams
    validation_metrics: ClassificationMetrics
    ranking: tuple[tuple[ModelParams, float], ...]


def select_params(
    splits: DataSplits,
    *,
    candidates: tuple[ModelParams, ...] = CANDIDATE_PARAMS,
    random_seed: int,
) -> SelectionResult:
    """Pick the candidate with the best validation ROC-AUC.

    Only ``splits.train`` and ``splits.validation`` are read. ``max`` returns the
    first maximum, so an ordered candidate list makes the choice deterministic.
    """
    if not candidates:
        msg = "at least one candidate parameter set is required"
        raise ValueError(msg)

    scored: list[tuple[ModelParams, ClassificationMetrics]] = []
    for params in candidates:
        pipeline = build_pipeline(params, random_seed=random_seed)
        pipeline.fit(splits.train.features, splits.train.target)
        scored.append((params, evaluate(pipeline, splits.validation)))

    best_params, best_metrics = max(scored, key=lambda item: getattr(item[1], SELECTION_METRIC))

    logger.info(
        "model selected on validation split",
        extra={
            "selection_metric": SELECTION_METRIC,
            "n_candidates": len(candidates),
            "best_score": round(getattr(best_metrics, SELECTION_METRIC), 4),
            **{f"best_{key}": value for key, value in best_params.as_dict().items()},
        },
    )
    return SelectionResult(
        params=best_params,
        validation_metrics=best_metrics,
        ranking=tuple(
            (params, float(getattr(metrics, SELECTION_METRIC))) for params, metrics in scored
        ),
    )


def _combine(first: Dataset, second: Dataset) -> Dataset:
    """Concatenate two splits; their indices are disjoint by construction."""
    return Dataset(
        features=pd.concat([first.features, second.features]),
        target=pd.concat([first.target, second.target]),
    )


def write_reports(
    pipeline: Pipeline,
    test_split: Dataset,
    *,
    validation_metrics: ClassificationMetrics,
    test_metrics: ClassificationMetrics,
    reports_dir: Path,
) -> list[Path]:
    """Write the classification report, confusion matrix, and metrics to disk."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    report_path = reports_dir / "classification_report.txt"
    report_path.write_text(classification_report_text(pipeline, test_split), encoding="utf-8")

    matrix_path = reports_dir / "confusion_matrix.csv"
    confusion_matrix_frame(pipeline, test_split).to_csv(matrix_path)

    metrics_path = reports_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "validation": validation_metrics.as_dict(),
                "test": test_metrics.as_dict(),
                "threshold": DECISION_THRESHOLD,
                "positive_class": POSITIVE_CLASS,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return [report_path, matrix_path, metrics_path]


def train(settings: Settings | None = None) -> ModelArtifact:
    """Run the full training job and return the saved artifact."""
    settings = settings or get_settings()

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        model_version = f"{__version__}+{run_id[:8]}"

        splits = load_splits(settings)
        selection = select_params(splits, random_seed=settings.random_seed)

        fit_data = _combine(splits.train, splits.validation)
        pipeline = build_pipeline(selection.params, random_seed=settings.random_seed)
        pipeline.fit(fit_data.features, fit_data.target)

        # The only read of the test split in the entire job.
        test_metrics = evaluate(pipeline, splits.test)

        mlflow.log_params(
            {
                **selection.params.as_dict(),
                **summarise_splits(splits),
                "random_seed": settings.random_seed,
                "test_size": settings.test_size,
                "validation_size": settings.validation_size,
                "threshold": DECISION_THRESHOLD,
                "selection_metric": SELECTION_METRIC,
                "n_candidates": len(selection.ranking),
            }
        )
        mlflow.log_metrics(
            {
                **{f"validation_{k}": v for k, v in selection.validation_metrics.as_dict().items()},
                **{f"test_{k}": v for k, v in test_metrics.as_dict().items()},
            }
        )
        mlflow.set_tags(
            {
                "dataset": DATASET_NAME,
                "positive_class": POSITIVE_CLASS,
                "model_version": model_version,
                "package_version": __version__,
                "sklearn_version": sklearn.__version__,
            }
        )

        mlflow.sklearn.log_model(
            pipeline,
            artifact_path=MLFLOW_MODEL_ARTIFACT_PATH,
            signature=infer_signature(fit_data.features, pipeline.predict(fit_data.features)),
            input_example=fit_data.features.head(5),
        )

        for path in write_reports(
            pipeline,
            splits.test,
            validation_metrics=selection.validation_metrics,
            test_metrics=test_metrics,
            reports_dir=settings.reports_dir,
        ):
            mlflow.log_artifact(str(path), artifact_path="reports")

        artifact = ModelArtifact(
            pipeline=pipeline,
            model_version=model_version,
            feature_names=tuple(fit_data.feature_names),
            metrics=test_metrics.as_dict(),
            params=selection.params.as_dict(),
            positive_class=POSITIVE_CLASS,
            run_id=run_id,
        )
        save_artifact(artifact, settings.model_path)

    logger.info(
        "training run complete",
        extra={
            "run_id": run_id,
            "model_version": model_version,
            "experiment": settings.mlflow_experiment_name,
            **{f"test_{k}": round(v, 4) for k, v in test_metrics.as_dict().items()},
        },
    )
    return artifact


def main() -> None:
    """Console entrypoint: configure logging, then train."""
    settings = get_settings()
    configure_logging(settings)
    train(settings)


if __name__ == "__main__":
    main()
