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
import platform
from dataclasses import dataclass
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
from mlflow.models import infer_signature
from sklearn.pipeline import Pipeline

from mlops_classifier import __version__
from mlops_classifier.artifact import ModelArtifact, save_artifact
from mlops_classifier.config import Settings, get_settings
from mlops_classifier.data import (
    NEGATIVE_CLASS,
    POSITIVE_CLASS,
    TARGET_NAME,
    Dataset,
    DataSplits,
    load_splits,
    summarise_splits,
)
from mlops_classifier.evaluation import (
    DECISION_THRESHOLD,
    ClassificationMetrics,
    classification_report_text,
    confusion_matrix_frame,
    evaluate,
)
from mlops_classifier.logging_config import (
    configure_logging,
    get_logger,
    handler_installed,
    reassert_logging,
)
from mlops_classifier.model import (
    CANDIDATE_PARAMS,
    CLASSIFIER_STEP,
    SCALER_STEP,
    ModelParams,
    build_pipeline,
)

logger = get_logger(__name__)

SELECTION_METRIC = "roc_auc"
MLFLOW_MODEL_ARTIFACT_PATH = "model"
MLFLOW_CONFIG_ARTIFACT_PATH = "config"
DATASET_NAME = "breast_cancer_wisconsin"

EVALUATION_FILENAME = "evaluation.json"
CLASSIFICATION_REPORT_FILENAME = "classification_report.txt"
CONFUSION_MATRIX_FILENAME = "confusion_matrix.csv"
TRAINING_CONFIG_FILENAME = "training_config.json"

# Incremented when the training-config layout changes, so a consumer reading an
# older file can tell rather than guess.
TRAINING_CONFIG_SCHEMA_VERSION = 1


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
    """Write the classification report, confusion matrix, and metrics to disk.

    Validation and test metrics are kept under separate keys rather than merged,
    so a reader can never mistake a selection score for a generalisation score.
    """
    reports_dir.mkdir(parents=True, exist_ok=True)

    report_path = reports_dir / CLASSIFICATION_REPORT_FILENAME
    report_path.write_text(classification_report_text(pipeline, test_split), encoding="utf-8")

    matrix = confusion_matrix_frame(pipeline, test_split)
    matrix_path = reports_dir / CONFUSION_MATRIX_FILENAME
    matrix.to_csv(matrix_path)

    evaluation_path = reports_dir / EVALUATION_FILENAME
    evaluation_path.write_text(
        json.dumps(
            {
                "validation": validation_metrics.as_dict(),
                "test": test_metrics.as_dict(),
                "threshold": DECISION_THRESHOLD,
                "positive_class": POSITIVE_CLASS,
                # Plain ints: numpy integers are not JSON-serialisable.
                "confusion_matrix": {
                    str(row): {str(column): int(value) for column, value in values.items()}
                    for row, values in matrix.to_dict(orient="index").items()
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return [report_path, matrix_path, evaluation_path]


def build_training_config(
    artifact: ModelArtifact,
    *,
    settings: Settings,
    splits: DataSplits,
    selection: SelectionResult,
) -> dict[str, object]:
    """Assemble everything needed to reproduce this training run.

    Captures the three things that together determine the result: the data
    contract (loader, labels, feature order), the search and the seed that drove
    it, and the library versions that executed it. Re-running with this
    configuration on the same versions reproduces the model bit for bit.

    ``mlflow_tracking_uri`` is deliberately excluded. It is a connection string
    that can carry embedded credentials, and this file is written to disk next to
    a shareable model artifact.
    """
    return {
        "schema_version": TRAINING_CONFIG_SCHEMA_VERSION,
        "model_version": artifact.model_version,
        "run_id": artifact.run_id,
        "trained_at": artifact.trained_at,
        "dataset": {
            "name": DATASET_NAME,
            "loader": "sklearn.datasets.load_breast_cancer",
            "target_name": TARGET_NAME,
            "positive_class": POSITIVE_CLASS,
            "negative_class": NEGATIVE_CLASS,
            "n_features": len(artifact.feature_names),
            "feature_names": list(artifact.feature_names),
        },
        "split": {
            "strategy": "stratified_two_stage_holdout",
            "random_seed": settings.random_seed,
            "test_size": settings.test_size,
            "validation_size": settings.validation_size,
            **summarise_splits(splits),
        },
        "model": {
            "pipeline_steps": [SCALER_STEP, CLASSIFIER_STEP],
            "estimator": "sklearn.linear_model.LogisticRegression",
            "selected_params": dict(artifact.params),
            "threshold": artifact.threshold,
            "fitted_on": ["train", "validation"],
            "evaluated_on": "test",
        },
        "selection": {
            "metric": SELECTION_METRIC,
            "split": "validation",
            "n_candidates": len(selection.ranking),
            "candidates": [
                {**params.as_dict(), SELECTION_METRIC: score} for params, score in selection.ranking
            ],
        },
        "environment": {
            "python": platform.python_version(),
            "package_version": artifact.package_version,
            "scikit_learn": artifact.sklearn_version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "mlflow": mlflow.__version__,
        },
        "tracking": {"experiment_name": settings.mlflow_experiment_name},
    }


def write_training_config(config: dict[str, object], path: Path) -> Path:
    """Write the training configuration as JSON beside the model artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2, sort_keys=False), encoding="utf-8")

    logger.info("training configuration saved", extra={"path": str(path)})
    return path


def ensure_experiment(settings: Settings) -> str:
    """Point MLflow at the configured store and return the experiment ID.

    The experiment is created explicitly rather than implicitly by
    ``set_experiment`` because ``artifact_location`` can only be set at creation
    time. Without it, a SQLite backend would write artifacts to its own default
    directory instead of the configured one.

    An experiment that already exists keeps the artifact location it was created
    with; MLflow provides no way to change it afterwards. Changing
    ``MLFLOW_ARTIFACTS_DIR`` therefore needs either a new experiment name or a
    deleted store, which is logged below so the mismatch is visible.
    """
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    # The first touch of a SQL store runs Alembic migrations, which reconfigure
    # the root logger and drop our handler. Repair it before continuing, or the
    # rest of this run produces no output at all.
    was_configured = handler_installed()
    existing = mlflow.get_experiment_by_name(settings.mlflow_experiment_name)
    if was_configured and reassert_logging(settings):
        logger.debug("reinstalled logging replaced by mlflow database migrations")

    if existing is not None:
        if existing.artifact_location != settings.mlflow_artifact_uri:
            logger.warning(
                "existing experiment has a different artifact location than configured",
                extra={
                    "experiment_artifact_location": existing.artifact_location,
                    "configured_artifact_uri": settings.mlflow_artifact_uri,
                },
            )
        mlflow.set_experiment(experiment_id=existing.experiment_id)
        return existing.experiment_id

    settings.mlflow_artifacts_dir.mkdir(parents=True, exist_ok=True)
    experiment_id = mlflow.create_experiment(
        settings.mlflow_experiment_name,
        artifact_location=settings.mlflow_artifact_uri,
    )
    mlflow.set_experiment(experiment_id=experiment_id)

    logger.info(
        "mlflow experiment created",
        extra={
            "experiment": settings.mlflow_experiment_name,
            "experiment_id": experiment_id,
            "artifact_uri": settings.mlflow_artifact_uri,
        },
    )
    return experiment_id


def train(settings: Settings | None = None) -> ModelArtifact:
    """Run the full training job and return the saved artifact."""
    settings = settings or get_settings()

    logger.info(
        "mlflow tracking configured",
        extra={
            "tracking_uri": settings.mlflow_tracking_uri if settings.uses_local_tracking else None,
            "local_tracking": settings.uses_local_tracking,
        },
    )
    ensure_experiment(settings)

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

        config_path = write_training_config(
            build_training_config(artifact, settings=settings, splits=splits, selection=selection),
            settings.model_path.parent / TRAINING_CONFIG_FILENAME,
        )
        mlflow.log_artifact(str(config_path), artifact_path=MLFLOW_CONFIG_ARTIFACT_PATH)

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
