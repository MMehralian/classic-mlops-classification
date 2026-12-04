"""Behaviour of training orchestration and MLflow tracking.

The end-to-end test runs a real training job against a local ``file://`` MLflow
store in a temporary directory, so tracking is genuinely exercised without
needing a server. Nothing here is skipped.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from mlops_classifier import __version__
from mlops_classifier.artifact import ModelArtifact, load_artifact
from mlops_classifier.config import Settings, get_settings
from mlops_classifier.data import POSITIVE_CLASS, Dataset, DataSplits, load_dataset, load_splits
from mlops_classifier.evaluation import evaluate
from mlops_classifier.model import SCALER_STEP, ModelParams
from mlops_classifier.train import (
    DATASET_NAME,
    MLFLOW_MODEL_ARTIFACT_PATH,
    SELECTION_METRIC,
    main,
    select_params,
    train,
    write_reports,
)

MIN_EXPECTED_TEST_ROC_AUC = 0.95


@pytest.fixture(autouse=True)
def _restore_mlflow_state() -> Iterator[None]:
    """Keep the global MLflow tracking URI from leaking between tests."""
    original = mlflow.get_tracking_uri()
    yield
    mlflow.set_tracking_uri(original)


# --- Model selection ----------------------------------------------------------


def test_selection_reads_only_train_and_validation(training_splits: DataSplits) -> None:
    """The test split is emptied; selection must still succeed.

    If selection ever scored against the test split, computing ROC-AUC over zero
    rows would raise instead of returning a result.
    """
    emptied = DataSplits(
        train=training_splits.train,
        validation=training_splits.validation,
        test=Dataset(
            features=training_splits.test.features.iloc[:0],
            target=training_splits.test.target.iloc[:0],
        ),
    )

    result = select_params(emptied, candidates=(ModelParams(),), random_seed=42)

    assert result.params == ModelParams()


def test_selection_picks_the_best_validation_score(training_splits: DataSplits) -> None:
    candidates = (ModelParams(c=0.01), ModelParams(c=1.0), ModelParams(c=10.0))

    result = select_params(training_splits, candidates=candidates, random_seed=42)

    scores = dict(result.ranking)
    assert len(result.ranking) == len(candidates)
    assert scores[result.params] == max(scores.values())
    assert getattr(result.validation_metrics, SELECTION_METRIC) == scores[result.params]


def test_selection_is_deterministic(training_splits: DataSplits) -> None:
    first = select_params(training_splits, random_seed=42)
    second = select_params(training_splits, random_seed=42)

    assert first.params == second.params
    assert first.ranking == second.ranking


def test_selection_requires_candidates(training_splits: DataSplits) -> None:
    with pytest.raises(ValueError, match="at least one candidate"):
        select_params(training_splits, candidates=(), random_seed=42)


# --- Reports ------------------------------------------------------------------


def test_write_reports_creates_all_three_files(
    fitted_pipeline: Pipeline, training_splits: DataSplits, tmp_path: Path
) -> None:
    metrics = evaluate(fitted_pipeline, training_splits.validation)

    paths = write_reports(
        fitted_pipeline,
        training_splits.test,
        validation_metrics=metrics,
        test_metrics=metrics,
        reports_dir=tmp_path / "reports",
    )

    assert [p.name for p in paths] == [
        "classification_report.txt",
        "confusion_matrix.csv",
        "metrics.json",
    ]
    assert all(p.is_file() for p in paths)

    report, matrix, metrics_file = paths
    assert POSITIVE_CLASS in report.read_text(encoding="utf-8")
    assert "predicted_malignant" in matrix.read_text(encoding="utf-8")

    payload = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert payload["positive_class"] == POSITIVE_CLASS
    assert set(payload["test"]) == {"accuracy", "precision", "recall", "f1", "roc_auc"}


# --- End-to-end training run --------------------------------------------------


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[ModelArtifact, Settings]]:
    root = tmp_path_factory.mktemp("training")
    settings = Settings(
        _env_file=None,
        mlflow_tracking_uri=(root / "mlruns").as_uri(),
        mlflow_experiment_name="test-breast-cancer",
        model_path=root / "models" / "model.joblib",
        reports_dir=root / "reports",
    )
    original = mlflow.get_tracking_uri()
    try:
        yield train(settings), settings
    finally:
        mlflow.set_tracking_uri(original)


def test_training_returns_a_versioned_artifact(
    trained: tuple[ModelArtifact, Settings],
) -> None:
    artifact, _ = trained

    assert artifact.run_id is not None
    assert artifact.model_version == f"{__version__}+{artifact.run_id[:8]}"
    assert artifact.positive_class == POSITIVE_CLASS
    assert len(artifact.feature_names) == 30


def test_training_saves_a_loadable_artifact(
    trained: tuple[ModelArtifact, Settings],
) -> None:
    artifact, settings = trained

    assert settings.model_path.is_file()
    reloaded = load_artifact(settings.model_path)

    assert reloaded.model_version == artifact.model_version
    features = load_dataset().features.head(10)
    np.testing.assert_allclose(
        reloaded.pipeline.predict_proba(features),
        artifact.pipeline.predict_proba(features),
    )


def test_training_writes_reports_to_the_configured_directory(
    trained: tuple[ModelArtifact, Settings],
) -> None:
    _, settings = trained

    assert (settings.reports_dir / "classification_report.txt").is_file()
    assert (settings.reports_dir / "confusion_matrix.csv").is_file()
    assert (settings.reports_dir / "metrics.json").is_file()


def test_final_model_excludes_the_test_split_from_preprocessing(
    trained: tuple[ModelArtifact, Settings],
) -> None:
    """The refit uses train + validation; test rows must not reach the scaler."""
    artifact, settings = trained
    splits = load_splits(settings)

    expected = (
        pd.concat([splits.train.features, splits.validation.features]).to_numpy().mean(axis=0)
    )
    scaler = artifact.pipeline.named_steps[SCALER_STEP]
    np.testing.assert_allclose(scaler.mean_, expected)

    full = load_dataset().features.to_numpy().mean(axis=0)
    assert not np.allclose(scaler.mean_, full)


def test_reported_test_performance_is_credible(
    trained: tuple[ModelArtifact, Settings],
) -> None:
    artifact, _ = trained

    assert artifact.metrics["roc_auc"] > MIN_EXPECTED_TEST_ROC_AUC
    assert artifact.metrics["recall"] > 0.85
    assert set(artifact.metrics) == {"accuracy", "precision", "recall", "f1", "roc_auc"}


def test_mlflow_run_records_params_metrics_and_tags(
    trained: tuple[ModelArtifact, Settings],
) -> None:
    artifact, settings = trained
    client = mlflow.MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    run = client.get_run(str(artifact.run_id))

    assert {"c", "class_weight", "solver", "max_iter"} <= set(run.data.params)
    assert {"random_seed", "test_size", "validation_size", "threshold"} <= set(run.data.params)
    assert {"n_train", "n_validation", "n_test", "n_features"} <= set(run.data.params)
    assert run.data.params["selection_metric"] == SELECTION_METRIC
    assert run.data.params["n_train"] == "341"

    assert f"validation_{SELECTION_METRIC}" in run.data.metrics
    assert f"test_{SELECTION_METRIC}" in run.data.metrics
    assert run.data.metrics[f"test_{SELECTION_METRIC}"] == pytest.approx(
        artifact.metrics["roc_auc"]
    )

    assert run.data.tags["positive_class"] == POSITIVE_CLASS
    assert run.data.tags["dataset"] == DATASET_NAME
    assert run.data.tags["model_version"] == artifact.model_version


def test_mlflow_run_logs_the_model_and_reports(
    trained: tuple[ModelArtifact, Settings],
) -> None:
    artifact, settings = trained
    client = mlflow.MlflowClient(tracking_uri=settings.mlflow_tracking_uri)

    top_level = {info.path for info in client.list_artifacts(str(artifact.run_id))}
    assert MLFLOW_MODEL_ARTIFACT_PATH in top_level
    assert "reports" in top_level

    model_files = {
        info.path.split("/")[-1]
        for info in client.list_artifacts(str(artifact.run_id), MLFLOW_MODEL_ARTIFACT_PATH)
    }
    assert "MLmodel" in model_files

    report_files = {
        info.path.split("/")[-1] for info in client.list_artifacts(str(artifact.run_id), "reports")
    }
    assert report_files == {
        "classification_report.txt",
        "confusion_matrix.csv",
        "metrics.json",
    }


@pytest.mark.usefixtures("_restore_root_logger")
def test_main_trains_from_environment_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The console entrypoint used by Docker and CI: env in, artifact out."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "test-main-entrypoint")
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "models" / "model.joblib"))
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path / "reports"))
    get_settings.cache_clear()

    main()

    artifact = load_artifact(tmp_path / "models" / "model.joblib")
    assert artifact.run_id is not None
    assert (tmp_path / "reports" / "metrics.json").is_file()


def test_mlflow_model_records_a_signature(
    trained: tuple[ModelArtifact, Settings],
) -> None:
    """A signature is what lets MLflow reject malformed inference payloads."""
    artifact, settings = trained
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    info = mlflow.models.get_model_info(f"runs:/{artifact.run_id}/{MLFLOW_MODEL_ARTIFACT_PATH}")

    assert info.signature is not None
    assert len(info.signature.inputs.inputs) == 30
