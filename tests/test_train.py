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
from mlflow.store.tracking.rest_store import RestStore
from sklearn.pipeline import Pipeline

from mlops_classifier import __version__
from mlops_classifier.artifact import ModelArtifact, load_artifact
from mlops_classifier.config import Settings, get_settings
from mlops_classifier.data import POSITIVE_CLASS, Dataset, DataSplits, load_dataset, load_splits
from mlops_classifier.evaluation import evaluate
from mlops_classifier.model import SCALER_STEP, ModelParams
from mlops_classifier.train import (
    DATASET_NAME,
    MLFLOW_CONFIG_ARTIFACT_PATH,
    MLFLOW_MODEL_ARTIFACT_PATH,
    SELECTION_METRIC,
    TRAINING_CONFIG_FILENAME,
    TRAINING_CONFIG_SCHEMA_VERSION,
    build_training_config,
    ensure_experiment,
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
        "evaluation.json",
    ]
    assert all(p.is_file() for p in paths)

    report, matrix, evaluation_file = paths
    assert POSITIVE_CLASS in report.read_text(encoding="utf-8")
    assert "predicted_malignant" in matrix.read_text(encoding="utf-8")

    payload = json.loads(evaluation_file.read_text(encoding="utf-8"))
    assert payload["positive_class"] == POSITIVE_CLASS
    assert set(payload["test"]) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert set(payload["validation"]) == set(payload["test"])


def test_evaluation_json_embeds_a_serialisable_confusion_matrix(
    fitted_pipeline: Pipeline, training_splits: DataSplits, tmp_path: Path
) -> None:
    """The matrix must survive a JSON round trip; numpy ints would not."""
    metrics = evaluate(fitted_pipeline, training_splits.validation)

    *_, evaluation_file = write_reports(
        fitted_pipeline,
        training_splits.test,
        validation_metrics=metrics,
        test_metrics=metrics,
        reports_dir=tmp_path / "metrics",
    )

    matrix = json.loads(evaluation_file.read_text(encoding="utf-8"))["confusion_matrix"]

    assert set(matrix) == {"actual_benign", "actual_malignant"}
    total = sum(int(v) for row in matrix.values() for v in row.values())
    assert total == training_splits.test.n_samples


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
    assert (settings.reports_dir / "evaluation.json").is_file()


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
        "evaluation.json",
    }

    config_files = {
        info.path.split("/")[-1]
        for info in client.list_artifacts(str(artifact.run_id), MLFLOW_CONFIG_ARTIFACT_PATH)
    }
    assert config_files == {TRAINING_CONFIG_FILENAME}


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
    assert (tmp_path / "reports" / "evaluation.json").is_file()
    assert (tmp_path / "models" / TRAINING_CONFIG_FILENAME).is_file()


# --- Local SQLite tracking ----------------------------------------------------


@pytest.fixture
def local_settings(tmp_path: Path) -> Settings:
    """Settings mirroring the real defaults: SQLite backend, local artifacts."""
    return Settings(
        _env_file=None,
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        mlflow_artifacts_dir=tmp_path / "mlartifacts",
        mlflow_experiment_name="test-local-sqlite",
        model_path=tmp_path / "artifacts" / "models" / "model.joblib",
        reports_dir=tmp_path / "artifacts" / "metrics",
    )


def test_ensure_experiment_creates_it_with_the_local_artifact_location(
    local_settings: Settings,
) -> None:
    experiment_id = ensure_experiment(local_settings)

    experiment = mlflow.MlflowClient(
        tracking_uri=local_settings.mlflow_tracking_uri
    ).get_experiment(experiment_id)

    assert experiment.name == local_settings.mlflow_experiment_name
    assert experiment.artifact_location == local_settings.mlflow_artifact_uri
    assert local_settings.mlflow_artifacts_dir.is_dir()


def test_ensure_experiment_is_idempotent(local_settings: Settings) -> None:
    """A second training run must reuse the experiment, not fail or duplicate."""
    first = ensure_experiment(local_settings)
    second = ensure_experiment(local_settings)

    assert first == second


def test_training_against_sqlite_creates_the_database_and_logs_a_run(
    local_settings: Settings, tmp_path: Path
) -> None:
    """The end-to-end local path: no server, no REST client, no network."""
    artifact = train(local_settings)

    database = tmp_path / "mlflow.db"
    assert database.is_file()
    assert database.stat().st_size > 0

    client = mlflow.MlflowClient(tracking_uri=local_settings.mlflow_tracking_uri)
    experiment = client.get_experiment_by_name(local_settings.mlflow_experiment_name)
    assert experiment is not None

    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    assert runs[0].info.run_id == artifact.run_id
    assert runs[0].info.status == "FINISHED"

    assert runs[0].data.metrics[f"test_{SELECTION_METRIC}"] == pytest.approx(
        artifact.metrics["roc_auc"]
    )
    assert f"validation_{SELECTION_METRIC}" in runs[0].data.metrics


def test_sqlite_run_writes_artifacts_into_the_configured_directory(
    local_settings: Settings,
) -> None:
    """Without an explicit artifact_location these would land in ./mlruns."""
    artifact = train(local_settings)

    run_artifacts = local_settings.mlflow_artifacts_dir / str(artifact.run_id) / "artifacts"
    assert (run_artifacts / MLFLOW_MODEL_ARTIFACT_PATH / "MLmodel").is_file()
    assert (run_artifacts / MLFLOW_CONFIG_ARTIFACT_PATH / TRAINING_CONFIG_FILENAME).is_file()
    assert (run_artifacts / "reports" / "evaluation.json").is_file()


def test_training_never_contacts_a_rest_store(local_settings: Settings) -> None:
    """Guards the actual regression: a REST store means a server was involved."""
    ensure_experiment(local_settings)

    store = mlflow.tracking._tracking_service.utils._get_store()

    assert type(store).__name__ == "SqlAlchemyStore"
    assert not isinstance(store, RestStore)


# --- Reproducible training configuration --------------------------------------


def read_training_config(settings: Settings) -> dict[str, object]:
    path = settings.model_path.parent / TRAINING_CONFIG_FILENAME
    return json.loads(path.read_text(encoding="utf-8"))


def test_training_config_is_written_beside_the_model(
    trained: tuple[ModelArtifact, Settings],
) -> None:
    """Model and the config that produced it must travel together."""
    _, settings = trained

    assert (settings.model_path.parent / TRAINING_CONFIG_FILENAME).is_file()


def test_training_config_captures_the_reproducibility_inputs(
    trained: tuple[ModelArtifact, Settings],
) -> None:
    artifact, settings = trained
    config = read_training_config(settings)

    assert config["schema_version"] == TRAINING_CONFIG_SCHEMA_VERSION
    assert config["model_version"] == artifact.model_version
    assert config["run_id"] == artifact.run_id

    assert config["split"]["random_seed"] == settings.random_seed
    assert config["split"]["test_size"] == settings.test_size
    assert config["split"]["validation_size"] == settings.validation_size
    assert config["split"]["n_train"] == 341

    assert config["dataset"]["loader"] == "sklearn.datasets.load_breast_cancer"
    assert config["dataset"]["positive_class"] == POSITIVE_CLASS
    # Feature order is part of the contract, so it is pinned, not just counted.
    assert config["dataset"]["feature_names"] == list(artifact.feature_names)

    assert config["model"]["selected_params"] == artifact.params
    assert config["model"]["pipeline_steps"] == ["scaler", "classifier"]
    assert config["model"]["threshold"] == artifact.threshold

    environment = config["environment"]
    assert environment["scikit_learn"] == artifact.sklearn_version
    assert environment["python"].startswith("3.12")
    assert {"numpy", "pandas", "mlflow", "package_version"} <= set(environment)


def test_training_config_records_every_candidate_with_its_score(
    trained: tuple[ModelArtifact, Settings],
) -> None:
    artifact, settings = trained
    selection = read_training_config(settings)["selection"]

    assert selection["metric"] == SELECTION_METRIC
    assert selection["split"] == "validation"
    assert len(selection["candidates"]) == selection["n_candidates"] == 8

    best = max(selection["candidates"], key=lambda candidate: candidate[SELECTION_METRIC])
    assert {key: best[key] for key in artifact.params} == artifact.params


def test_training_config_excludes_the_tracking_uri(
    trained: tuple[ModelArtifact, Settings],
) -> None:
    """A tracking URI can embed credentials; it must not reach a shareable file."""
    _, settings = trained
    raw = (settings.model_path.parent / TRAINING_CONFIG_FILENAME).read_text(encoding="utf-8")

    assert settings.mlflow_tracking_uri not in raw
    assert "mlflow_tracking_uri" not in raw
    assert json.loads(raw)["tracking"] == {"experiment_name": settings.mlflow_experiment_name}


def test_build_training_config_is_json_serialisable(
    trained: tuple[ModelArtifact, Settings], training_splits: DataSplits
) -> None:
    """Guards against a numpy scalar leaking in and breaking the write."""
    artifact, settings = trained
    selection = select_params(training_splits, candidates=(ModelParams(),), random_seed=42)

    config = build_training_config(
        artifact, settings=settings, splits=training_splits, selection=selection
    )

    assert json.loads(json.dumps(config))["selection"]["n_candidates"] == 1


def test_mlflow_model_records_a_signature(
    trained: tuple[ModelArtifact, Settings],
) -> None:
    """A signature is what lets MLflow reject malformed inference payloads."""
    artifact, settings = trained
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    info = mlflow.models.get_model_info(f"runs:/{artifact.run_id}/{MLFLOW_MODEL_ARTIFACT_PATH}")

    assert info.signature is not None
    assert len(info.signature.inputs.inputs) == 30
