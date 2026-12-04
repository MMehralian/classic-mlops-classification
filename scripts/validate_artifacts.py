"""Check that a training run produced a complete, servable set of artifacts.

Training can exit zero and still leave something unusable: a model fitted on the
wrong columns, a metrics file missing a key, an artifact that deserialises but
cannot score. This asserts the outputs are what the serving layer and the
Docker build expect, and that the model has not quietly regressed.

Run it after training, locally or in CI:
    python scripts/validate_artifacts.py

Paths come from the same ``Settings`` the API reads, so a run with an overridden
MODEL_PATH or REPORTS_DIR is checked where it actually wrote.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from mlops_classifier.artifact import load_artifact
from mlops_classifier.config import Settings
from mlops_classifier.data import feature_names, load_dataset
from mlops_classifier.service import PredictionService

# The metrics every split must report, per the project's ML standards.
REQUIRED_METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc")
REPORT_FILES = ("evaluation.json", "classification_report.txt", "confusion_matrix.csv")

# Regression floors, deliberately set on the *validation* split: gating on test
# metrics would make the test set part of the accept/reject loop, which is the
# leakage this project is structured to avoid. Training is seeded and
# deterministic, so these trip only on a real change -- a library upgrade that
# shifts the solver, or a bug in preprocessing -- not on run-to-run noise.
MIN_VALIDATION_ROC_AUC = 0.95
# Recall on the malignant class is what matters clinically: a false negative is
# a missed cancer. Floored separately so a model cannot trade it away for
# accuracy and still pass.
MIN_VALIDATION_RECALL = 0.90


class Checks:
    """Collects expectations, printing each outcome as it is evaluated."""

    def __init__(self) -> None:
        self.failures: list[str] = []

    def __call__(self, description: str, *, ok: bool, detail: object = "") -> bool:
        suffix = f" -- {detail}" if detail != "" else ""
        print(f"  {'PASS' if ok else 'FAIL'}  {description}{suffix}")
        if not ok:
            self.failures.append(description)
        return ok

    def report(self) -> int:
        """Print a summary and return the process exit code."""
        if self.failures:
            print(f"\n{len(self.failures)} check(s) failed:")
            for failure in self.failures:
                print(f"  - {failure}")
            return 1
        print("\nAll checks passed.")
        return 0


def check_tracking(checks: Checks, settings: Settings) -> None:
    """The requirement that training never reaches for a remote server.

    An ``http(s)://`` URI is what selects MLflow's REST client, so this catches
    an environment that silently redirected the run off this machine. The scheme
    alone is reported: a tracking URI can embed credentials.
    """
    print("Tracking configuration")
    checks(
        "MLflow tracking stayed local",
        ok=settings.uses_local_tracking,
        detail=settings.mlflow_tracking_uri.split("://")[0] + "://...",
    )


def check_model(checks: Checks, model_path: Path) -> None:
    """Verify the artifact exists, loads, matches the contract, and can score."""
    print("\nModel artifact")
    if not checks(f"exists at {model_path}", ok=model_path.is_file()):
        return

    # Constructing the service is the real gate: it deserialises the artifact and
    # re-runs the serving layer's own validation of the feature contract and the
    # class mapping. If this passes, the API can load what training wrote.
    try:
        service = PredictionService(load_artifact(model_path))
    # Deliberately broad: this is a gate, and any failure to load is a failure
    # to report, not a traceback to crash the run with.
    except Exception as error:
        checks("loads as a servable artifact", ok=False, detail=f"{type(error).__name__}: {error}")
        return
    checks("loads as a servable artifact", ok=True)

    described: dict[str, Any] = service.describe()
    expected_features = len(feature_names())
    checks(
        f"expects the {expected_features} dataset features",
        ok=described["n_features"] == expected_features,
        detail=described["n_features"],
    )
    checks(
        "treats malignant as the positive class",
        ok=described["positive_class"] == "malignant",
        detail=described["positive_class"],
    )

    # Score a real row, so "servable" means it produces a prediction rather than
    # merely passing a structural check.
    sample = {name: float(value) for name, value in load_dataset().features.iloc[0].items()}
    prediction = service.predict(sample)
    checks(
        "scores a real sample",
        ok=set(prediction.probabilities) == {"malignant", "benign"},
        detail=f"{prediction.predicted_label} {prediction.probabilities}",
    )

    config_path = model_path.parent / "training_config.json"
    checks(f"reproducible config beside it ({config_path.name})", ok=config_path.is_file())


def check_metrics(checks: Checks, reports_dir: Path) -> None:
    """Verify the evaluation outputs exist, are complete, and clear the floors."""
    print("\nEvaluation metrics")
    for name in REPORT_FILES:
        checks(f"{name} written", ok=(reports_dir / name).is_file())

    evaluation_path = reports_dir / "evaluation.json"
    if not evaluation_path.is_file():
        return

    evaluation: dict[str, Any] = json.loads(evaluation_path.read_text(encoding="utf-8"))
    for split in ("validation", "test"):
        missing = sorted(set(REQUIRED_METRICS) - set(evaluation.get(split, {})))
        checks(
            f"{split} reports every metric",
            ok=not missing,
            detail=f"missing {missing}" if missing else "",
        )

    checks("confusion matrix recorded", ok=bool(evaluation.get("confusion_matrix")))

    validation: dict[str, float] = evaluation.get("validation", {})
    checks(
        f"validation ROC-AUC >= {MIN_VALIDATION_ROC_AUC}",
        ok=validation.get("roc_auc", 0.0) >= MIN_VALIDATION_ROC_AUC,
        detail=validation.get("roc_auc"),
    )
    checks(
        f"validation recall >= {MIN_VALIDATION_RECALL}",
        ok=validation.get("recall", 0.0) >= MIN_VALIDATION_RECALL,
        detail=validation.get("recall"),
    )


def main() -> int:
    settings = Settings()
    checks = Checks()

    check_tracking(checks, settings)
    check_model(checks, settings.model_path)
    check_metrics(checks, settings.reports_dir)

    return checks.report()


if __name__ == "__main__":
    sys.exit(main())
