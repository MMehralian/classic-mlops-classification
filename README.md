# Classic MLOps Classification

Production-oriented binary classification on the Breast Cancer Wisconsin dataset
(Scikit-learn Logistic Regression), built to demonstrate ML engineering and MLOps
practice rather than model complexity: reproducible training, experiment tracking,
tested serving, containerisation, CI, and deployment.

The positive class is **malignant**.

## Status

| Phase | Scope | State |
| ----- | ----- | ----- |
| 1 | Project scaffolding, configuration, structured logging | Done |
| 2 | Data loading and deterministic stratified splitting | Done |
| 3 | Training pipeline, metrics, MLflow tracking | Done |
| 4 | FastAPI serving (`/health`, `/model-info`, `/predict`) | Planned |
| 5 | Docker, Docker Compose, PostgreSQL MLflow backend | Planned |
| 6 | GitHub Actions CI | Planned |
| 7 | Deployment to Render | Planned |

## Dataset

Breast Cancer Wisconsin (Diagnostic), loaded from `sklearn.datasets.load_breast_cancer`.
It ships with scikit-learn, so no download step or credentials are needed and the
input is identical on every machine.

**569 samples, 30 numeric features, no missing values.** The features are 10 cell-nucleus
measurements, each reported as three statistics over the nuclei in an image:

| Measurement | Statistics | Resulting columns |
| ----------- | ---------- | ----------------- |
| radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension | mean, standard error, worst (largest) | `mean_radius`, `radius_error`, `worst_radius`, … |

Upstream names contain spaces (`mean radius`); `data.py` normalises them to
snake_case once at load time so training and serving share one column contract.

Feature scales differ by roughly five orders of magnitude — `mean_area` averages
654.9 while `mean_fractal_dimension` averages 0.063. `StandardScaler` is therefore
load-bearing rather than cosmetic: without it the regularisation penalty would fall
almost entirely on the small-magnitude features.

### Target labels

The raw dataset encodes **`0 = malignant`, `1 = benign`** — the clinically
important class is the zero. `data.py` inverts this so `1 = malignant`, and
resolves the code from `target_names` rather than hardcoding it, so an upstream
reordering cannot silently flip the meaning of every metric.

| Class | Project label | Count | Share |
| ----- | ------------- | ----- | ----- |
| malignant | `1` (**positive**) | 212 | 37.3% |
| benign | `0` (negative) | 357 | 62.7% |

The classes are moderately imbalanced, which is why **ROC-AUC drives model
selection** and `class_weight="balanced"` is one of the searched candidates.
Recall on the malignant class is the metric that matters most here: a false
negative is a missed cancer, which is far costlier than a false positive.

## Requirements

- Python 3.12
- `make` (optional, wraps the commands below)

## Setup

```bash
make install          # creates .venv and installs the project with dev extras
cp env.example .env   # optional: local overrides, git-ignored
```

Equivalent without `make`:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

## Commands

```bash
make lint          # ruff check + ruff format --check
make format        # apply formatting and safe fixes
make test          # pytest with coverage
make check         # lint + test, as CI runs it
make train         # run training
make mlflow-ui     # browse runs at http://127.0.0.1:5001
make clean-mlflow  # delete the local tracking database and artifacts
```

## Configuration

All configuration comes from environment variables; nothing is hardcoded and no
secrets are committed. Settings are validated once at startup by
`mlops_classifier.config.Settings` — an invalid value fails fast rather than
silently falling back.

| Variable | Default | Notes |
| -------- | ------- | ----- |
| `APP_NAME` | `mlops-classifier` | |
| `APP_ENV` | `local` | `local`, `ci`, or `production` |
| `LOG_LEVEL` | `INFO` | Standard Python levels |
| `LOG_FORMAT` | `json` | `json` for deployments, `text` for local reading |
| `RANDOM_SEED` | `42` | Drives splitting and training |
| `TEST_SIZE` | `0.2` | Fraction of the full dataset |
| `VALIDATION_SIZE` | `0.2` | Must sum with `TEST_SIZE` to less than 1.0 |
| `MLFLOW_TRACKING_URI` | `sqlite:///<repo>/mlflow.db` | Local SQLite store; no server required |
| `MLFLOW_ARTIFACTS_DIR` | `<repo>/mlartifacts` | Local artifact directory |
| `MLFLOW_EXPERIMENT_NAME` | `breast-cancer-classification` | |
| `MODEL_PATH` | `artifacts/models/logistic_regression/model.joblib` | Serving artifact, loaded once at startup |
| `REPORTS_DIR` | `artifacts/metrics` | Where training writes its evaluation outputs |

A `.env` file is read for local development only; real environment variables take
precedence over it.

## Training

```bash
train-model                            # console entrypoint
python -m mlops_classifier.train       # equivalent
make train                             # equivalent
```

No server, no external service, and no configuration needed: tracking goes to a
local SQLite database and artifacts to a local directory, both at the repository
root, so any of these commands works from any directory.

### MLflow UI

Run from the repository root:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open <http://127.0.0.1:5000>.

On macOS, port 5000 is occupied by AirPlay Receiver, which answers every request
with `403`. Use a different port there:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

Or let `make` do it, from any directory — it resolves the database by absolute
path and defaults to port 5001:

```bash
make mlflow-ui                      # http://127.0.0.1:5001
make mlflow-ui MLFLOW_UI_PORT=5002  # override the port
```

The `--backend-store-uri` must match `MLFLOW_TRACKING_URI`, otherwise the UI
opens a different (empty) store and shows no runs.

The job loads the data, ranks the 8 candidate configurations by **validation**
ROC-AUC, refits the winner on train plus validation, then reads the test split
exactly once to produce the reported metrics. The test split never influences
model selection.

### Outputs

All paths are relative to the repository root, wherever you run from:

```
artifacts/
  models/logistic_regression/
    model.joblib              fitted pipeline + serving metadata
    training_config.json      everything needed to reproduce the run
  metrics/
    evaluation.json           validation and test metrics, confusion matrix
    classification_report.txt per-class precision/recall/F1
    confusion_matrix.csv      labelled 2x2 matrix
mlflow.db                     MLflow tracking store (SQLite)
mlartifacts/<run_id>/         artifacts for that run, as logged to MLflow
```

Every location is configurable (`MODEL_PATH`, `REPORTS_DIR`,
`MLFLOW_TRACKING_URI`, `MLFLOW_ARTIFACTS_DIR`), and all of them are git-ignored.
The files under `artifacts/` are also logged to the MLflow run alongside the
parameters, metrics, tags, and the model with its signature.

`model.joblib` holds a `ModelArtifact` — the fitted pipeline plus the feature
order, decision threshold, positive class, and the scikit-learn version that
fitted it, so serving can detect skew instead of silently mispredicting.

`training_config.json` records the data contract, the seed and split strategy,
every candidate with its validation score, the selected hyperparameters, and the
library versions. It deliberately omits `MLFLOW_TRACKING_URI`, since a tracking
URI can embed credentials and this file sits next to a shareable artifact.

The model version is `{package_version}+{run_id[:8]}`, so a served model traces
back to the exact tracked run.

### Reproducibility

A single `RANDOM_SEED` drives both the splits and the solver. With the seed and
library versions from `training_config.json`, a re-run reproduces the same
model: splits are deterministic and stratified, the candidate list is ordered so
ties resolve the same way, and `max` takes the first maximum.

## Logging

`configure_logging()` installs a single stdout handler emitting one JSON object per
line, so container logs are machine-parseable without a shipper-side pattern. Keys
passed via `extra=` are promoted to top-level fields:

```python
from mlops_classifier.logging_config import configure_logging, get_logger

configure_logging()
get_logger(__name__).info("model loaded", extra={"model_version": "1.2.3"})
```

## Layout

```
src/mlops_classifier/   application package
  config.py             environment-driven settings
  logging_config.py     structured JSON logging
  data.py               loading and deterministic stratified splitting
  model.py              the scikit-learn Pipeline definition
  evaluation.py         metrics, classification report, confusion matrix
  artifact.py           the training-to-serving artifact contract
  train.py              training orchestration and MLflow tracking
tests/                  pytest suite
```

Training and inference code stay separate, and API code stays separate from
business logic, as later phases add them.
