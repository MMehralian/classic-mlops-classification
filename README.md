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
make lint     # ruff check + ruff format --check
make format   # apply formatting and safe fixes
make test     # pytest with coverage
make check    # lint + test, as CI runs it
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
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | Use the compose service name inside containers |
| `MLFLOW_EXPERIMENT_NAME` | `breast-cancer-classification` | |
| `MODEL_PATH` | `models/model.joblib` | Serving artifact, loaded once at startup |
| `REPORTS_DIR` | `reports` | Where training writes its reports |

A `.env` file is read for local development only; real environment variables take
precedence over it.

## Training

```bash
train-model          # console entrypoint, or: python -m mlops_classifier.train
```

Requires a reachable `MLFLOW_TRACKING_URI`. For a run without a server, point it
at a local directory:

```bash
MLFLOW_TRACKING_URI=file://$PWD/mlruns train-model
```

The job loads the data, ranks the 8 candidate configurations by **validation**
ROC-AUC, refits the winner on train plus validation, then reads the test split
exactly once to produce the reported metrics. The test split never influences
model selection.

Outputs:

| Where | What |
| ----- | ---- |
| `MODEL_PATH` | `ModelArtifact`: fitted pipeline, model version, feature order, decision threshold, scikit-learn version |
| `REPORTS_DIR` | `classification_report.txt`, `confusion_matrix.csv`, `metrics.json` |
| MLflow run | Parameters, validation and test metrics, tags, model with signature, and the reports |

The model version is `{package_version}+{run_id[:8]}`, so a served model traces
back to the exact tracked run.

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
