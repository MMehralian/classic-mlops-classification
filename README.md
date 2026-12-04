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
| 4 | FastAPI serving (`/health`, `/model-info`, `/predict`) | Done |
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
make serve         # serve the API at http://127.0.0.1:8000
make mlflow-ui     # browse runs (prints the URL it binds)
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
path and prints the URL it binds:

```bash
make mlflow-ui                      # uses MLFLOW_UI_PORT
make mlflow-ui MLFLOW_UI_PORT=5005  # override the port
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

## Serving API

Train first — the API loads an existing artifact and never trains:

```bash
make train
make serve                                  # http://127.0.0.1:8000
make serve API_PORT=9000                     # override host/port
```

Equivalent without `make`:

```bash
.venv/bin/uvicorn mlops_classifier.api.app:create_app --factory --reload \
  --host 127.0.0.1 --port 8000
```

`create_app` is a factory, so importing the module has no side effects; the
artifact is deserialised once in the lifespan handler, before the first request
is accepted. A missing or unusable artifact **fails startup** rather than
serving an API that cannot predict. Interactive docs are at `/docs`.

### Endpoints

| Method | Path | Purpose |
| ------ | ---- | ------- |
| GET | `/health` | Liveness plus whether a model is loaded |
| GET | `/model-info` | Model type, version, feature contract, class mapping |
| POST | `/predict` | Score one sample from its 30 measurements |

`GET /health` returns 200 even when no model is loaded, reporting
`"status": "degraded"`. A probe needs to distinguish "process is dead" from
"process is alive but not ready", and a 503 would conflate the two.
`/model-info` and `/predict` do return 503 without a model.

```bash
curl -s http://127.0.0.1:8000/health
```

```json
{ "status": "ok", "model_loaded": true, "app_name": "mlops-classifier", "app_version": "0.1.0" }
```

```bash
curl -s http://127.0.0.1:8000/model-info
```

Returns the model type, version, `n_features`, the full `feature_names` list in
fitted order, the class mapping, threshold, training metrics, and the MLflow
`run_id` the model came from.

### Class encoding

**`1` is malignant.** The raw scikit-learn dataset encodes `0 = malignant`; this
project inverts it so the positive class is the clinically costly one (see
[Target labels](#target-labels)). `/model-info` publishes the mapping as
`{"0": "benign", "1": "malignant"}`, every response carries an explicit
`predicted_label`, and `probabilities` is keyed by label name — so no client has
to depend on the convention.

Probability columns are located through the fitted estimator's `classes_` rather
than by position, and the decision applies the threshold stored on the artifact
rather than `pipeline.predict`'s implicit 0.5, so a served decision matches the
evaluated one.

### POST /predict

All 30 features are required, as finite JSON numbers. Key order is irrelevant —
the service reorders them into the fitted column order.

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H 'content-type: application/json' \
  -d '{
    "mean_radius": 17.99, "mean_texture": 10.38, "mean_perimeter": 122.8,
    "mean_area": 1001.0, "mean_smoothness": 0.1184, "mean_compactness": 0.2776,
    "mean_concavity": 0.3001, "mean_concave_points": 0.1471, "mean_symmetry": 0.2419,
    "mean_fractal_dimension": 0.07871, "radius_error": 1.095, "texture_error": 0.9053,
    "perimeter_error": 8.589, "area_error": 153.4, "smoothness_error": 0.006399,
    "compactness_error": 0.04904, "concavity_error": 0.05373,
    "concave_points_error": 0.01587, "symmetry_error": 0.03003,
    "fractal_dimension_error": 0.006193, "worst_radius": 25.38,
    "worst_texture": 17.33, "worst_perimeter": 184.6, "worst_area": 2019.0,
    "worst_smoothness": 0.1622, "worst_compactness": 0.6656, "worst_concavity": 0.7119,
    "worst_concave_points": 0.2654, "worst_symmetry": 0.4601,
    "worst_fractal_dimension": 0.1189
  }'
```

That is row 0 of the dataset, a true malignant case:

```json
{
  "prediction": 1,
  "predicted_label": "malignant",
  "probabilities": {
    "benign": 1.3507689411440538e-08,
    "malignant": 0.9999999864923106
  },
  "model_version": "0.1.0+e56c5456"
}
```

### Input validation

The request schema is generated from the dataset's column contract, so it cannot
drift from the model that was fitted. Rejected with `422`:

| Input | Error type |
| ----- | ---------- |
| Any of the 30 features absent | `missing` |
| An unknown or misspelled column | `extra_forbidden` |
| A string, boolean, `null`, array, or object | `float_type` |
| `NaN`, `Infinity`, `-Infinity` | `finite_number` |

Error bodies report `type`, `loc`, and `msg` but deliberately **omit the
submitted value**: these are patient measurements, and they have no place in an
error payload or a log aggregator. It also keeps the handler total — FastAPI's
default 422 echoes the rejected input, and rendering a rejected `NaN` raises,
turning a clean 422 into an unhandled 500.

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
  service.py            inference logic, independent of the web layer
  api/
    app.py              application factory and error handlers
    routes.py           endpoint definitions
    schemas.py          request and response models
    state.py            model loading, lifespan, and the service dependency
tests/                  pytest suite
```

Training and inference code stay separate, and API code stays separate from
business logic, as later phases add them.
