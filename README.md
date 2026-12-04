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
| 5 | Docker and Docker Compose for the serving image | Done |
| 6 | GitHub Actions CI | Done |
| 7 | Continuous deployment to Render | Workflow implemented, not yet exercised |
| 8 | Browser interface served at `/` | Done |

A PostgreSQL MLflow backend was originally planned alongside phase 5 and has
been dropped: inference reads a model file, so the serving container needs
neither a tracking server nor a database, and adding them would mean the API
could not start without infrastructure it never calls. Local SQLite tracking
covers training, which runs on a developer's machine.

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
- Docker, for the container targets only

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

### Dependency groups

The base dependencies are **the serving runtime only** — every one of them is
imported by the inference path, which is what lets the container install exactly
that set. Everything else is an extra:

| Extra | Contents | Who installs it |
| ----- | -------- | --------------- |
| *(base)* | FastAPI, Uvicorn, Pydantic, scikit-learn, pandas, NumPy, joblib | the Docker image |
| `training` | MLflow, SQLAlchemy, psycopg2 | the CI model-validation job |
| `smoke` | httpx | the CI Docker job, to probe the running image |
| `dev` | the above, plus pytest, pytest-cov, Ruff | developers, via `make install` |

MLflow and psycopg2 are training-time only: nothing under `api/` or `service.py`
imports them, and together they add roughly 115 MB to an environment that would
never call them. Keeping them out of the base set is what holds the serving
image down, and it enforces the training/inference separation in the dependency
graph rather than by convention.

`requirements/serve.txt` is a fully pinned, hash-locked expansion of the base
dependencies, generated with `make lock` and used by the Docker build. Pins plus
hashes are what make the image reproducible: the same build today and in six
months, and a verification failure rather than a silent substitution if a
release is ever replaced upstream. Regenerate it whenever the base dependencies
in `pyproject.toml` change.

## Commands

```bash
make lint          # ruff check + ruff format --check
make format        # apply formatting and safe fixes
make test          # pytest with coverage
make check         # lint + test, as CI runs it
make train         # run training
make validate      # check the trained artifacts are complete and servable
make form-schema   # regenerate the web form's features and examples
make serve         # serve the API and web interface at http://127.0.0.1:8000
make mlflow-ui     # browse runs (prints the URL it binds)
make lock          # regenerate requirements/serve.txt
make docker-up     # build and run the API container
make docker-smoke  # probe a running API over HTTP
make docker-down   # stop and remove the container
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
`MLFLOW_TRACKING_URI`, `MLFLOW_ARTIFACTS_DIR`). All of them are git-ignored
**except** `model.joblib` and `training_config.json`, which are tracked
deliberately — see [Regenerating the model
artifact](#regenerating-the-model-artifact). The files under `artifacts/` are
also logged to the MLflow run alongside the parameters, metrics, tags, and the
model with its signature.

`model.joblib` holds a `ModelArtifact` — the fitted pipeline plus the feature
order, decision threshold, positive class, and the scikit-learn version that
fitted it, so serving can detect skew instead of silently mispredicting.

`training_config.json` records the data contract, the seed and split strategy,
every candidate with its validation score, the selected hyperparameters, and the
library versions. It deliberately omits `MLFLOW_TRACKING_URI`, since a tracking
URI can embed credentials and this file sits next to a shareable artifact.

The model version is `{package_version}+{run_id[:8]}`, so a served model traces
back to the exact tracked run.

### Regenerating the model artifact

Two of the training outputs are **tracked in Git**:

```
artifacts/models/logistic_regression/model.joblib          the fitted pipeline
artifacts/models/logistic_regression/training_config.json  what produced it
```

Everything else under `artifacts/` stays ignored.

**Why these two are committed.** Render builds the image from this repository,
and the Dockerfile bakes the fitted pipeline into it. There is no step on Render
that could train a model first, and CI's job-to-job artifact handoff has no
equivalent there, so the serving artifact has to be a tracked file or the build
fails at `COPY`. `training_config.json` comes along so the committed binary is
auditable — the seed, splits, candidates, and library versions that produced it
are readable without rerunning anything.

This is a deliberate exception to "don't commit build products", made because
this is a small demo project and the model is 4 KB. It is not the pattern to
reach for at scale: a model registry, or publishing the CI-built image to a
registry and having Render pull *that*, keeps "the artifact CI verified" and
"the artifact production runs" the same bytes without putting binaries in Git
history.

**Regenerate before committing a model change:**

```bash
make train       # rewrites model.joblib and training_config.json
make validate    # asserts the artifact is complete and servable
git status       # both files should appear as modified
```

Then commit them with the code change that motivated the retrain, so the model
and the code that serves it move together.

Notes:

- `.gitignore` re-includes these two paths by name, so a plain `git add` picks
  them up — **no `git add -f` needed**. If you find yourself reaching for `-f`,
  the path has changed and the ignore rules need updating rather than
  overriding.
- Training is seeded and deterministic, but the model version embeds the MLflow
  run id (`0.1.0+<run_id[:8]>`), so every retrain produces a different version
  string and a different file. A diff on `model.joblib` is therefore expected
  and uninformative; `training_config.json` is the readable record of what
  changed.
- The metrics files stay ignored on purpose. They belong to the run that
  produced them, and CI uploads them as run artifacts.
- Forgetting to retrain is not silent: CI trains from scratch and
  `scripts/validate_artifacts.py` gates the result, and the committed artifact
  is what the Docker build bakes in, so a stale model shows up as a version
  mismatch rather than a wrong answer.

### Reproducibility

A single `RANDOM_SEED` drives both the splits and the solver. With the seed and
library versions from `training_config.json`, a re-run reproduces the same
model: splits are deterministic and stratified, the candidate list is ordered so
ties resolve the same way, and `max` takes the first maximum.

## Serving API

The API loads an existing artifact and never trains. A fresh clone already has
one (`model.joblib` is tracked), so `make train` is only needed to regenerate it
after a code change:

```bash
make train                                   # optional: refresh the artifact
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
| GET | `/` | The browser interface (see [Web interface](#web-interface)) |
| GET | `/static/*` | The interface's CSS, JavaScript, and feature schema |

The first three are the API; the last two serve the page that calls it. Only the
API appears in `/openapi.json`, since `/` returns HTML rather than a documented
JSON contract.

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

## Web interface

`GET /` serves a single-page interface for the same model the API serves: a form
for the 30 measurements, and the prediction with both class probabilities,
the model version, and the API round-trip time.

```bash
make serve          # then open http://127.0.0.1:8000
```

Plain HTML, CSS, and vanilla JavaScript — no build step, no framework, and no
new Python dependency. Starlette's `StaticFiles` and `FileResponse` already ship
with FastAPI, so serving the page costs nothing that was not installed.

### How it talks to the API

The page is a client of the public API, not a privileged path into it. Clicking
**Predict** sends the 30 values as JSON to `POST /predict` — the same endpoint,
same schema, and same validation as any other caller — and renders the response.
No prediction logic exists in the browser, so the page cannot disagree with the
deployed model.

Requests use **relative paths** (`./predict`, `./model-info`,
`./static/form-schema.json`), which makes every one of them same-origin. That is
the reason there is no CORS configuration to get wrong: a cross-origin frontend
would need one, and this is not a cross-origin frontend.

Two details of the request schema the page has to respect, both enforced
server-side:

- values are sent as JSON **numbers**. The fields are `strict=True`, so
  `"17.99"` is a `float_type` error, not a silently coerced float.
- the body holds **exactly** the 30 feature keys, because the schema sets
  `extra="forbid"`.

The form catches missing, non-numeric, and non-finite values before sending and
marks the offending fields, so the common mistakes are reported next to the
input that caused them. It is a convenience, not the boundary — the API rejects
the same input independently, and a 422 from the server is rendered field by
field from its `detail` list.

The result panel reads probabilities **by class name** (`probabilities.malignant`,
`probabilities.benign`) rather than by position. The mapping from
`predict_proba` columns to labels is resolved server-side from the fitted
model's `classes_`, so nothing in the browser assumes a class order. Both the
rounded percentage and the raw probability are shown; a bar chart that hid the
numbers would be the wrong trade for a classifier whose output is a probability.

`/model-info` fills the header badge on page load, which is how you confirm
*which* model version answered. If that call fails the form still works — the
badge reads "unavailable" and prediction is unaffected.

### The example input

**Load Example** fills the form from
`src/mlops_classifier/api/static/form-schema.json`, generated by
[`scripts/generate_form_schema.py`](scripts/generate_form_schema.py):

```bash
make form-schema    # only needed if the feature contract changes
```

That file holds the 30 feature names in fitted order, the three-section
grouping, each field's observed range, and two example vectors — the first
malignant row and the first benign row of the dataset, taken deterministically.
The values are **real dataset rows**, not plausible-looking numbers: a test
asserts each example matches an actual row of the class it claims.

Generated and committed rather than computed at runtime, for two reasons. The
serving process must not parse the dataset on every page load, and it must not
load or fit a model to produce an example — the artifact it serves is the only
model it touches. Hard-coding the names in JavaScript instead would create a
second copy of the column contract, free to drift from the fitted model; so
`tests/test_web.py` asserts the committed file still equals `feature_names()`,
and a forgotten regeneration fails CI instead of reaching a user.

The page carries a visible note that this is a demonstration of a serving stack
and not a diagnosis.

### In the container

The static files live inside the package (`src/mlops_classifier/api/static/`)
rather than at the repository root, because the image installs the package
(`pip install --no-deps .`) instead of copying the tree. Putting them in the
package means the wheel carries them, so no extra `COPY` and no path that works
locally and 404s in the container. `register_web` raises at startup if the
assets are absent, which turns a packaging mistake into the container's first
log line rather than a 404 per visitor.

Verified in the built image: all four assets present under
`/opt/venv/lib/python3.12/site-packages/mlops_classifier/api/static/` and
readable by the non-root `app` user (uid 10001), with `/`, `/static/*`,
`/health`, `/model-info`, and `/predict` all answering over HTTP.

## Container

The image serves a model from a file. It contains no tracking server, no
database, no credentials, and nothing from the developer's filesystem beyond the
one artifact it bakes in.

**The model comes from the repository.** `model.joblib` is tracked, so a fresh
clone can build the image without training first — which is what lets Render
build it. If the file is ever missing, the build fails at the `COPY` rather than
producing an image that starts and cannot predict. Run `make train` to
regenerate it after a code change; see [Regenerating the model
artifact](#regenerating-the-model-artifact).

```bash
make train         # produces artifacts/models/logistic_regression/model.joblib
make docker-up     # build the image and start it on http://127.0.0.1:8000
make docker-smoke  # verify health, model-info, and real predictions
make docker-down   # stop and remove it
```

Equivalent without `make`:

```bash
docker build -t mlops-classifier:local .
docker run -d --name mlops-classifier-api -p 8000:8000 mlops-classifier:local
docker compose up --build -d          # or, via Compose
```

### How it is built

| Decision | Why |
| -------- | --- |
| Multi-stage build | Compilers and build metadata stay in the build stage; only the finished virtualenv is carried forward. |
| Base image pinned by digest | `python:3.12-slim-bookworm` is a moving tag. Refresh deliberately with `make docker-base-digest`. |
| `pip install --require-hashes` from the lock | Every downloaded file must match the digest recorded at lock time, so a replaced release fails the build instead of shipping. |
| Non-root user (`app`, UID 10001) | The process cannot write to its own code or model. A fixed UID keeps mounted-volume ownership predictable. |
| Model copied in root-owned | The application user can read its model but not overwrite it. |
| `exec uvicorn …` in the `CMD` | Leaves Uvicorn as PID 1, so it receives `SIGTERM` directly and shuts down gracefully instead of being killed after the timeout. |
| `--host 0.0.0.0`, `--port ${PORT:-8000}` | Reachable from outside the container, and honours the `PORT` a platform assigns. |
| No `--reload` | Autoreload watches the filesystem and spawns a supervisor; both are wrong in production. |

`docker-compose.yml` runs a single service, with a `/health` healthcheck that
uses the interpreter already present (the slim base has no `curl`, and adding
one purely to probe would enlarge the image), `restart: unless-stopped` so a
crash recovers but an explicit stop stays stopped, a read-only root filesystem,
and all capabilities dropped.

`.dockerignore` excludes `.git`, `.venv`, caches, `.env*`, local MLflow state,
and `artifacts/` wholesale — then re-includes `model.joblib` alone, so a new
subdirectory under `artifacts/` stays out until someone opts it in.

### Troubleshooting

| Symptom | Cause and fix |
| ------- | ------------- |
| Build fails on `COPY …/model.joblib` | No trained model. Run `make train`. |
| `Cannot connect to the Docker daemon` | The daemon is not running. Start Docker Desktop, Rancher Desktop, or Colima. |
| Container exits immediately | The model failed to load, which fails startup by design. `docker logs <name>` shows the reason. |
| `address already in use` | Something else holds 8000. `docker run -p 8080:8000 …`, or change the published port in the compose file. |
| Health stays `starting` for ~30s | Expected. The first probe runs one `interval` after start; `start_period` only stops early failures from counting. |
| Build fails hash verification | `requirements/serve.txt` is out of step with `pyproject.toml`. Run `make lock`. |
| Image larger than expected | ~550 MB, nearly all SciPy, scikit-learn, pandas, and NumPy. The lock already excludes MLflow; shrinking further means trading away the scientific stack. |

## Continuous integration

`.github/workflows/ci.yml` runs on **pull requests targeting `main`** and on
**pushes to `main`** — pull requests are gated before merge, and `main` is
re-checked after it, so merging two individually-green branches cannot leave
`main` broken unnoticed.

Three jobs. `quality` and `model` start in parallel; `docker` waits for `model`.

| Job | What it proves | Steps |
| --- | -------------- | ----- |
| **Python quality** | The code is clean and the suite passes | Ruff lint, Ruff format check, Pytest with coverage |
| **Model validation** | Training still runs end to end and yields servable artifacts | `train-model`, then `scripts/validate_artifacts.py` |
| **Docker build** | The production image still builds *and* serves | Buildx build, start the container, `scripts/smoke_test.py` |

**Why `docker` needs `model`.** The training job uploads `model.joblib` as a
workflow artifact and the Docker job downloads it, so CI builds the image from
the model *this commit's code produces* rather than the one committed to the
repository. Now that `model.joblib` is tracked the handoff is no longer required
for the build to work, but it is still what makes CI a check on the training
pipeline rather than on a checked-in binary.

One consequence worth knowing: because the download overwrites the committed
file in the workspace, CI validates the *freshly trained* artifact, not the
committed one. Render deploys the committed one. See [Remaining
gaps](#remaining-gaps).

**A build is not a passing check.** A wrong `CMD`, or a model the non-root user
cannot read, would both build cleanly and then fail to serve. So the Docker job
starts the image it just built, waits for `/health`, and scores real samples
through the published port before it passes.

Other engineering choices:

- **Least privilege.** `permissions: contents: read` at the top level. Nothing
  writes to the repository, publishes, or comments, so nothing needs more — and
  a new job cannot silently inherit something wider.
- **No secrets, no credentials, no deployment.** `push: false` on the build; CI
  needs no registry access at all until a publishing phase exists.
- **Tracking is isolated and ephemeral.** The training job points
  `MLFLOW_TRACKING_URI` at a SQLite file under `runner.temp`, so every run
  starts from an empty store, nothing lands in the workspace where it could be
  mistaken for a build output, and no server is involved. `validate_artifacts.py`
  re-asserts that the URI never became `http(s)://`.
- **Reproducible.** Python 3.12 explicitly, dependencies from `pyproject.toml`
  with the pip cache keyed on it and on the lock, and the image built from the
  hash-locked `requirements/serve.txt`.
- **No service containers.** Nothing in CI needs one.
- **`APP_ENV: ci`**, a value `Settings` validates, so CI is configured as
  deliberately as production rather than running on local developer defaults.

Actions are pinned to major version tags (`actions/checkout@v4`), which receive
security patches without breaking changes. Pinning to full commit SHAs is
stricter still and worth doing if this repository ever handles anything
sensitive.

### Running the same checks locally

Every job maps to something you can run before pushing:

```bash
make check         # == the Python quality job
make train         # }
make validate      # }== the model validation job
make docker-up     # }
make docker-smoke  # }== the Docker build job
```

To rehearse the training job's isolated tracking exactly as CI configures it —
one temporary directory for everything, so the run cannot overwrite the model
and metrics already in `artifacts/`:

```bash
CI_TMP="$(mktemp -d)"
MLFLOW_TRACKING_URI="sqlite:///$CI_TMP/tracking.db" \
MLFLOW_ARTIFACTS_DIR="$CI_TMP/mlartifacts" \
MODEL_PATH="$CI_TMP/models/logistic_regression/model.joblib" \
REPORTS_DIR="$CI_TMP/metrics" \
  make train validate
```

### Investigating a failed run

1. Open the run from the **Actions** tab, or the check on the pull request, and
   expand the failed job. Ruff lint failures also appear as inline annotations
   on the changed lines, so `quality` failures are usually readable from the
   pull request's **Files changed** view without opening the log at all.
2. **Which job failed tells you where to look.** `quality` is a code problem.
   `model` is a training or metrics problem — and because `docker` needs
   `model`, a skipped `docker` job means training failed, not the image.
3. Download the run's artifacts, at the bottom of the run summary page.
   `evaluation-reports` is uploaded even when the job fails, so a metric that
   moved is diagnosable without reproducing the run; `model-artifact` is the
   exact model the image was built from. Both are kept for 7 days.
4. For a `docker` failure, read the **Show container logs** step. It runs even
   when the smoke test fails, and the API logs one JSON line per event, so a
   startup failure states its own reason.
5. Reproduce locally with the equivalent command above. CI runs the same Ruff,
   the same Pytest, the same `train-model`, and the same `docker build` — there
   is no CI-only tooling for a failure to hide behind.

## Continuous deployment

`.github/workflows/deploy.yml` deploys to Render. It is a **separate workflow,
chained off CI** rather than a fourth job inside it:

```
push to main ──> CI (quality, model, docker) ──┐
                                               │ workflow_run: completed
pull request ──> CI ───────────────────────────┤
                                               ▼
                                         Deploy  ──guards──> POST deploy hook ──> Render
                                                              (repository secret)
```

Why a second workflow rather than a job in `ci.yml`:

- **The credential never sits in a workflow a pull request can edit.** A
  `workflow_run` workflow always executes the copy of the file that is on the
  default branch, so a pull request can change what CI does but cannot change
  what `deploy.yml` does — and so cannot reach the deploy hook. A deploy job
  inside `ci.yml` would run the proposed version of that file.
- **CI stays credential-free.** It needs no secrets at all, which keeps it safe
  to run on contributions.
- **Deployment is gated on the whole of CI**, not on one job's success.

### Triggers and guards

The trigger is `workflow_run` on the workflow **named `CI`** — the `name:` field
in `ci.yml`, not its filename. Renaming the CI workflow silently stops
deployments, because a `workflow_run` trigger matching nothing is not an error.

`workflow_run` fires on *every* completed CI run, including failures and pull
requests, so the job carries three guards on top of the trigger's
`branches: [main]` filter:

| Guard | Condition | What it stops |
| ----- | --------- | ------------- |
| Conclusion | `workflow_run.conclusion == 'success'` | Deploying a red build |
| Trigger | `workflow_run.event == 'push'` | Deploying from a pull request |
| Branch | `workflow_run.head_branch == 'main'` | Deploying any other branch |

The branch guard overlaps the `branches:` filter deliberately. The filter alone
would admit a *fork* pull request whose head branch happens to be named `main`;
the `event == 'push'` guard is what actually excludes it.

A run that fails the guards appears as a **skipped** job, so "CI passed but
nothing deployed" is visible in the Actions tab rather than being a silent
non-event.

Two further properties:

- **`permissions: {}`** — all scopes dropped. The workflow checks nothing out
  and writes no commits, statuses, or comments, so the Actions token needs
  nothing. The deploy hook is unrelated to that token.
- **Serialised, never interrupted.** `concurrency: deploy-render-production`
  with `cancel-in-progress: false`, because aborting a half-applied deploy
  leaves the service in a state no commit describes. GitHub keeps only the
  newest *pending* run per group, so a burst of merges collapses into "deploy
  the latest commit" instead of replaying every intermediate one.

### Required GitHub secret

One secret, `RENDER_DEPLOY_HOOK_URL`.

1. In the **Render** dashboard, open the Web Service → **Settings** → scroll to
   **Deploy Hook** → copy the URL. It looks like
   `https://api.render.com/deploy/srv-XXXX?key=YYYY`.
2. In **GitHub**, go to the repository → **Settings** → **Secrets and variables**
   → **Actions** → **New repository secret**.
3. Name it exactly `RENDER_DEPLOY_HOOK_URL`, paste the URL as the value, and
   save.

**The whole URL is the credential.** The `key` query parameter authenticates the
request, so there is no safe prefix to log — anyone holding the URL can trigger
a deployment. Treat it like a password: never commit it, never echo it, and
rotate it (regenerate the hook in Render, then update the secret) if it leaks.

How the workflow keeps it out of the logs:

- Passed to the step through `env:`, never interpolated into the command line,
  so it cannot appear in a shell trace or the runner's process list.
- `curl --silent` **without** `--show-error`, and `--write-out '%{http_code}'`
  instead of `--fail`. Curl's own failure messages can quote the URL it was
  given; reading the status code ourselves keeps it out of every failure path. A
  transport failure surfaces as HTTP `000` instead.
- Only the HTTP status and Render's `deploy.id` are printed. The response body
  is echoed on failure alone — it distinguishes a deleted service from a
  suspended one — and does not contain the URL.
- Actions additionally masks any registered secret in log output, as a backstop
  rather than the primary defence.

If the secret is missing, the job fails with a clear message instead of silently
calling nothing.

### Before this can work

Three preconditions, none of which are the workflow's doing:

1. **Both workflow files must be on `main`** — **satisfied.** GitHub only fires
   `workflow_run` for workflow files present on the default branch; `ci.yml` and
   `deploy.yml` are both tracked there. A copy of `deploy.yml` living only on a
   feature branch would never trigger.
2. **Turn Render's own auto-deploy off.** A Render Web Service connected to a
   repository deploys on push by default. Leaving that on *and* calling the
   deploy hook means two deployments per merge — the duplicate this workflow is
   meant to prevent. Set **Settings → Auto-Deploy → No** so the hook is the only
   path to production.
3. **The image needs a model artifact in the repository** — **resolved.**
   `model.joblib` is now tracked, so Render's clone contains it and the
   Dockerfile's `COPY` succeeds. Previously `artifacts/` was ignored wholesale
   and the build failed there. See [Regenerating the model
   artifact](#regenerating-the-model-artifact) for why these two files are the
   exception and how to refresh them.

   Committing the artifact was chosen for a 4 KB demo model. The alternative
   worth adopting if this grows — pushing the CI-built image to a registry and
   pointing Render at the image — keeps "the artifact CI verified" and "the
   artifact production runs" the same bytes without putting binaries in Git
   history.

### A green deploy job is not a successful deployment

The hook returns as soon as Render **queues** the build. The build, the health
check, and the cutover all happen afterwards and can each fail. The workflow
therefore reports that the deployment was *requested*, and says so in the job
summary; confirm the outcome in the Render dashboard, or against `/health` and
`/model-info` on the service URL.

Closing that gap means polling the Render API for the deploy's terminal status,
which needs a second credential (a Render API key) and is a deliberate addition
rather than part of this workflow.

Worth adding if this becomes a real production path: a GitHub **environment**
with protection rules, so deployments require an approval or a wait timer and
the hook becomes an environment secret rather than a repository one; and pinning
actions to commit SHAs. Neither is configured here, because both change
repository settings rather than files.

### Remaining gaps

**CI does not validate the committed artifact.** The `docker` job downloads the
freshly trained `model.joblib`, which overwrites the tracked file in the
workspace. So CI proves the *training pipeline* produces a servable model, while
Render deploys the *committed* bytes — and nothing currently checks those. A
stale or corrupted `model.joblib` in a commit would pass CI and then ship.

Byte-comparing the two will not work: the model version embeds the MLflow run
id, so every retrain legitimately produces a different file. The check that does
work is to load the committed artifact *before* the download overwrites it — a
step in the `docker` job, after checkout:

```yaml
- name: Validate the committed model artifact
  run: |
    pip install -e .
    python -c "
    from mlops_classifier.artifact import load_artifact
    from mlops_classifier.config import Settings
    from mlops_classifier.data import load_dataset
    from mlops_classifier.service import PredictionService
    service = PredictionService(load_artifact(Settings().model_path))
    row = {n: float(v) for n, v in load_dataset().features.iloc[0].items()}
    print('committed artifact is servable:', service.predict(row).predicted_label)
    "
```

That asserts the tracked file exists, deserialises, satisfies the serving
layer's feature-contract and class-mapping checks, and can score a real sample.

Note it is deliberately *not* `scripts/validate_artifacts.py`: that script also
gates the evaluation reports, which are not committed, so it exits 1 on a fresh
checkout. Giving it a model-only mode would be the tidier version of this check.
Neither is wired up yet.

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
    web.py              serves the browser interface at /
    static/             the interface itself, shipped inside the wheel
      index.html        page structure
      styles.css        layout and theme
      app.js            form construction, validation, and API calls
      form-schema.json  generated: feature contract and example inputs
tests/                  pytest suite
scripts/
  validate_artifacts.py checks a training run produced servable artifacts
  smoke_test.py         probes a running API over HTTP
  generate_form_schema.py  regenerates static/form-schema.json
requirements/
  serve.txt             pinned, hash-locked serving dependencies
.github/workflows/
  ci.yml                quality, model validation, and Docker build
  deploy.yml            Render deployment, chained off a successful CI run
Dockerfile              multi-stage build of the inference image
docker-compose.yml      local run of that image
```

Training and inference code stay separate, and API code stays separate from
business logic. The first two `scripts/` entries are gates rather than library
code: each one checks an output that unit tests cannot produce — a completed
training run, and a running container — and each is used identically by `make`
and by CI. The third is a code generator, run by hand when the feature contract
changes; its output is committed, and the test suite is what catches a
regeneration that was forgotten.
