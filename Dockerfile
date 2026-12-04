# syntax=docker/dockerfile:1

# Inference image. It serves a model from a file: no tracking server, no
# database, no network dependency, and no access to the developer's filesystem.
#
# Pinned by digest rather than tag, because `python:3.12-slim-bookworm` is a
# moving target and an image that rebuilds differently next month is not
# reproducible. Refresh deliberately with `make docker-base-digest`.
ARG PYTHON_IMAGE=python@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

# --- build stage --------------------------------------------------------------
# Compilers and build metadata stay here; only the finished virtualenv is
# carried into the runtime image.
FROM ${PYTHON_IMAGE} AS build

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /src

RUN python -m venv /opt/venv

# Dependencies first, from the fully pinned lock, so editing source does not
# reinstall scikit-learn. `--require-hashes` makes the install verifiable: every
# downloaded file must match the digest recorded when the lock was generated, so
# a compromised or re-uploaded package fails the build instead of shipping.
COPY requirements/serve.txt ./requirements/serve.txt
RUN pip install --require-hashes --no-deps -r requirements/serve.txt

# Then the application. `--no-deps` because the lock is authoritative -- this
# step must never quietly resolve a version the lock did not pin.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

# --- runtime stage ------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS runtime

ARG APP_UID=10001

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    APP_ENV=production \
    LOG_FORMAT=json \
    PORT=8000 \
    MODEL_PATH=/app/artifacts/models/logistic_regression/model.joblib

# A fixed non-root UID, so a mounted volume's ownership is predictable and the
# container never runs as root.
RUN useradd --create-home --uid "${APP_UID}" --user-group app

WORKDIR /app

COPY --from=build /opt/venv /opt/venv

# The trained pipeline, and the only runtime input the image needs. `artifacts/`
# is git-ignored, so a fresh clone has none and this line fails the build rather
# than producing an image that starts and cannot predict -- run `make train`
# first. Left root-owned and world-readable on purpose: the application user can
# read its model but cannot overwrite it.
COPY artifacts/models/logistic_regression/model.joblib /app/artifacts/models/logistic_regression/model.joblib

USER app

EXPOSE 8000

# Dependency-free, and reads the same PORT the server binds, so overriding the
# port cannot leave the probe checking the wrong one. `urlopen` raises on any
# non-2xx response, which is the non-zero exit the daemon looks for.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c 'import os, urllib.request; urllib.request.urlopen("http://127.0.0.1:" + os.environ.get("PORT", "8000") + "/health").read()'

# Production serving: no --reload, bound to every interface so the port is
# reachable from outside the container, and honouring PORT for platforms that
# assign one (Render). `exec` leaves uvicorn as PID 1 so it receives SIGTERM
# directly and shuts down gracefully instead of being killed after the timeout.
CMD ["sh", "-c", "exec uvicorn mlops_classifier.api.app:create_app --factory --host 0.0.0.0 --port ${PORT:-8000}"]
