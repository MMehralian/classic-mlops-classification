.DEFAULT_GOAL := help
.PHONY: help install lock lint format test check train validate form-schema \
        mlflow-ui serve docker-build docker-up docker-down docker-logs docker-smoke \
        docker-base-digest clean clean-mlflow

PYTHON ?= python3.12
VENV   := .venv
BIN    := $(VENV)/bin

# Absolute, so the targets behave the same from any directory.
ROOT       := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
MLFLOW_DB  := $(ROOT)/mlflow.db
MLFLOW_UI_PORT ?= 5002
API_HOST ?= 127.0.0.1
API_PORT ?= 8000

MODEL_ARTIFACT := $(ROOT)/artifacts/models/logistic_regression/model.joblib
IMAGE          ?= mlops-classifier:local
BASE_IMAGE     ?= python:3.12-slim-bookworm

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-13s\033[0m %s\n", $$1, $$2}'

install: ## Create the virtualenv and install the project with dev extras
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e ".[dev]"

lock: ## Regenerate the pinned serving lock from pyproject dependencies
	uv pip compile pyproject.toml --universal --generate-hashes --no-annotate \
		-o requirements/serve.txt

lint: ## Run Ruff lint and formatting checks
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format: ## Apply Ruff formatting and safe lint fixes
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

test: ## Run the test suite with coverage
	$(BIN)/pytest --cov

check: lint test ## Run everything CI runs

train: ## Train the model, tracking to the local SQLite store
	$(BIN)/train-model

validate: ## Check the trained artifacts are complete and servable, as CI does
	$(BIN)/python scripts/validate_artifacts.py

# Only needed when the feature contract changes. The committed output is checked
# against feature_names() by the test suite, so forgetting this fails CI rather
# than shipping a form that disagrees with the model.
form-schema: ## Regenerate the web form's feature schema and example inputs
	$(BIN)/python scripts/generate_form_schema.py

mlflow-ui: ## Serve the MLflow UI against the local SQLite store
	@echo "MLflow UI: http://127.0.0.1:$(MLFLOW_UI_PORT)"
	$(BIN)/mlflow ui --backend-store-uri "sqlite:///$(MLFLOW_DB)" --port $(MLFLOW_UI_PORT)

serve: ## Serve the API with autoreload (requires a trained model)
	@echo "API docs: http://$(API_HOST):$(API_PORT)/docs"
	$(BIN)/uvicorn mlops_classifier.api.app:create_app --factory --reload \
		--host $(API_HOST) --port $(API_PORT)

# --- Containers ---------------------------------------------------------------
# The image bakes in the trained pipeline, so every target that builds depends on
# the artifact existing. Make checks the file rather than assuming, which turns a
# missing model into one clear message instead of a COPY failure mid-build.
$(MODEL_ARTIFACT):
	@echo "No model artifact at $@ -- running training first."
	$(MAKE) train

docker-build: $(MODEL_ARTIFACT) ## Build the inference image
	docker build -t $(IMAGE) .

docker-up: $(MODEL_ARTIFACT) ## Build and start the API container in the background
	docker compose up --build -d

docker-down: ## Stop and remove the API container
	docker compose down

docker-logs: ## Follow the API container's logs
	docker compose logs -f api

docker-smoke: ## Check the running container's health and endpoints
	$(BIN)/python scripts/smoke_test.py

docker-base-digest: ## Print the current digest of the base image, to refresh the pin
	docker pull $(BASE_IMAGE)
	@docker image inspect $(BASE_IMAGE) --format '{{index .RepoDigests 0}}'

clean: ## Remove caches and build artifacts
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov build dist
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

clean-mlflow: ## Delete the local tracking database and artifacts
	rm -rf "$(MLFLOW_DB)" "$(ROOT)/mlartifacts" "$(ROOT)/artifacts"
