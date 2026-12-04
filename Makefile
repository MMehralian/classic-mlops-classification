.DEFAULT_GOAL := help
.PHONY: help install lint format test check train mlflow-ui serve clean clean-mlflow

PYTHON ?= python3.12
VENV   := .venv
BIN    := $(VENV)/bin

# Absolute, so the targets behave the same from any directory.
ROOT       := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
MLFLOW_DB  := $(ROOT)/mlflow.db
MLFLOW_UI_PORT ?= 5002
API_HOST ?= 127.0.0.1
API_PORT ?= 8000

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-13s\033[0m %s\n", $$1, $$2}'

install: ## Create the virtualenv and install the project with dev extras
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e ".[dev]"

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

mlflow-ui: ## Serve the MLflow UI against the local SQLite store
	@echo "MLflow UI: http://127.0.0.1:$(MLFLOW_UI_PORT)"
	$(BIN)/mlflow ui --backend-store-uri "sqlite:///$(MLFLOW_DB)" --port $(MLFLOW_UI_PORT)

serve: ## Serve the API with autoreload (requires a trained model)
	@echo "API docs: http://$(API_HOST):$(API_PORT)/docs"
	$(BIN)/uvicorn mlops_classifier.api.app:create_app --factory --reload \
		--host $(API_HOST) --port $(API_PORT)

clean: ## Remove caches and build artifacts
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov build dist
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

clean-mlflow: ## Delete the local tracking database and artifacts
	rm -rf "$(MLFLOW_DB)" "$(ROOT)/mlartifacts" "$(ROOT)/artifacts"
