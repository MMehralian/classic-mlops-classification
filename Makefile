.DEFAULT_GOAL := help
.PHONY: help install lint format test check clean

PYTHON ?= python3.12
VENV   := .venv
BIN    := $(VENV)/bin

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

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

clean: ## Remove caches and build artifacts
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov build dist
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
