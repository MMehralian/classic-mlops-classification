# Project Instructions

## Project Overview
Build a production-oriented classic Machine Learning classification project to demonstrate end-to-end ML Engineering and MLOps capabilities.

The project uses the Scikit-learn Breast Cancer Wisconsin dataset and Logistic Regression.

The primary goal is engineering quality, reproducibility, testing, observability, containerization, CI/CD, and deployment — not model complexity.

## Technology Stack
- Python 3.12
- Scikit-learn
- Pandas and NumPy
- MLflow for experiment tracking
- FastAPI for model serving
- Pydantic for request validation
- Pytest for testing
- Ruff for linting and formatting
- Docker and Docker Compose
- PostgreSQL as the local MLflow backend store
- GitHub Actions for CI
- Render for deployment

## Architecture Requirements
- Keep training and inference code separate.
- Keep API code separate from business logic.
- Use Scikit-learn Pipeline to prevent preprocessing leakage.
- Fit preprocessing only on training data.
- Use deterministic and stratified data splitting.
- Load the trained model once at application startup.
- Never retrain the model during API requests.
- Define the positive class explicitly as malignant.
- Track model parameters, metrics, artifacts, and signatures in MLflow.
- Make the serving model artifact reproducible and versioned.

## API Requirements
Implement:
- GET /health
- GET /model-info
- POST /predict

Validate input with Pydantic.
Return prediction, class probabilities, and model version.
Handle invalid input and model loading errors safely.

## Engineering Standards
- Use type hints.
- Write small, focused functions.
- Avoid unnecessary abstractions.
- Use structured logging.
- Never hardcode secrets.
- Read configuration from environment variables.
- Keep Docker images reproducible.
- Use service names rather than localhost for container-to-container communication.
- Add meaningful tests for data, training, and API behavior.

## ML Standards
- Use a train/validation/test strategy.
- Avoid data leakage.
- Report Accuracy, Precision, Recall, F1, and ROC-AUC.
- Save the classification report and confusion matrix.
- Log the dataset and model configuration.
- Do not use the test set for model selection.

## Git Standards
- Use feature branches.
- Make small, meaningful commits.
- Do not commit secrets, local databases, model artifacts unless explicitly required, or temporary files.
- Never force push.
- Never modify Git history without explicit approval.
- Never push or merge to main without explicit approval.

## Workflow Rules
- Work in small, verifiable phases.
- Before implementing a phase, explain the intended changes.
- After implementation, run relevant tests and report the results.
- Do not silently skip failing tests.
- Do not claim that deployment succeeded unless it has actually been verified.
- Ask before introducing major dependencies or changing architecture.
- Do not overwrite existing user work without permission.

## Communication
Explain important engineering decisions briefly.
Prefer production-quality solutions over shortcuts.
When something is uncertain, state the assumption rather than inventing information.