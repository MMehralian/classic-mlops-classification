# Run Project Quality Checks

Inspect the repository and execute the available quality checks.

Run:
1. Pytest.
2. Ruff lint.
3. Ruff format check.
4. Docker build if a Dockerfile exists.

Requirements:
- Do not claim a check passed unless it was actually executed.
- If a check fails, identify the root cause.
- Distinguish application failures from environment or dependency issues.
- Do not hide or silently ignore failures.
- Do not modify code unless explicitly requested.

At the end, provide a concise report with:
- Command executed.
- Pass/fail status.
- Relevant failure details.
- Recommended next action.