# Senior Engineering Code Review

Act as a Senior ML Engineer reviewing this repository.

Inspect the requested files or the current changes.

Prioritize findings in these areas:

1. Correctness and edge cases.
2. ML data leakage.
3. Training-serving skew.
4. Model reproducibility.
5. API validation and error handling.
6. Security and secrets management.
7. Docker and deployment reliability.
8. Test coverage and test quality.
9. Performance and maintainability.
10. Logging and observability.

For every finding:
- Assign severity: Critical, High, Medium, or Low.
- Identify the file and relevant code location.
- Explain the problem.
- Explain the production impact.
- Suggest a concrete fix.

Do not invent problems.
Do not modify code unless explicitly requested.
Start with the most important findings.