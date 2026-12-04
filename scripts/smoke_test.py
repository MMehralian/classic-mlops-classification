"""Exercise a running API over HTTP, using real rows from the real dataset.

The test suite covers the application in-process with ``TestClient``; this
covers the deployed artefact instead -- the container actually built, listening
on an actual socket, serving the model baked into its image. It is the check
that catches what unit tests structurally cannot: a wrong CMD, a missing model
file, an unreadable artifact under the non-root user, a port never bound.

Usage:
    python scripts/smoke_test.py [BASE_URL]

Runs every check before reporting, so one failure does not hide the others, and
exits non-zero if any failed -- so it is usable as a deployment gate.
"""

from __future__ import annotations

import json
import sys
from http import HTTPStatus
from typing import Any

import httpx
from sklearn.datasets import load_breast_cancer

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
EXPECTED_FEATURES = 30
# Probabilities come back as JSON doubles, so compare their sum to 1 with the
# slack a float round-trip needs rather than exactly.
SUM_TOLERANCE = 1e-9

failures: list[str] = []


def check(description: str, *, ok: bool, detail: object = "") -> None:
    """Record one expectation, printing its outcome either way."""
    print(f"  {'PASS' if ok else 'FAIL'}  {description}{f' -- {detail}' if detail else ''}")
    if not ok:
        failures.append(description)


def sample_rows() -> dict[str, dict[str, float]]:
    """One true-malignant and one true-benign row, keyed by their true label.

    Built from the dataset itself rather than hardcoded, so the payload cannot
    drift from the columns the model was fitted on.
    """
    bunch = load_breast_cancer()
    names = [str(name).replace(" ", "_") for name in bunch.feature_names]
    malignant_code = list(bunch.target_names).index("malignant")

    rows: dict[str, dict[str, float]] = {}
    for label, code in (("malignant", malignant_code), ("benign", 1 - malignant_code)):
        index = next(i for i, target in enumerate(bunch.target) if target == code)
        rows[label] = dict(zip(names, (float(v) for v in bunch.data[index]), strict=True))
    return rows


def check_health(client: httpx.Client) -> None:
    print("GET /health")
    response = client.get("/health")
    check("responds 200", ok=response.status_code == HTTPStatus.OK, detail=response.status_code)
    body: dict[str, Any] = response.json()
    check("reports a loaded model", ok=body.get("model_loaded") is True, detail=body)
    check("status is ok", ok=body.get("status") == "ok", detail=body.get("status"))


def check_model_info(client: httpx.Client) -> None:
    print("GET /model-info")
    response = client.get("/model-info")
    check("responds 200", ok=response.status_code == HTTPStatus.OK, detail=response.status_code)
    body: dict[str, Any] = response.json()
    check(
        f"expects {EXPECTED_FEATURES} features",
        ok=body.get("n_features") == EXPECTED_FEATURES,
        detail=body.get("n_features"),
    )
    check(
        "publishes the project's class mapping",
        ok=body.get("classes") == {"0": "benign", "1": "malignant"},
        detail=body.get("classes"),
    )
    check(
        "treats malignant as the positive class",
        ok=body.get("positive_class") == "malignant",
        detail=body.get("positive_class"),
    )
    print(f"        model={body.get('model_type')} version={body.get('model_version')}")


def check_predictions(client: httpx.Client, rows: dict[str, dict[str, float]]) -> None:
    for true_label, payload in rows.items():
        print(f"POST /predict  (a true {true_label} sample)")
        response = client.post("/predict", json=payload)
        check("responds 200", ok=response.status_code == HTTPStatus.OK, detail=response.status_code)
        if response.status_code != HTTPStatus.OK:
            continue
        body: dict[str, Any] = response.json()
        probabilities: dict[str, float] = body.get("probabilities", {})
        check(
            f"predicts {true_label}",
            ok=body.get("predicted_label") == true_label,
            detail=body.get("predicted_label"),
        )
        check(
            "probabilities are labelled and sum to 1",
            ok=set(probabilities) == {"malignant", "benign"}
            and abs(sum(probabilities.values()) - 1.0) < SUM_TOLERANCE,
            detail=probabilities,
        )
        print(f"        {json.dumps(body)}")


def check_validation(client: httpx.Client, payload: dict[str, float]) -> None:
    """The rejections a deployed API must still perform, not just the happy path."""
    print("POST /predict  (invalid input)")
    cases: list[tuple[str, dict[str, Any], str]] = [
        ("a missing feature", {k: v for k, v in payload.items() if k != "mean_radius"}, "missing"),
        ("an unknown feature", {**payload, "not_a_feature": 1.0}, "extra_forbidden"),
        ("a non-numeric value", {**payload, "mean_radius": "17.99"}, "float_type"),
    ]
    for description, body, expected_type in cases:
        response = client.post("/predict", json=body)
        types = {detail["type"] for detail in response.json().get("detail", [])}
        check(
            f"rejects {description} with 422 {expected_type}",
            ok=response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY and types == {expected_type},
            detail=f"{response.status_code} {sorted(types)}",
        )

    # NaN is not legal JSON, so it has to be sent as a raw body: `json.dumps`
    # emits it by default and real Python clients therefore do too.
    raw = json.dumps({**payload, "mean_radius": float("nan")})
    response = client.post("/predict", content=raw, headers={"content-type": "application/json"})
    types = {detail["type"] for detail in response.json().get("detail", [])}
    check(
        "rejects NaN with 422 finite_number",
        ok=response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY and types == {"finite_number"},
        detail=f"{response.status_code} {sorted(types)}",
    )


def main() -> int:
    base_url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_BASE_URL
    print(f"Smoke-testing {base_url}\n")

    rows = sample_rows()
    try:
        with httpx.Client(base_url=base_url, timeout=15.0) as client:
            check_health(client)
            check_model_info(client)
            check_predictions(client, rows)
            check_validation(client, rows["malignant"])
    except httpx.HTTPError as error:
        print(f"\nCould not reach {base_url}: {error}")
        return 1

    if failures:
        print(f"\n{len(failures)} check(s) failed:")
        for failure in failures:
            print(f"  - {failure}")
        return 1

    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
