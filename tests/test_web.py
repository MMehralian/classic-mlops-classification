"""The browser interface served at the root path.

Two concerns here. The first is ordinary HTTP: the page and its assets are
reachable, and adding them has not shadowed the JSON API. The second matters
more -- the form is built from a *generated* file, so these tests are what stops
``static/form-schema.json`` drifting away from the model's feature contract
after a regeneration is forgotten.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from mlops_classifier.api import web
from mlops_classifier.api.app import create_app
from mlops_classifier.api.web import STATIC_DIR
from mlops_classifier.config import Settings
from mlops_classifier.data import NEGATIVE_CLASS, POSITIVE_CLASS, feature_names, load_dataset

pytestmark = pytest.mark.usefixtures("_restore_root_logger")

STATIC_ASSETS = ("index.html", "styles.css", "app.js", "form-schema.json")


@pytest.fixture
def client(artifact_file: Path) -> Iterator[TestClient]:
    """A client whose application has completed startup, so the model is loaded."""
    settings = Settings(_env_file=None, model_path=artifact_file)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def schema() -> dict[str, Any]:
    """The committed form schema, read exactly as the browser receives it."""
    return json.loads((STATIC_DIR / "form-schema.json").read_text(encoding="utf-8"))


# --- GET / --------------------------------------------------------------------


def test_root_serves_the_interface(client: TestClient) -> None:
    """The root path used to 404; it is now the application's entry point."""
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "<form" in response.text
    assert 'id="predict-form"' in response.text


def test_root_page_references_its_assets(client: TestClient) -> None:
    body = client.get("/").text

    assert "./static/styles.css" in body
    assert "./static/app.js" in body


def test_the_interface_is_not_advertised_in_the_openapi_schema(client: TestClient) -> None:
    """The documented API surface stays JSON-only: `/` returns HTML for a browser."""
    paths = client.get("/openapi.json").json()["paths"]

    assert "/" not in paths
    assert set(paths) == {"/health", "/model-info", "/predict"}


# --- static assets ------------------------------------------------------------


@pytest.mark.parametrize("asset", STATIC_ASSETS)
def test_static_assets_are_served(client: TestClient, asset: str) -> None:
    response = client.get(f"/static/{asset}")

    assert response.status_code == 200
    assert response.content, f"{asset} was served empty"


def test_static_assets_ship_inside_the_package() -> None:
    """They live under the package so ``pip install .`` carries them into the image."""
    assert STATIC_DIR.is_dir()
    assert STATIC_DIR.parent.name == "api"
    for asset in STATIC_ASSETS:
        assert (STATIC_DIR / asset).is_file(), f"{asset} is missing"


def test_a_missing_static_file_is_a_404(client: TestClient) -> None:
    assert client.get("/static/does-not-exist.js").status_code == 404


def test_absent_assets_fail_at_construction_not_per_request(
    monkeypatch: pytest.MonkeyPatch, artifact_file: Path, tmp_path: Path
) -> None:
    """A packaging mistake should be the first log line, not a 404 per visitor."""
    monkeypatch.setattr(web, "INDEX_FILE", tmp_path / "nowhere" / "index.html")

    with pytest.raises(web.StaticAssetsMissingError, match="static assets not found"):
        create_app(Settings(_env_file=None, model_path=artifact_file))


def test_the_script_fetches_the_schema_it_is_served_with(client: TestClient) -> None:
    """Guards the one coupling a rename would silently break."""
    script = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    match = re.search(r'SCHEMA_URL\s*=\s*"\./([^"]+)"', script)

    assert match, "app.js no longer declares SCHEMA_URL as a relative literal"
    assert client.get(f"/{match.group(1)}").status_code == 200


# --- the generated form schema ------------------------------------------------


def test_the_schema_lists_every_feature_in_the_fitted_order(schema: dict[str, Any]) -> None:
    """The order the model was fitted in, not an alphabetical or arbitrary one."""
    assert schema["feature_names"] == list(feature_names())


def test_the_form_sections_partition_the_features(schema: dict[str, Any]) -> None:
    """Three sections, ten features each, nothing lost or shown twice."""
    groups = schema["groups"]
    assert [group["title"] for group in groups] == [
        "Mean Features",
        "Standard Error Features",
        "Worst Features",
    ]

    assigned = [feature["name"] for group in groups for feature in group["features"]]
    assert sorted(assigned) == sorted(feature_names())
    assert [len(group["features"]) for group in groups] == [10, 10, 10]


def test_every_field_carries_a_label_and_a_range(schema: dict[str, Any]) -> None:
    for group in schema["groups"]:
        for feature in group["features"]:
            assert feature["label"]
            assert feature["observed_min"] <= feature["observed_max"]


# --- the example inputs -------------------------------------------------------


def test_examples_contain_exactly_the_expected_features(schema: dict[str, Any]) -> None:
    """The "Load Example" payload has to satisfy `extra="forbid"` and no missing keys."""
    expected = list(feature_names())

    assert [example["id"] for example in schema["examples"]] == [
        POSITIVE_CLASS,
        NEGATIVE_CLASS,
    ]
    for example in schema["examples"]:
        assert list(example["values"]) == expected
        assert len(example["values"]) == 30


def test_example_values_are_finite_numbers(schema: dict[str, Any]) -> None:
    """A NaN or an Infinity in here would be rejected by the request schema."""
    for example in schema["examples"]:
        for name, value in example["values"].items():
            assert isinstance(value, float | int), f"{example['id']}.{name} is not numeric"
            assert math.isfinite(value), f"{example['id']}.{name} is not finite"


def test_example_values_come_from_the_dataset(schema: dict[str, Any]) -> None:
    """Not invented: each example must be a real row, of the class it claims."""
    dataset = load_dataset()
    columns = list(feature_names())

    for example in schema["examples"]:
        row = [example["values"][name] for name in columns]
        matches = (dataset.features[columns] == row).all(axis=1)

        assert matches.any(), f"the {example['id']} example matches no dataset row"
        expected_target = 1 if example["id"] == POSITIVE_CLASS else 0
        assert set(dataset.target[matches]) == {expected_target}


def test_each_example_is_accepted_and_classified_as_its_own_class(
    client: TestClient, schema: dict[str, Any]
) -> None:
    """End to end over the real contract: what the button loads, the API accepts."""
    for example in schema["examples"]:
        response = client.post("/predict", json=example["values"])

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["predicted_label"] == example["id"]
        assert set(body["probabilities"]) == {POSITIVE_CLASS, NEGATIVE_CLASS}
        assert body["probabilities"][example["id"]] > 0.5


# --- the JSON API is unaffected ----------------------------------------------


def test_mounting_the_interface_does_not_shadow_the_api(
    client: TestClient, malignant_sample: dict[str, float]
) -> None:
    """The static mount is at `/static`, so no API route can be captured by it."""
    assert client.get("/health").json()["model_loaded"] is True
    assert client.get("/model-info").json()["n_features"] == 30
    assert client.post("/predict", json=malignant_sample).status_code == 200
