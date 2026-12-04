"""Generate the web form's schema and example inputs from the dataset.

The browser form needs three things that all derive from the column contract:
the exact feature names in their fitted order, a grouping for the layout, and a
valid example vector for the "Load Example" button. Deriving them at request
time would mean the serving process parsing the dataset on every page load, and
hard-coding them in JavaScript would be a second copy of the contract, free to
drift from the model that was actually fitted.

So they are generated once, here, and committed as a static JSON file.
``test_web.py`` asserts the committed file still matches ``feature_names()``, so
drift fails the suite rather than reaching a user.

Run after anything that changes the feature contract:
    python scripts/generate_form_schema.py

No model is loaded or fitted: the examples come from the dataset itself.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mlops_classifier.data import feature_names, load_dataset

OUTPUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "mlops_classifier"
    / "api"
    / "static"
    / "form-schema.json"
)

# The dataset's 30 columns are three measurements of the same ten properties, so
# the form is grouped the same way. Each entry is (group key, title, blurb) plus
# the rule that assigns a column to it.
GROUPS: tuple[tuple[str, str, str], ...] = (
    ("mean", "Mean Features", "Average value of each property across the cell nuclei."),
    ("error", "Standard Error Features", "Standard error of each property across the cell nuclei."),
    ("worst", "Worst Features", "Largest (worst) value of each property across the cell nuclei."),
)


def group_of(name: str) -> str:
    """Which form section a feature belongs to."""
    if name.startswith("mean_"):
        return "mean"
    if name.endswith("_error"):
        return "error"
    if name.startswith("worst_"):
        return "worst"
    msg = f"{name!r} matches none of the three known groups"
    raise ValueError(msg)


def label_of(name: str) -> str:
    """A short label, with the group's own prefix or suffix removed.

    The section heading already says "Mean", so repeating it on all ten of its
    fields is noise. The exact API field name is kept alongside this and shown
    in the UI, so nothing becomes ambiguous.
    """
    stem = name.removeprefix("mean_").removeprefix("worst_").removesuffix("_error")
    return stem.replace("_", " ").capitalize()


def build_schema() -> dict[str, Any]:
    """Assemble the form schema and examples from the dataset."""
    names = feature_names()
    dataset = load_dataset()
    frame = dataset.features

    groups: list[dict[str, Any]] = []
    for key, title, description in GROUPS:
        members = [name for name in names if group_of(name) == key]
        groups.append(
            {
                "key": key,
                "title": title,
                "description": description,
                "features": [
                    {
                        "name": name,
                        "label": label_of(name),
                        # The observed range, used for placeholder text only --
                        # not as a hard bound. A real measurement outside the
                        # training range should still be scoreable, and the
                        # model's response to it is the interesting part.
                        "observed_min": round(float(frame[name].min()), 4),
                        "observed_max": round(float(frame[name].max()), 4),
                    }
                    for name in members
                ],
            }
        )

    assigned = [feature["name"] for group in groups for feature in group["features"]]
    if sorted(assigned) != sorted(names):
        msg = f"grouping lost or duplicated columns: {len(assigned)} vs {len(names)}"
        raise ValueError(msg)

    # One real row per class, taken deterministically (the first of each) so
    # regenerating this file produces the same examples. In this project's
    # encoding the target is 1 for malignant -- inverted from raw scikit-learn.
    examples = []
    for target, example_id, title in ((1, "malignant", "Malignant"), (0, "benign", "Benign")):
        rows = frame[dataset.target == target]
        row = rows.iloc[0]
        examples.append(
            {
                "id": example_id,
                "title": f"{title} sample",
                "description": (
                    f"Row {int(row.name)} of the Breast Cancer Wisconsin dataset, "
                    f"a known {example_id} case."
                ),
                "values": {name: float(row[name]) for name in names},
            }
        )

    return {
        "generated_by": "scripts/generate_form_schema.py",
        "source": "sklearn.datasets.load_breast_cancer",
        "feature_names": list(names),
        "groups": groups,
        "examples": examples,
    }


def main() -> int:
    """Write the schema and report what went into it."""
    schema = build_schema()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {OUTPUT_PATH}")
    print(f"  {len(schema['feature_names'])} features in {len(schema['groups'])} groups")
    for group in schema["groups"]:
        print(f"    {group['title']}: {len(group['features'])}")
    print(f"  {len(schema['examples'])} examples: {[e['id'] for e in schema['examples']]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
