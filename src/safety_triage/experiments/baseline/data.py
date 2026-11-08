"""Load and prepare data for baseline experiments."""

import json
from pathlib import Path

import pandas as pd

from safety_triage.config import PROJECT_ROOT

FIELD_MAP = {
    "event_title": "EventGroup",
    "part_of_body_title": "BodyPartGroup",
    "nature_title": "NatureGroup",
}


def load_baseline_data(limit: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """Load development and held-out records, optionally limiting the held-out records."""
    processed = PROJECT_ROOT / "data" / "processed"
    development = pd.read_csv(processed / "development.csv")
    held_out = pd.read_csv(processed / "held_out.csv")
    records = held_out.head(limit) if limit else held_out
    labels = json.loads((processed / "labels.json").read_text(encoding="utf-8"))
    return development, records, labels


def labels_by_output_field(labels: dict[str, list[str]]) -> dict[str, list[str]]:
    """Convert canonical labels keyed by CSV columns into prompt output-field keys."""
    return {
        output_field: labels.get(csv_field, [])
        for output_field, csv_field in FIELD_MAP.items()
    }


def canonical_label_block(labels_by_field: dict[str, list[str]]) -> str:
    """Format the allowed labels as a JSON block for the model prompt."""
    import json as json_module

    lines = [
        "Canonical labels:",
        json_module.dumps(
            {
                csv_field: labels_by_field[output_field]
                for output_field, csv_field in FIELD_MAP.items()
            },
            indent=2,
            ensure_ascii=True,
        ),
    ]
    return "\n".join(lines)
