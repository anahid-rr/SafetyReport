"""Load and prepare data for baseline experiments."""

import json
from collections import Counter

import numpy as np
import pandas as pd

from safety_triage.config import PROJECT_ROOT

FIELD_MAP = {
    "event_title": "EventGroup",
    "part_of_body_title": "BodyPartGroup",
    "nature_title": "NatureGroup",
}
GROUP_COLUMNS = ("EventGroup", "BodyPartGroup", "NatureGroup")


def select_label_mixed_sample(
    records: pd.DataFrame,
    limit: int,
    seed: int = 7374,
) -> pd.DataFrame:
    """Select a reproducible random sample that prioritizes covering each observed label."""
    if limit < 1:
        raise ValueError("Sample limit must be a positive integer.")
    if not set(GROUP_COLUMNS).issubset(records.columns):
        raise ValueError(f"Records must contain all label columns: {GROUP_COLUMNS}")

    sample_size = min(limit, len(records))
    if sample_size == len(records):
        return records.copy().reset_index(drop=True)

    labels_by_position = [
        {(column, str(row[column])) for column in GROUP_COLUMNS}
        for _, row in records.iterrows()
    ]
    label_frequencies = Counter(
        label for labels in labels_by_position for label in labels
    )
    uncovered = set(label_frequencies)
    selected: list[int] = []
    rng = np.random.default_rng(seed)

    while uncovered and len(selected) < sample_size:
        rarest = min(uncovered, key=lambda label: label_frequencies[label])
        candidates = [
            position
            for position, labels in enumerate(labels_by_position)
            if position not in selected and rarest in labels
        ]
        if not candidates:
            uncovered.remove(rarest)
            continue
        gains = {
            position: len(labels_by_position[position] & uncovered)
            for position in candidates
        }
        best_gain = max(gains.values())
        best_candidates = [
            position for position, gain in gains.items() if gain == best_gain
        ]
        chosen = int(rng.choice(best_candidates))
        selected.append(chosen)
        uncovered.difference_update(labels_by_position[chosen])

    remaining = [
        position for position in range(len(records)) if position not in selected
    ]
    if len(selected) < sample_size:
        fill = rng.choice(remaining, size=sample_size - len(selected), replace=False)
        selected.extend(int(position) for position in fill)

    return records.iloc[selected].copy().reset_index(drop=True)


def load_baseline_data(
    limit: int | None = None,
    split: str = "held_out",
    seed: int = 7374,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """Load few-shot examples and target records from the requested split."""
    processed = PROJECT_ROOT / "data" / "processed"
    development = pd.read_csv(
        processed / "development_grouped.csv", dtype={"ID": str}
    )
    held_out = pd.read_csv(processed / "held_out_grouped.csv", dtype={"ID": str})
    review = pd.read_csv(
        processed / "group_mapping_review.csv",
        dtype={"ID": str},
        keep_default_na=False,
    )
    flagged_ids = set(
        review.loc[
            review["Dimension"].isin(GROUP_COLUMNS),
            "ID",
        ]
    )
    development["ID"] = development["ID"].astype(str)
    held_out["ID"] = held_out["ID"].astype(str)
    clean_development = development[~development["ID"].isin(flagged_ids)].copy()

    if split == "held_out":
        examples = clean_development
        records = held_out.head(limit) if limit is not None else held_out
    elif split == "development":
        if limit is None:
            raise ValueError("A --limit is required when sampling development records.")
        records = select_label_mixed_sample(clean_development, limit, seed)
        target_ids = set(records["ID"])
        examples = clean_development[~clean_development["ID"].isin(target_ids)].copy()
    else:
        raise ValueError("split must be either 'development' or 'held_out'.")

    labels = json.loads((processed / "labels_grouped.json").read_text(encoding="utf-8"))
    return examples, records.reset_index(drop=True), labels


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
