"""Build prompts for zero-shot and few-shot baseline experiments."""

import json

import pandas as pd  # type: ignore[import-not-found]

from safety_triage.config import PROJECT_ROOT
from safety_triage.experiments.baseline.data import FIELD_MAP


def prompt_text(name: str) -> str:
    """Read a prompt template from the project prompts directory."""
    return (PROJECT_ROOT / "prompts" / name).read_text(encoding="utf-8")


def select_few_shot_examples(development: pd.DataFrame, count: int = 3) -> pd.DataFrame:
    """Select representative examples while avoiding duplicate incident IDs."""
    selected: list[pd.DataFrame] = []
    ranked = development.copy()
    ranked["NarrativeLength"] = ranked["FinalNarrative"].fillna("").str.len()
    ranked["_length_preference"] = ranked["NarrativeLength"].clip(250, 999)

    groups = [
        ("BodyPartGroup", ranked["BodyPartGroup"].value_counts().index[0]),
        ("NatureGroup", ranked["NatureGroup"].value_counts().index[0]),
        ("EventGroup", ranked["EventGroup"].value_counts().index[0]),
    ]
    used_ids: set[str] = set()
    for column, value in groups:
        candidates = ranked[(ranked[column] == value) & ~ranked["ID"].astype(str).isin(used_ids)]
        if candidates.empty:
            continue
        example = candidates.sort_values("_length_preference", ascending=False).iloc[0]
        selected.append(example.to_frame().T)
        used_ids.add(str(example["ID"]))

    remaining = ranked[
        ~ranked["ID"].astype(str).isin(used_ids)
        & ranked["NarrativeLength"].between(250, 999)
    ].sort_values("_length_preference", ascending=False)
    while len(selected) < count and not remaining.empty:
        example = remaining.iloc[0]
        selected.append(example.to_frame().T)
        used_ids.add(str(example["ID"]))
        remaining = remaining[~remaining["ID"].astype(str).isin(used_ids)]

    return pd.concat(selected, ignore_index=True).head(count)


def format_examples(examples: pd.DataFrame) -> str:
    """Format development records as few-shot demonstrations."""
    formatted = ["Few-shot demonstrations:"]
    for _, row in examples.iterrows():
        expected = {
            field: str(row[column]) if pd.notna(row[column]) else None
            for field, column in FIELD_MAP.items()
        }
        formatted.append(
            json.dumps(
                {
                    "narrative": str(row["FinalNarrative"]),
                    "output": {
                        **expected,
                        "evidence": {
                            "event_title": [],
                            "part_of_body_title": [],
                            "nature_title": [],
                        },
                    },
                },
                indent=2,
                ensure_ascii=True,
            )
        )
    return "\n\n".join(formatted)
