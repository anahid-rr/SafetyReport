import argparse

import numpy as np
import pandas as pd

from safety_triage.config import PROJECT_ROOT
from safety_triage.data.load_sql import load_incidents
from safety_triage.group_labels import group_body, group_event, group_nature

TARGET_FIELDS = [
    "FinalNarrative",
    "EventTitle",
    "Part_of_Body_Title",
    "NatureTitle",
]


def clean_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return " ".join(str(value).split())


def allocate_sqrt_sample_counts(counts: pd.Series, sample_size: int) -> dict[str, int]:
    values = np.sqrt(counts.astype(float))
    proportional = values * sample_size / values.sum()
    allocations = np.floor(proportional).astype(int)

    remainder = sample_size - int(allocations.sum())
    fractions = proportional - allocations
    for index in fractions.sort_values(ascending=False).index[:remainder]:
        allocations.loc[index] += 1

    return allocations.to_dict()


def select_sample(
    records: pd.DataFrame,
    sample_size: int = 300,
    random_seed: int = 7374,
) -> pd.DataFrame:
    candidates = records.copy()
    for column in TARGET_FIELDS:
        candidates[column] = candidates[column].map(clean_text)

    candidates = candidates[
        candidates["FinalNarrative"].str.len().ge(100)
        & candidates["EventTitle"].ne("")
        & candidates["Part_of_Body_Title"].ne("")
        & candidates["NatureTitle"].ne("")
    ].drop_duplicates(subset=["ID"])
    candidates = candidates.drop_duplicates(subset=["FinalNarrative"])

    candidates["NarrativeLength"] = candidates["FinalNarrative"].str.len()
    candidates["LengthScore"] = np.select(
        [
            candidates["NarrativeLength"].between(250, 999),
            candidates["NarrativeLength"].between(150, 249),
        ],
        [3, 2],
        default=1,
    )
    body_codes = candidates["Part_of_Body"] if "Part_of_Body" in candidates else [None] * len(candidates)
    nature_codes = candidates["Nature"] if "Nature" in candidates else [None] * len(candidates)
    event_codes = candidates["Event"] if "Event" in candidates else [None] * len(candidates)
    candidates["BodyPartGroup"] = [
        group_body(title, code)
        for title, code in zip(candidates["Part_of_Body_Title"], body_codes)
    ]
    candidates["NatureGroup"] = [
        group_nature(title, code)
        for title, code in zip(candidates["NatureTitle"], nature_codes)
    ]
    candidates["EventGroup"] = [
        group_event(title, code)
        for title, code in zip(candidates["EventTitle"], event_codes)
    ]

    rng = np.random.default_rng(random_seed)
    candidates["_RandomOrder"] = rng.random(len(candidates))
    allocations = allocate_sqrt_sample_counts(
        candidates.groupby("BodyPartGroup").size(),
        min(sample_size, len(candidates)),
    )

    selected_parts: list[pd.DataFrame] = []
    for body_group, group_size in allocations.items():
        group = candidates[candidates["BodyPartGroup"] == body_group].copy()
        group["_LengthRandom"] = group["LengthScore"] + rng.random(len(group)) / 10
        group_size = min(group_size, len(group))
        selected_parts.append(group.nlargest(group_size, "_LengthRandom"))

    selected = pd.concat(selected_parts).sort_values(["NarrativeLength", "_RandomOrder"])
    selected = selected.drop(columns=["_RandomOrder", "_LengthRandom"])
    if len(selected) < sample_size:
        selected_ids = set(selected["ID"])
        remaining = candidates[~candidates["ID"].isin(selected_ids)].copy()
        remaining["_LengthRandom"] = remaining["LengthScore"] + rng.random(len(remaining)) / 10
        fill_count = min(sample_size - len(selected), len(remaining))
        selected = pd.concat(
            [
                selected,
                remaining.nlargest(fill_count, "_LengthRandom"),
            ]
        )
        selected = selected.drop(columns=["_LengthRandom"])
    selected = selected.drop(columns=["_RandomOrder", "_LengthRandom"], errors="ignore")
    return selected.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7374)
    args = parser.parse_args()

    records = load_incidents()
    selected = select_sample(records, args.size, args.seed)

    output_dir = PROJECT_ROOT / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "sample_300.csv"
    selected.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Selected {len(selected)} records: {output_path}")
    print(selected["NarrativeLength"].describe().round(1).to_string())
    print("\nBody part groups:")
    print(selected["BodyPartGroup"].value_counts().to_string())
    print("\nEvent groups:")
    print(selected["EventGroup"].value_counts().to_string())
    print("\nNature groups:")
    print(selected["NatureGroup"].value_counts().to_string())


if __name__ == "__main__":
    main()
