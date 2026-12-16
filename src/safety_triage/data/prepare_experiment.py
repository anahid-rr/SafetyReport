import argparse
import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from safety_triage.config import PROJECT_ROOT
from safety_triage.group_labels import (
    OFFICIAL_LABELS,
    GroupMapping,
    legacy_group_body,
    legacy_group_event,
    legacy_group_nature,
    map_body_category,
    map_event_category,
    map_nature_category,
    normalize_source_code,
    normalize_source_title,
)

_DIMENSIONS = (
    ("EventGroup", "EventTitle", "Event", "EventGroup"),
    ("BodyPartGroup", "Part_of_Body_Title", "Part_of_Body", "BodyPartGroup"),
    ("NatureGroup", "NatureTitle", "Nature", "NatureGroup"),
)


def _map_records(records: pd.DataFrame) -> pd.DataFrame:
    grouped = records.copy()
    mappers = {
        "EventGroup": map_event_category,
        "BodyPartGroup": map_body_category,
        "NatureGroup": map_nature_category,
    }
    legacy_mappers = {
        "EventGroup": legacy_group_event,
        "BodyPartGroup": legacy_group_body,
        "NatureGroup": legacy_group_nature,
    }
    for target, title_column, code_column, _ in _DIMENSIONS:
        codes = grouped[code_column] if code_column in grouped else [None] * len(grouped)
        current_labels = (
            grouped[target].tolist()
            if target in grouped
            else [None] * len(grouped)
        )
        mapped_labels = []
        for title, code, current_label in zip(
            grouped[title_column], codes, current_labels
        ):
            mapping = mappers[target](title, code)
            if mapping.requires_review:
                mapped_labels.append(
                    current_label
                    if current_label in OFFICIAL_LABELS[target]
                    else legacy_mappers[target](title)
                )
            else:
                mapped_labels.append(mapping.label)
        grouped[target] = mapped_labels
    return grouped


def _write_grouped_outputs(
    records: pd.DataFrame,
    output_dir: Path,
    output_suffix: str,
    overwrite: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    output_paths = [
        output_dir / f"splits{output_suffix}.csv",
        output_dir / f"development{output_suffix}.csv",
        output_dir / f"held_out{output_suffix}.csv",
        output_dir / f"labels{output_suffix}.json",
    ]
    existing = [path for path in output_paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite versioned grouped outputs: "
            + ", ".join(str(path) for path in existing)
        )
    development = records[records["split"].eq("development")].copy()
    held_out = records[records["split"].eq("held_out")].copy()
    output_dir.mkdir(parents=True, exist_ok=True)
    records.to_csv(output_dir / f"splits{output_suffix}.csv", index=False)
    development.to_csv(output_dir / f"development{output_suffix}.csv", index=False)
    held_out.to_csv(output_dir / f"held_out{output_suffix}.csv", index=False)
    with (output_dir / f"labels{output_suffix}.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(OFFICIAL_LABELS, handle, indent=2, ensure_ascii=True)
    return development, held_out


def prepare_experiment(
    sample_path: Path,
    output_dir: Path,
    development_fraction: float = 0.70,
    random_seed: int = 7374,
    output_suffix: str = "_grouped",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    records = pd.read_csv(sample_path, dtype={"ID": str}, keep_default_na=False)
    required = {
        "ID",
        "FinalNarrative",
        "EventTitle",
        "Part_of_Body_Title",
        "NatureTitle",
    }
    missing = required.difference(records.columns)
    if missing:
        raise ValueError(f"Sample is missing required columns: {sorted(missing)}")

    records = records.copy()
    records["ID"] = records["ID"].astype(str)
    records["NarrativeLength"] = records["FinalNarrative"].fillna("").str.len()
    records = _map_records(records)

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=development_fraction,
        random_state=random_seed,
    )
    development_index, _ = next(splitter.split(records, records["BodyPartGroup"]))

    records["split"] = "held_out"
    records.iloc[development_index, records.columns.get_loc("split")] = "development"

    return _write_grouped_outputs(records, output_dir, output_suffix)


def _audit_rows(
    raw: pd.DataFrame,
    split_records: pd.DataFrame,
    dimension: str,
    title_column: str,
    code_column: str,
    legacy_mapper: Callable[[object], str],
    proposed_mapper: Callable[[object, object], GroupMapping],
) -> pd.DataFrame:
    raw_rows = raw.copy()
    raw_rows["_normalized_code"] = raw_rows[code_column].map(normalize_source_code)
    raw_rows["_normalized_title"] = raw_rows[title_column].map(normalize_source_title)
    raw_rows["_valid_code"] = raw_rows["_normalized_code"].str.fullmatch(r"\d+")
    raw_rows = raw_rows[raw_rows["_valid_code"]]
    raw_counts = raw_rows.groupby(
        ["_normalized_code", "_normalized_title"], dropna=False
    ).size()

    sample_rows = split_records.copy()
    sample_rows["_normalized_code"] = sample_rows[code_column].map(normalize_source_code)
    sample_rows["_normalized_title"] = sample_rows[title_column].map(
        normalize_source_title
    )
    split_counts = (
        sample_rows.groupby(
            ["_normalized_code", "_normalized_title", "split"], dropna=False
        )
        .size()
        .to_dict()
    )

    result = []
    grouped_source = raw_rows.groupby(
        ["_normalized_code", "_normalized_title"], dropna=False, sort=False
    )
    for (code, normalized_title), category_rows in grouped_source:
        title = category_rows[title_column].iloc[0]
        current_label = legacy_mapper(title)
        mapping = proposed_mapper(title, code)
        key = (code, normalized_title)
        dev_count = split_counts.get((*key, "development"), 0)
        held_out_count = split_counts.get((*key, "held_out"), 0)
        decision = (
            "HUMAN REVIEW"
            if mapping.requires_review
            else "CHANGE"
            if current_label != mapping.label
            else "KEEP"
        )
        applied_label = (
            current_label
            if mapping.requires_review and current_label in OFFICIAL_LABELS[dimension]
            else mapping.label
        )
        result.append(
            {
                "Source Code": code,
                "Original Source Category": title,
                "Frequency": int(raw_counts[key]),
                "Development Frequency": int(dev_count),
                "Held-out Frequency": int(held_out_count),
                "Current Label": current_label,
                "Proposed Label": mapping.label,
                "Applied Label": applied_label,
                "Decision": decision,
                "Reason": mapping.reason,
                "Confidence": mapping.confidence,
                "Dimension": dimension,
            }
        )
    return pd.DataFrame(result).sort_values(
        ["Frequency", "Source Code"], ascending=[False, True]
    )


def prepare_grouped_existing_splits(
    split_path: Path,
    raw_path: Path,
    output_dir: Path,
    overwrite: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, list[Path]]:
    """Re-map the existing split without changing its records or membership."""
    split_records = pd.read_csv(
        split_path, dtype={"ID": str}, keep_default_na=False
    )
    required_split_columns = {
        "ID",
        "split",
        "FinalNarrative",
        "EventTitle",
        "Part_of_Body_Title",
        "NatureTitle",
    }
    missing = required_split_columns.difference(split_records.columns)
    if missing:
        raise ValueError(f"Split file is missing required columns: {sorted(missing)}")
    if not set(split_records["split"]).issubset({"development", "held_out"}):
        raise ValueError("Split file contains an unknown split name.")

    raw_columns = [
        "ID",
        "FinalNarrative",
        "Event",
        "EventTitle",
        "Part_of_Body",
        "Part_of_Body_Title",
        "Nature",
        "NatureTitle",
    ]
    raw = pd.read_csv(
        raw_path,
        usecols=raw_columns,
        dtype={"ID": str},
        keep_default_na=False,
        encoding="utf-8-sig",
        low_memory=False,
    )
    if raw["ID"].duplicated().any():
        raise ValueError("Raw source file contains duplicate incident IDs.")
    source_by_id = raw.set_index("ID")
    missing_ids = sorted(set(split_records["ID"]) - set(source_by_id.index))
    if missing_ids:
        raise ValueError(f"Raw source data is missing split IDs: {missing_ids[:10]}")

    records = split_records.copy()
    source_fields = {
        "Event": "EventTitle",
        "Part_of_Body": "Part_of_Body_Title",
        "Nature": "NatureTitle",
    }
    for code_column, title_column in source_fields.items():
        records[code_column] = records["ID"].map(source_by_id[code_column])
        raw_titles = records["ID"].map(source_by_id[title_column])
        mismatched_titles = [
            incident_id
            for incident_id, split_title, raw_title in zip(
                records["ID"], records[title_column], raw_titles
            )
            if normalize_source_title(split_title) != normalize_source_title(raw_title)
        ]
        if mismatched_titles:
            raise ValueError(
                f"Source titles disagree between split and raw data for "
                f"{title_column}; IDs: {mismatched_titles[:10]}"
            )
        invalid_codes = records[code_column].map(normalize_source_code).eq("")
        if invalid_codes.any():
            invalid_ids = records.loc[invalid_codes, "ID"].tolist()
            raise ValueError(
                f"Raw source codes are invalid for split IDs: {invalid_ids[:10]}"
            )

    mapping_inputs = (
        ("EventGroup", "EventTitle", "Event", map_event_category),
        ("BodyPartGroup", "Part_of_Body_Title", "Part_of_Body", map_body_category),
        ("NatureGroup", "NatureTitle", "Nature", map_nature_category),
    )
    review_rows = []
    for target, title_column, code_column, mapper in mapping_inputs:
        current_labels = records[target].tolist()
        mappings = [
            mapper(title, code)
            for title, code in zip(records[title_column], records[code_column])
        ]
        applied_labels = [
            current_label
            if mapping.requires_review and current_label in OFFICIAL_LABELS[target]
            else mapping.label
            for current_label, mapping in zip(current_labels, mappings)
        ]
        records[target] = applied_labels
        for (_, record), current_label, mapping in zip(
            records.iterrows(), current_labels, mappings
        ):
            if mapping.requires_review:
                review_rows.append(
                    {
                        "ID": record["ID"],
                        "Split": record["split"],
                        "Dimension": target,
                        "Source Code": normalize_source_code(record[code_column]),
                        "Original Source Category": record[title_column],
                        "Current Label": current_label,
                        "Applied Label": (
                            current_label
                            if current_label in OFFICIAL_LABELS[target]
                            else mapping.label
                        ),
                        "Narrative": record["FinalNarrative"],
                        "Proposed Label": mapping.label,
                        "Reason": mapping.reason,
                        "Confidence": mapping.confidence,
                    }
                )
    for target, _, _, _ in mapping_inputs:
        invalid_labels = set(records[target]) - set(OFFICIAL_LABELS[target])
        if invalid_labels:
            raise ValueError(f"Noncanonical labels produced for {target}: {invalid_labels}")

    audit_paths = []
    audit_settings = (
        (
            "event_group_mapping_audit.csv",
            "EventGroup",
            "EventTitle",
            "Event",
            legacy_group_event,
            map_event_category,
        ),
        (
            "body_part_group_mapping_audit.csv",
            "BodyPartGroup",
            "Part_of_Body_Title",
            "Part_of_Body",
            legacy_group_body,
            map_body_category,
        ),
        (
            "nature_group_mapping_audit.csv",
            "NatureGroup",
            "NatureTitle",
            "Nature",
            legacy_group_nature,
            map_nature_category,
        ),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_names = [
        "splits_grouped.csv",
        "development_grouped.csv",
        "held_out_grouped.csv",
        "labels_grouped.json",
        "event_group_mapping_audit.csv",
        "body_part_group_mapping_audit.csv",
        "nature_group_mapping_audit.csv",
        "group_mapping_review.csv",
    ]
    existing_outputs = [
        output_dir / name for name in output_names if (output_dir / name).exists()
    ]
    if existing_outputs and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite versioned grouped outputs: "
            + ", ".join(str(path) for path in existing_outputs)
        )

    for (
        filename,
        dimension,
        title_column,
        code_column,
        old_mapper,
        new_mapper,
    ) in audit_settings:
        audit = _audit_rows(
            raw,
            records,
            dimension,
            title_column,
            code_column,
            old_mapper,
            new_mapper,
        )
        path = output_dir / filename
        audit.to_csv(path, index=False)
        audit_paths.append(path)

    for code_column, title_column in source_fields.items():
        invalid_codes = ~raw[code_column].map(normalize_source_code).str.fullmatch(r"\d+")
        for _, record in raw.loc[invalid_codes].iterrows():
            review_rows.append(
                {
                    "ID": record["ID"],
                    "Split": "",
                    "Dimension": f"Source data: {code_column}",
                    "Source Code": record[code_column],
                    "Original Source Category": record[title_column],
                    "Current Label": "",
                    "Narrative": record["FinalNarrative"]
                    if "FinalNarrative" in raw.columns
                    else "",
                    "Proposed Label": "",
                    "Reason": "The raw category code/title fields are malformed or shifted; do not map automatically.",
                    "Confidence": "Low",
                }
            )
    review_path = output_dir / "group_mapping_review.csv"
    pd.DataFrame(review_rows).to_csv(review_path, index=False)
    audit_paths.append(review_path)

    development, held_out = _write_grouped_outputs(
        records, output_dir, "_grouped", overwrite=overwrite
    )
    return development, held_out, audit_paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sample",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "sample_300.csv",
    )
    parser.add_argument(
        "--existing-splits",
        action="store_true",
        help="Re-map the existing split without changing its membership.",
    )
    parser.add_argument(
        "--overwrite-grouped",
        action="store_true",
        help="Replace previously generated grouped files and audit reports.",
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "SIRDataDownload.csv",
    )
    args = parser.parse_args()
    output_dir = PROJECT_ROOT / "data" / "processed"
    if args.existing_splits:
        development, held_out, audit_paths = prepare_grouped_existing_splits(
            output_dir / "splits.csv",
            args.raw,
            output_dir,
            overwrite=args.overwrite_grouped,
        )
        print("Mapping audits:", ", ".join(path.name for path in audit_paths))
    else:
        if args.overwrite_grouped:
            parser.error("--overwrite-grouped requires --existing-splits")
        development, held_out = prepare_experiment(args.sample, output_dir)
    print(
        f"Development: {len(development)}; held out: {len(held_out)}; "
        f"total: {len(development) + len(held_out)}"
    )


if __name__ == "__main__":
    main()
