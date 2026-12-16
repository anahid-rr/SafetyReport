"""Run zero-shot and few-shot baseline predictions."""

from datetime import datetime, timezone
from pathlib import Path

from safety_triage.config import Settings
from safety_triage.experiments.baseline.data import (
    FIELD_MAP,
    canonical_label_block,
    labels_by_output_field,
    load_baseline_data,
)
from safety_triage.experiments.baseline.output import create_run_directory, write_run_output
from safety_triage.llm import LLMClient
from safety_triage.llm.prompts import (
    format_examples,
    prompt_text,
    select_few_shot_examples,
)


def build_user_prompt(
    narrative: str,
    labels_by_field: dict[str, list[str]],
    demonstrations: str = "",
) -> str:
    """Combine demonstrations, canonical labels, and a narrative into one user prompt."""
    return "\n\n".join(
        section
        for section in (
            demonstrations,
            canonical_label_block(labels_by_field),
            "Narrative:\n" + narrative,
        )
        if section
    )


def predict_record(
    client: LLMClient,
    record,
    approach: str,
    split: str,
    system_prompt: str,
    user_prompt: str,
    labels_by_field: dict[str, list[str]],
) -> dict[str, object]:
    """Generate and package one prediction with its ground truth and unknown-label check."""
    result = client.complete(system_prompt, user_prompt)
    parsed = result.get("parsed_output") or {}
    if not isinstance(parsed, dict):
        parsed = {}

    return {
        "id": str(record["ID"]),
        "approach": approach,
        "split": split,
        "ground_truth": {field: record[column] for field, column in FIELD_MAP.items()},
        **result,
        "predicted": parsed,
        "unknown_labels": {
            field: value
            for field, value in parsed.items()
            if field in FIELD_MAP
            and value is not None
            and value not in labels_by_field[field]
        },
    }


def run_baseline(
    approach: str,
    limit: int | None = None,
    split: str = "held_out",
    seed: int = 7374,
) -> Path:
    """Execute one baseline approach and save its manifest and predictions."""
    settings = Settings()
    development, records, labels = load_baseline_data(limit, split, seed)
    labels_by_field = labels_by_output_field(labels)

    prompt_file = "few_shot.txt" if approach == "few_shot" else "zero_shot.txt"
    system_prompt = prompt_text(prompt_file)
    examples = select_few_shot_examples(development) if approach == "few_shot" else development.head(0)
    demonstrations = format_examples(examples) if approach == "few_shot" else ""

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_directory = create_run_directory(settings, approach, run_id)
    client = LLMClient(settings)
    rows: list[dict[str, object]] = []

    for _, record in records.iterrows():
        user_prompt = build_user_prompt(
            str(record["FinalNarrative"]),
            labels_by_field,
            demonstrations,
        )
        rows.append(
            predict_record(
                client,
                record,
                approach,
                split,
                system_prompt,
                user_prompt,
                labels_by_field,
            )
        )

    write_run_output(
        run_directory,
        settings,
        approach,
        system_prompt,
        records,
        rows,
        metadata={
            "target_split": split,
            "selection_seed": seed if split == "development" else None,
            "selection_strategy": (
                "seeded_label_coverage" if split == "development" else "first_n"
            ),
            "few_shot_example_ids": examples["ID"].astype(str).tolist(),
        },
    )
    print(f"Saved {len(rows)} {approach} predictions to {run_directory}")
    return run_directory
