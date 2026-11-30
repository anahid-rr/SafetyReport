import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

FIELD_MAP = {
    "event_title": "event_title",
    "part_of_body_title": "part_of_body_title",
    "nature_title": "nature_title",
}


def load_predictions(run_directory: Path) -> pd.DataFrame:
    rows = []
    with (run_directory / "predictions.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
    return pd.DataFrame(rows)


def evaluate_run(run_directory: Path) -> dict[str, object]:
    predictions = load_predictions(run_directory)
    metrics: dict[str, object] = {
        "record_count": len(predictions),
        "invalid_output_count": int((predictions["status"] != "ok").sum()),
        "fields": {},
    }

    for field, column in FIELD_MAP.items():
        valid = predictions[(predictions["status"] == "ok") & predictions["predicted"].notna()]
        actual = [row[column] for row in valid["ground_truth"]]
        predicted = [
            row.get(field) if isinstance(row, dict) else None for row in valid["predicted"]
        ]
        unknown = sum(value not in set(actual) for value in predicted if value is not None)
        null_count = sum(value is None for value in predicted)
        scored = [
            (actual_value, predicted_value)
            for actual_value, predicted_value in zip(actual, predicted)
            if predicted_value is not None
        ]
        actual_scored = [actual_value for actual_value, _ in scored]
        predicted_scored = [predicted_value for _, predicted_value in scored]

        metrics["fields"][field] = {
            "accuracy": accuracy_score(actual_scored, predicted_scored),
            "macro_f1": f1_score(
                actual_scored,
                predicted_scored,
                labels=list(dict.fromkeys(actual_scored)),
                average="macro",
            ),
            "weighted_f1": f1_score(
                actual_scored, predicted_scored, average="weighted", zero_division=0
            ),
            "unknown_label_count": unknown,
            "null_count": null_count,
            "valid_output_count": len(valid),
        }

    exact_valid = predictions[
        (predictions["status"] == "ok")
        & predictions["predicted"].map(
            lambda value: isinstance(value, dict) and all(field in value for field in FIELD_MAP)
        )
    ]
    exact_matches = sum(
        all(row[column] == row_pred[field] for field, column in FIELD_MAP.items())
        for row, row_pred in zip(exact_valid["ground_truth"], exact_valid["predicted"])
    )
    metrics["exact_match_count"] = exact_matches
    metrics["exact_match_rate"] = exact_matches / len(exact_valid) if len(exact_valid) else 0
    return metrics


def bootstrap_metric(
    predictions: pd.DataFrame,
    field: str,
    iterations: int = 1000,
    seed: int = 7374,
) -> tuple[float, float]:
    valid = predictions[(predictions["status"] == "ok") & predictions["predicted"].notna()]
    rng = np.random.default_rng(seed)
    scores = []
    values = valid.to_dict("records")
    column = FIELD_MAP[field]
    for _ in range(iterations):
        sample = [values[index] for index in rng.integers(0, len(values), len(values))]
        actual = [row["ground_truth"][column] for row in sample]
        predicted = [row["predicted"].get(field) for row in sample]
        scored = [
            (actual_value, predicted_value)
            for actual_value, predicted_value in zip(actual, predicted)
            if predicted_value is not None
        ]
        scores.append(
            f1_score(
                [actual_value for actual_value, _ in scored],
                [predicted_value for _, predicted_value in scored],
                average="macro",
                zero_division=0,
            )
        )
    return tuple(float(value) for value in np.quantile(scores, [0.025, 0.975]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    run_directory = args.run_directory.resolve()

    metrics = evaluate_run(run_directory)
    predictions = load_predictions(run_directory)
    metrics["bootstrap_macro_f1_95_percent"] = {
        field: list(bootstrap_metric(predictions, field)) for field in FIELD_MAP
    }
    report_path = run_directory / "evaluation.json"
    report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved evaluation to {report_path}")


if __name__ == "__main__":
    main()
