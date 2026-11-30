"""Summarize validator and clarifier outcomes from an agent run."""

import argparse
import json
from collections import Counter
from pathlib import Path


def evaluate_agent_run(run_directory: Path) -> dict[str, object]:
    rows = []
    with (run_directory / "predictions.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]

    findings: Counter[str] = Counter()
    question_counts: Counter[str] = Counter()
    stage_errors: Counter[str] = Counter()
    schema_invalid_count = 0
    for row in rows:
        for stage_name, stage in row.get("stages", {}).items():
            if stage.get("status") != "ok":
                stage_errors[stage_name] += 1
        validation = row.get("validation") or {}
        if validation and not validation.get("schema_valid", False):
            schema_invalid_count += 1
        for finding in validation.get("field_findings", []):
            findings[f"{finding['field']}:{finding['status']}"] += 1
        for question in row.get("follow_up_questions", []):
            question_counts[question["field"]] += 1

    return {
        "record_count": len(rows),
        "pipeline_error_count": sum(
            row.get("agent_status", row.get("status")) != "ok" for row in rows
        ),
        "extraction_error_count": sum(row.get("status") != "ok" for row in rows),
        "stage_error_counts": dict(stage_errors),
        "validator_schema_invalid_count": schema_invalid_count,
        "validator_field_status_counts": dict(findings),
        "follow_up_question_counts": dict(question_counts),
        "question_quality_assessment": (
            "Review the saved questions against the original narratives; automatic counts "
            "do not establish relevance or completeness."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    run_directory = args.run_directory.resolve()
    metrics = evaluate_agent_run(run_directory)
    report_path = run_directory / "agent_evaluation.json"
    report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved agent evaluation to {report_path}")


if __name__ == "__main__":
    main()
