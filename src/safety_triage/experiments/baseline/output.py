"""Create run directories and persist baseline experiment results."""

import hashlib
import json
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import pandas as pd

from safety_triage.config import PROJECT_ROOT, Settings


def settings_config_path(settings: Settings, approach: str, run_id: str) -> Path:
    """Build the output directory for a baseline run."""
    return (
        Path("outputs/runs")
        / settings.openai_model.replace("/", "_")
        / f"{approach}_{run_id}"
    )


def create_run_directory(settings: Settings, approach: str, run_id: str) -> Path:
    """Create the unique run directory below the project output folder."""
    run_directory = PROJECT_ROOT / settings_config_path(settings, approach, run_id)
    run_directory.mkdir(parents=True, exist_ok=False)
    return run_directory


def write_run_output(
    run_directory: Path,
    settings: Settings,
    approach: str,
    system_prompt: str,
    records: pd.DataFrame,
    rows: list[dict[str, object]],
    metadata: dict[str, object] | None = None,
) -> None:
    """Write the run manifest and predictions as JSON files."""
    manifest = {
        "approach": approach,
        "model": settings.openai_model,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "prompt_sha256": hashlib.sha256(system_prompt.encode("utf-8")).hexdigest(),
        "sample_sha256": hashlib.sha256(records.to_csv(index=False).encode("utf-8")).hexdigest(),
        "record_count": len(rows),
    }
    if metadata:
        manifest.update(metadata)
    with (run_directory / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    with (run_directory / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")

    with (run_directory / "predictions.pretty.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, ensure_ascii=True)

    summary_rows: list[dict[str, object]] = []
    for row in rows:
        ground_truth = row.get("ground_truth", {})
        predicted = row.get("predicted", {})
        ground_truth = ground_truth if isinstance(ground_truth, dict) else {}
        predicted = predicted if isinstance(predicted, dict) else {}
        evidence = predicted.get("evidence", {})
        evidence = evidence if isinstance(evidence, dict) else {}

        def evidence_text(field: str) -> str:
            snippets = evidence.get(field, [])
            if not isinstance(snippets, list):
                return ""
            return " | ".join(str(snippet) for snippet in snippets if snippet is not None)

        summary_rows.append(
            {
                "id": row["id"],
                "status": row["status"],
                "ground_event": ground_truth.get("event_title"),
                "predicted_event": predicted.get("event_title"),
                "ground_body_part": ground_truth.get("part_of_body_title"),
                "predicted_body_part": predicted.get("part_of_body_title"),
                "ground_nature": ground_truth.get("nature_title"),
                "predicted_nature": predicted.get("nature_title"),
                "event_evidence": evidence_text("event_title"),
                "body_part_evidence": evidence_text("part_of_body_title"),
                "nature_evidence": evidence_text("nature_title"),
                "latency_seconds": row.get("latency_seconds"),
            }
        )
    def result_cell(ground_value: object, predicted_value: object) -> str:
        if predicted_value is None:
            return "<td>—</td>"
        css_class = "match" if ground_value == predicted_value else "mismatch"
        return f'<td class="{css_class}">{escape(str(predicted_value))}</td>'

    report_rows = "\n".join(
        "<tr>"
        f"<td>{escape(str(row['id']))}</td>"
        f"<td>{escape(str(row['status']))}</td>"
        f"<td>{escape(str(row['ground_event']))}</td>"
        f"{result_cell(row['ground_event'], row['predicted_event'])}"
        f"<td>{escape(str(row['ground_body_part']))}</td>"
        f"{result_cell(row['ground_body_part'], row['predicted_body_part'])}"
        f"<td>{escape(str(row['ground_nature']))}</td>"
        f"{result_cell(row['ground_nature'], row['predicted_nature'])}"
        f"<td>{escape(str(row['event_evidence']))}</td>"
        f"<td>{escape(str(row['body_part_evidence']))}</td>"
        f"<td>{escape(str(row['nature_evidence']))}</td>"
        f"<td>{escape(str(row['latency_seconds']))}</td>"
        "</tr>"
        for row in summary_rows
    )
    report = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(approach)} baseline results</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; color: #202124; }}
    h1 {{ margin-bottom: 4px; }}
    .meta {{ color: #5f6368; margin-bottom: 20px; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ border-collapse: collapse; width: 100%; min-width: 1500px; }}
    th {{ background: #f1f3f4; position: sticky; top: 0; }}
    th, td {{ border: 1px solid #dadce0; padding: 8px; text-align: left; vertical-align: top; }}
    tbody tr:nth-child(even) {{ background: #fafafa; }}
    td.match {{ background: #d1e7dd; }}
    td.mismatch {{ background: #f8d7da; }}
  </style>
</head>
<body>
  <h1>{escape(approach.replace('_', '-').title())} Baseline Results</h1>
  <div class="meta">{escape(settings.openai_model)} | {len(rows)} records</div>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>ID</th><th>Status</th>
          <th>Ground Event</th><th>Predicted Event</th>
          <th>Ground Body Part</th><th>Predicted Body Part</th>
          <th>Ground Nature</th><th>Predicted Nature</th>
          <th>Event Evidence</th><th>Body Part Evidence</th><th>Nature Evidence</th>
          <th>Latency (seconds)</th>
        </tr>
      </thead>
      <tbody>
{report_rows}
      </tbody>
    </table>
  </div>
</body>
</html>
"""
    (run_directory / "predictions_report.html").write_text(report, encoding="utf-8")
