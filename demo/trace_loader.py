"""Load and validate the prerecorded showcase traces."""

import json
from pathlib import Path
from typing import Any

TRACE_PATH = Path(__file__).resolve().parent / "traces" / "showcase.json"
COMPARISON_PATH = Path(__file__).resolve().parent / "traces" / "comparison.json"
EXPECTED_STAGES = ("extractor", "validator", "clarifier")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Unable to load demo data from {path}: {error}") from error


def load_traces(path: Path = TRACE_PATH) -> dict[str, Any]:
    """Return prerecorded scenarios after checking their required shape."""
    data = _read_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("scenarios"), list):
        raise TypeError("Demo traces must contain a scenarios list.")
    if not data["scenarios"]:
        raise ValueError("Demo traces contain no scenarios.")

    scenario_ids: set[str] = set()
    for scenario in data["scenarios"]:
        if not isinstance(scenario, dict):
            raise TypeError("Each demo scenario must be an object.")
        scenario_id = scenario.get("scenario_id")
        if not isinstance(scenario_id, str):
            raise TypeError(f"Scenario {scenario_id!r} must have a string scenario_id.")
        if not scenario_id:
            raise ValueError("Each demo scenario must have a scenario_id.")
        if scenario_id in scenario_ids:
            raise ValueError(f"Duplicate demo scenario ID: {scenario_id}")
        scenario_ids.add(scenario_id)
        if not isinstance(scenario.get("narrative"), str) or not scenario["narrative"].strip():
            raise ValueError(f"Scenario {scenario_id} is missing its incident narrative.")
        stages = scenario.get("stages")
        if not isinstance(stages, list) or any(
            not isinstance(stage, dict) for stage in stages
        ):
            raise TypeError(f"Scenario {scenario_id} stages must be objects in a list.")
        if tuple(stage.get("name") for stage in stages) != EXPECTED_STAGES:
            raise ValueError(
                f"Scenario {scenario_id} must have extractor, validator, and clarifier stages."
            )
        for stage in stages:
            if not isinstance(stage.get("output"), dict):
                raise TypeError(f"Scenario {scenario_id} has a stage without an output object.")
        if not isinstance(scenario.get("extraction"), dict):
            raise TypeError(f"Scenario {scenario_id} is missing extracted fields.")
        if not isinstance(scenario.get("validation"), dict):
            raise TypeError(f"Scenario {scenario_id} is missing validation findings.")
        if not isinstance(scenario.get("follow_up_questions"), list):
            raise TypeError(f"Scenario {scenario_id} is missing follow-up questions.")
    return data


def load_comparison(path: Path = COMPARISON_PATH) -> dict[str, Any]:
    """Return saved comparison metrics after checking their shared test sample."""
    data = _read_json(path)
    if not isinstance(data, dict):
        raise TypeError("Comparison data must be an object.")
    approaches = data.get("approaches")
    if not isinstance(approaches, list) or len(approaches) < 2:
        raise ValueError("Comparison data must include at least two approaches.")
    if any(not isinstance(item, dict) for item in approaches):
        raise ValueError("Each comparison approach must be an object.")
    sample_hashes = {item.get("sample_sha256") for item in approaches}
    if len(sample_hashes) != 1 or None in sample_hashes:
        raise ValueError("Comparison metrics must use the same recorded test sample.")
    for item in approaches:
        if not isinstance(item.get("metrics"), dict):
            raise TypeError("Each comparison approach must include saved metrics.")
    return data
