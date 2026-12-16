import json

import pytest

from demo.live_runner import add_clarification_details
from demo.replay_engine import (
    advance_stage,
    next_scenario_index,
    should_advance_scenario,
)
from demo.trace_loader import EXPECTED_STAGES, load_traces


def test_loads_recorded_scenarios_with_existing_pipeline_stages():
    traces = load_traces()

    assert len(traces["scenarios"]) >= 2
    for scenario in traces["scenarios"]:
        assert tuple(stage["name"] for stage in scenario["stages"]) == EXPECTED_STAGES
        assert scenario["extraction"]
        assert scenario["validation"]["field_findings"]


def test_trace_loader_rejects_scenarios_with_missing_pipeline_stages(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text(
        json.dumps(
            {
                "scenarios": [
                    {
                        "scenario_id": "broken",
                        "narrative": "An incident occurred.",
                        "stages": [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="extractor, validator, and clarifier"):
        load_traces(path)


def test_replay_progression_stops_at_end_and_wraps_scenarios():
    assert advance_stage(0, 3) == 1
    assert advance_stage(2, 3) == 3
    assert advance_stage(3, 3) == 3
    assert next_scenario_index(1, 2) == 0


def test_replay_advances_after_completed_report_hold_period():
    assert not should_advance_scenario(2, 3, 10.0, 20.0, 5)
    assert not should_advance_scenario(3, 3, None, 20.0, 5)
    assert should_advance_scenario(3, 3, 10.0, 15.0, 5)


def test_clarification_answers_are_added_only_as_supplemental_details():
    narrative = "Employee strained their back."
    assert add_clarification_details(narrative, {}) == narrative
    assert add_clarification_details(narrative, {"nature_title": "Muscle strain"}).endswith(
        "nature_title: Muscle strain"
    )
