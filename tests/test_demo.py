import json
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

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


def test_live_follow_up_reruns_with_answers_and_precedes_report():
    initial_result = {
        "extraction": {
            "event_title": "Overexertion",
            "part_of_body_title": "Back",
            "nature_title": "Strain",
        },
        "validation": {
            "field_findings": [
                {
                    "field": "nature_title",
                    "status": "ambiguous",
                    "explanation": "Please clarify the injury nature.",
                    "evidence": [],
                }
            ]
        },
        "follow_up_questions": [
            {"field": "nature_title", "question": "What was the injury?"}
        ],
        "stages": {},
        "status": "ok",
    }
    rerun_result = {
        **initial_result,
        "validation": {"field_findings": []},
        "follow_up_questions": [],
    }

    with patch(
        "demo.live_runner.run_live_analysis",
        return_value=rerun_result,
    ) as run_analysis:
        app = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "demo" / "app.py"),
            default_timeout=20,
        ).run()
        app.session_state["live_result"] = initial_result
        app.session_state["live_original_narrative"] = "Employee was hurt at work."
        app.session_state["live_report_key"] = "follow-up-test"
        app.session_state["live_answers"] = {}
        app.sidebar.radio[0].set_value("LIVE EXECUTION")
        app.run()

        before_submit = "\n".join(
            str(getattr(element, "value", "")) for element in app.main
        )
        assert before_submit.index("Answer clarification questions") < before_submit.index(
            "Safety Incident Report"
        )

        app.text_input(key="live_answer_nature_title").set_value("Muscle strain")
        app.form_submit_button[1].click().run()

    run_analysis.assert_called_once_with(
        "Employee was hurt at work.",
        {"nature_title": "Muscle strain"},
    )
    after_submit = "\n".join(
        str(getattr(element, "value", "")) for element in app.main
    )
    assert "Updated narrative sent to agents" in after_submit
    assert "nature_title: Muscle strain" in after_submit
    assert not app.exception
