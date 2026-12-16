import json
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import ValidationError

from safety_triage.evaluation.evaluate_agents import evaluate_agent_run
from safety_triage.experiments.agents import runner as agent_runner
from safety_triage.experiments.agents.runner import (
    AgentPipeline,
    format_agent_examples,
    select_agent_examples,
)
from safety_triage.models.agent_outputs import (
    AgentExtractionOutput,
    ClarifierOutput,
    FieldFinding,
    ValidatorOutput,
)


class QueuedClient:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def complete(
        self,
        system_prompt,
        user_prompt,
        model=None,
        temperature=0,
        response_model=None,
        schema_name="",
    ):
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "response_model": response_model,
                "schema_name": schema_name,
            }
        )
        output = next(self.outputs)
        if output.get("status") == "error":
            return output
        return {"status": "ok", "parsed_output": output}


def _extraction(nature="Sprain"):
    return AgentExtractionOutput(
        event_title="Fall",
        part_of_body_title="Back",
        nature_title=nature,
    ).model_dump(mode="json")


def _validation(nature_status="supported"):
    findings = [
        FieldFinding(
            field="event_title",
            status="supported",
            explanation="The narrative says the worker slipped.",
            evidence=["slipped"],
        ),
        FieldFinding(
            field="part_of_body_title",
            status="supported",
            explanation="The narrative identifies the back.",
            evidence=["hurt his back"],
        ),
        FieldFinding(
            field="nature_title",
            status=nature_status,
            explanation="The narrative describes a sprain."
            if nature_status == "supported"
            else "The injury nature is not stated.",
            evidence=["sprained"] if nature_status == "supported" else [],
        ),
    ]
    return ValidatorOutput(
        schema_valid=True,
        schema_errors=[],
        field_findings=findings,
    ).model_dump(mode="json")


def test_pipeline_runs_all_stages_and_targets_only_unresolved_fields():
    client = QueuedClient(
        [
            _extraction(nature=None),
            _validation(nature_status="missing"),
            ClarifierOutput(
                questions=[
                    {
                        "field": "nature_title",
                        "question": "What injury did the worker sustain?",
                    }
                ]
            ).model_dump(mode="json"),
        ]
    )
    labels = {
        "event_title": ["Fall", "Struck"],
        "part_of_body_title": ["Back"],
        "nature_title": ["Sprain"],
    }

    result = AgentPipeline(client).run_record("Worker slipped and sprained his back.", labels)

    assert result["status"] == "ok"
    assert result["extraction"]["nature_title"] is None
    assert "cause" not in result["extraction"]
    assert result["follow_up_questions"] == [
        {"field": "nature_title", "question": "What injury did the worker sustain?"}
    ]
    assert [call["schema_name"] for call in client.calls] == [
        "agent_extraction",
        "incident_validation",
        "incident_clarification",
    ]
    assert client.calls[1]["response_model"].__name__ == "ValidatorOutput"
    assert "Worker slipped and sprained his back." in client.calls[1]["user_prompt"]
    assert json.dumps(_extraction(nature=None), indent=2, ensure_ascii=True) in client.calls[1]["user_prompt"]
    assert "cause" not in client.calls[0]["system_prompt"].lower()
    assert "cause" not in client.calls[1]["system_prompt"].lower()
    assert "project's grouped-label rules" in client.calls[0]["system_prompt"]
    assert "project's grouped-label conventions" in client.calls[1]["system_prompt"]
    assert '"Struck"' in client.calls[0]["user_prompt"]
    assert "cause" not in client.calls[2]["user_prompt"].lower()


def test_extract_only_runs_only_the_extractor():
    client = QueuedClient([_extraction()])
    labels = {
        "event_title": ["Fall", "Struck"],
        "part_of_body_title": ["Back"],
        "nature_title": ["Sprain"],
    }

    result = AgentPipeline(client).run_record(
        "Worker slipped and sprained his back.",
        labels,
        extract_only=True,
    )

    assert result["status"] == "ok"
    assert result["extraction"] == _extraction()
    assert list(result["stages"]) == ["extractor"]
    assert len(client.calls) == 1


def test_few_shot_examples_are_sent_only_to_extractor():
    example_prompt = format_agent_examples(
        pd.DataFrame(
            [
                {
                    "FinalNarrative": "Worker slipped and sprained a back.",
                    "EventGroup": "Fall",
                    "BodyPartGroup": "Back",
                    "NatureGroup": "Sprain",
                }
            ]
        )
    )
    client = QueuedClient(
        [
            _extraction(),
            _validation(),
            ClarifierOutput(questions=[]).model_dump(mode="json"),
        ]
    )
    pipeline = AgentPipeline(client, extractor_examples=example_prompt)

    pipeline.run_record("Worker slipped and sprained his back.", {
        "event_title": ["Fall", "Struck"],
        "part_of_body_title": ["Back"],
        "nature_title": ["Sprain"],
    })

    assert "Worker slipped and sprained a back." in client.calls[0]["user_prompt"]
    assert "labels only for event, body part, and injury nature" in client.calls[0]["user_prompt"]
    assert example_prompt not in client.calls[1]["user_prompt"]
    assert example_prompt not in client.calls[2]["user_prompt"]


def test_agent_few_shot_selection_prioritizes_grouping_boundary_examples():
    development = pd.DataFrame(
        [
            {
                "ID": "struck-trapped",
                "FinalNarrative": "An object struck and trapped the worker.",
                "EventTitle": "Struck by falling object",
                "Part_of_Body_Title": "Chest",
                "NatureTitle": "Fractures",
                "EventGroup": "Struck",
                "BodyPartGroup": "Other / Multiple / Trunk",
                "NatureGroup": "Fracture",
            },
            {
                "ID": "fall-struck",
                "FinalNarrative": "The worker fell and struck the floor.",
                "EventTitle": "Fall on same level",
                "Part_of_Body_Title": "Head",
                "NatureTitle": "Fractures",
                "EventGroup": "Fall",
                "BodyPartGroup": "Head / Face",
                "NatureGroup": "Fracture",
            },
            {
                "ID": "head-trunk",
                "FinalNarrative": "The worker fractured the face and a rib.",
                "EventTitle": "Fall to lower level",
                "Part_of_Body_Title": "Head and trunk",
                "NatureTitle": "Fractures",
                "EventGroup": "Fall",
                "BodyPartGroup": "Head / Face",
                "NatureGroup": "Fracture",
            },
            {
                "ID": "jaw-chin",
                "FinalNarrative": "The worker punctured the lower jaw.",
                "EventTitle": "Fall on same level",
                "Part_of_Body_Title": "Jaw, chin",
                "NatureTitle": "Punctures",
                "EventGroup": "Fall",
                "BodyPartGroup": "Other / Multiple / Trunk",
                "NatureGroup": "Cut / Laceration / Puncture",
            },
            {
                "ID": "mixed-fracture",
                "FinalNarrative": "The worker fractured an arm and suffered abrasions.",
                "EventTitle": "Struck by equipment",
                "Part_of_Body_Title": "Arm",
                "NatureTitle": "Fractures and surface, flesh wounds",
                "EventGroup": "Struck",
                "BodyPartGroup": "Arm",
                "NatureGroup": "Fracture",
            },
        ]
    )

    selected = select_agent_examples(development, count=5)

    assert set(selected["ID"]) == {
        "struck-trapped",
        "fall-struck",
        "head-trunk",
        "jaw-chin",
        "mixed-fracture",
    }


def test_agent_runner_uses_requested_split_for_targets_and_outputs(tmp_path, monkeypatch):
    requested = {}
    development = pd.DataFrame(columns=["ID"])
    records = pd.DataFrame(
        [
            {
                "ID": "dev-1",
                "FinalNarrative": "Worker slipped and sprained his back.",
                "EventGroup": "Fall",
                "BodyPartGroup": "Back",
                "NatureGroup": "Sprain",
            }
        ]
    )
    labels = {"EventGroup": ["Fall"], "BodyPartGroup": ["Back"], "NatureGroup": ["Sprain"]}

    def fake_load_baseline_data(limit, split):
        requested.update(limit=limit, split=split)
        return development, records, labels

    class FakePipeline:
        extractor_prompt = "extractor"
        validator_prompt = "validator"
        clarifier_prompt = "clarifier"

        def __init__(self, client, extractor_examples=""):
            pass

        def run_record(self, narrative, labels_by_field, extract_only=False):
            requested["extract_only"] = extract_only
            return {
                "status": "ok",
                "extraction": {
                    "event_title": "Fall",
                    "part_of_body_title": "Back",
                    "nature_title": "Sprain",
                },
                "stages": {"extractor": {"status": "ok"}},
            }

    monkeypatch.setattr(
        agent_runner, "Settings", lambda: SimpleNamespace(openai_model="test-model")
    )
    monkeypatch.setattr(
        agent_runner, "LLMClient", lambda settings, **kwargs: object()
    )
    monkeypatch.setattr(agent_runner, "AgentPipeline", FakePipeline)
    monkeypatch.setattr(agent_runner, "load_baseline_data", fake_load_baseline_data)
    monkeypatch.setattr(agent_runner, "create_run_directory", lambda *args: tmp_path)

    agent_runner.run_agents(limit=1, split="development", extract_only=True)

    assert requested == {
        "limit": 1,
        "split": "development",
        "extract_only": True,
    }
    row = json.loads((tmp_path / "predictions.jsonl").read_text(encoding="utf-8"))
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert row["split"] == "development"
    assert manifest["split"] == "development"
    assert manifest["extract_only"] is True
    assert manifest["approach"] == "extractor"


def test_pipeline_rejects_questions_for_supported_fields():
    client = QueuedClient(
        [
            _extraction(),
            _validation(),
            ClarifierOutput(
                questions=[
                    {"field": "event_title", "question": "What happened?"},
                ]
            ).model_dump(mode="json"),
        ]
    )
    labels = {
        "event_title": ["Fall"],
        "part_of_body_title": ["Back"],
        "nature_title": ["Sprain"],
    }

    result = AgentPipeline(client).run_record("Worker slipped.", labels)

    assert result["status"] == "error"
    assert result["follow_up_questions"] == []
    assert any("supported fields" in error for error in result["errors"])


def test_pipeline_returns_no_question_when_all_fields_are_supported():
    client = QueuedClient(
        [
            _extraction(),
            _validation(),
            ClarifierOutput(questions=[]).model_dump(mode="json"),
        ]
    )
    labels = {
        "event_title": ["Fall"],
        "part_of_body_title": ["Back"],
        "nature_title": ["Sprain"],
    }

    result = AgentPipeline(client).run_record(
        "Worker slipped on loose flooring, spraining his back.", labels
    )

    assert result["status"] == "ok"
    assert result["follow_up_questions"] == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("cause", "loose flooring"),
        ("evidence", {"event_title": ["slipped"]}),
    ],
)
def test_extraction_schema_rejects_non_target_fields(field, value):
    extraction = _extraction()
    extraction[field] = value

    with pytest.raises(ValidationError):
        AgentExtractionOutput.model_validate(extraction)


def test_clarifier_schema_rejects_cause_question():
    with pytest.raises(ValidationError):
        ClarifierOutput.model_validate(
            {"questions": [{"field": "cause", "question": "What caused the incident?"}]}
        )


def test_pipeline_stops_when_extractor_fails():
    client = QueuedClient([{"status": "error", "error": "API unavailable"}])
    labels = {"event_title": [], "part_of_body_title": [], "nature_title": []}

    result = AgentPipeline(client).run_record("A worker was injured.", labels)

    assert result["status"] == "error"
    assert len(client.calls) == 1
    assert result["stages"]["extractor"]["status"] == "error"


def test_agent_evaluation_reports_validation_and_question_metrics(tmp_path):
    row = {
        "status": "ok",
        "agent_status": "error",
        "stages": {"clarifier": {"status": "error"}},
        "validation": {
            "schema_valid": False,
            "field_findings": [
                {"field": "nature_title", "status": "ambiguous"},
            ],
        },
        "follow_up_questions": [{"field": "nature_title", "question": "What was injured?"}],
    }
    (tmp_path / "predictions.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    metrics = evaluate_agent_run(tmp_path)

    assert metrics["pipeline_error_count"] == 1
    assert metrics["extraction_error_count"] == 0
    assert metrics["stage_error_counts"] == {"clarifier": 1}
    assert metrics["validator_schema_invalid_count"] == 1
    assert metrics["follow_up_question_counts"] == {"nature_title": 1}
