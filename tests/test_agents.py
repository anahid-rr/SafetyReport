import json

from safety_triage.evaluation.evaluate_agents import evaluate_agent_run
from safety_triage.experiments.agents.runner import AgentPipeline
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


def _extraction(nature="Sprain", cause=None):
    return AgentExtractionOutput(
        event_title="Fall",
        part_of_body_title="Back",
        nature_title=nature,
        cause=cause,
        evidence={
            "event_title": ["slipped"],
            "part_of_body_title": ["hurt his back"],
            "nature_title": ["sprained"],
            "cause": ["loose flooring"] if cause else [],
        },
    ).model_dump(mode="json")


def _validation(nature_status="supported", cause_status="missing"):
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
        FieldFinding(
            field="cause",
            status=cause_status,
            explanation=(
                "The narrative names loose flooring."
                if cause_status == "supported"
                else "No cause is provided."
            ),
            evidence=["loose flooring"] if cause_status == "supported" else [],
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
            _extraction(),
            _validation(),
            ClarifierOutput(
                questions=[{"field": "cause", "question": "What caused the worker to slip?"}]
            ).model_dump(mode="json"),
        ]
    )
    labels = {
        "event_title": ["Fall"],
        "part_of_body_title": ["Back"],
        "nature_title": ["Sprain"],
    }

    result = AgentPipeline(client).run_record("Worker slipped and sprained his back.", labels)

    assert result["status"] == "ok"
    assert result["extraction"]["cause"] is None
    assert result["follow_up_questions"] == [
        {"field": "cause", "question": "What caused the worker to slip?"}
    ]
    assert [call["schema_name"] for call in client.calls] == [
        "agent_extraction",
        "incident_validation",
        "incident_clarification",
    ]
    assert client.calls[1]["response_model"].__name__ == "ValidatorOutput"
    assert "Worker slipped and sprained his back." in client.calls[1]["user_prompt"]
    assert '"cause"' in client.calls[2]["user_prompt"]


def test_pipeline_rejects_questions_for_supported_fields():
    client = QueuedClient(
        [
            _extraction(),
            _validation(),
            ClarifierOutput(
                questions=[
                    {"field": "cause", "question": "What caused the incident?"},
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
    assert result["follow_up_questions"] == [
        {"field": "cause", "question": "What caused the incident?"}
    ]
    assert any("supported fields" in error for error in result["errors"])


def test_pipeline_returns_no_question_when_all_fields_are_supported():
    client = QueuedClient(
        [
            _extraction(cause="loose flooring"),
            _validation(cause_status="supported"),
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
