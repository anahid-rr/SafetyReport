"""Sequential extractor-validator-clarifier experiment pipeline."""

import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from safety_triage.config import Settings
from safety_triage.experiments.baseline.data import (
    FIELD_MAP,
    canonical_label_block,
    labels_by_output_field,
    load_baseline_data,
)
from safety_triage.experiments.baseline.output import create_run_directory
from safety_triage.llm import LLMClient
from safety_triage.llm.prompts import prompt_text
from safety_triage.models.agent_outputs import (
    AgentExtractionOutput,
    AgentField,
    ClarifierOutput,
    ValidatorOutput,
)

AGENT_FIELDS: tuple[AgentField, ...] = (
    "event_title",
    "part_of_body_title",
    "nature_title",
    "cause",
)
UNRESOLVED_STATUSES = {"missing", "unsupported", "contradiction", "ambiguous"}


def _json_text(value: object) -> str:
    return json.dumps(value, indent=2, ensure_ascii=True)


def _stage_error(result: dict[str, object], stage: str) -> str | None:
    if result.get("status") == "ok":
        return None
    error = result.get("error", "unspecified LLM error")
    return f"{stage} failed: {error}"


class AgentPipeline:
    """Run the three agents in order using one shared LLM client."""

    def __init__(self, client: LLMClient):
        self.client = client
        self.extractor_prompt = prompt_text("extractor.txt")
        self.validator_prompt = prompt_text("validator.txt")
        self.clarifier_prompt = prompt_text("clarifier.txt")

    def run_record(
        self,
        narrative: str,
        labels_by_field: dict[str, list[str]],
    ) -> dict[str, object]:
        stages: dict[str, dict[str, object]] = {}
        errors: list[str] = []
        label_block = canonical_label_block(labels_by_field)
        extraction_result = self.client.complete(
            self.extractor_prompt,
            f"{label_block}\n\nNarrative:\n{narrative}",
            response_model=AgentExtractionOutput,
            schema_name="agent_extraction",
        )
        stages["extractor"] = extraction_result
        error = _stage_error(extraction_result, "Extractor")
        if error:
            return self._failed_result(stages, errors + [error])

        extraction = AgentExtractionOutput.model_validate(
            extraction_result.get("parsed_output")
        ).model_dump(mode="json")
        validator_input = (
            f"Canonical labels:\n{_json_text(labels_by_field)}\n\n"
            f"Original narrative:\n{narrative}\n\n"
            f"Extractor output:\n{_json_text(extraction)}"
        )
        validation_result = self.client.complete(
            self.validator_prompt,
            validator_input,
            response_model=ValidatorOutput,
            schema_name="incident_validation",
        )
        stages["validator"] = validation_result
        error = _stage_error(validation_result, "Validator")
        if error:
            return self._failed_result(stages, errors + [error], extraction=extraction)

        validation = ValidatorOutput.model_validate(
            validation_result.get("parsed_output")
        ).model_dump(mode="json")
        findings = validation["field_findings"]
        findings_by_field = {finding["field"]: finding for finding in findings}
        if set(findings_by_field) != set(AGENT_FIELDS) or len(findings) != len(AGENT_FIELDS):
            return self._failed_result(
                stages,
                ["Validator must return exactly one finding for each output field."],
                extraction=extraction,
                validation=validation,
            )

        label_schema_errors = [
            {"field": field, "value": extraction[field]}
            for field in ("event_title", "part_of_body_title", "nature_title")
            if extraction[field] is not None
            and extraction[field] not in labels_by_field.get(field, [])
        ]

        unresolved_fields = {
            field
            for field, finding in findings_by_field.items()
            if finding["status"] in UNRESOLVED_STATUSES
        }
        unresolved_fields.update(item["field"] for item in label_schema_errors)
        clarifier_input = (
            f"Original narrative:\n{narrative}\n\n"
            f"Validator findings:\n{_json_text(validation)}\n\n"
            f"Canonical-label errors:\n{_json_text(label_schema_errors)}\n\n"
            f"Fields requiring clarification:\n{_json_text(sorted(unresolved_fields))}"
        )
        clarification_result = self.client.complete(
            self.clarifier_prompt,
            clarifier_input,
            response_model=ClarifierOutput,
            schema_name="incident_clarification",
        )
        stages["clarifier"] = clarification_result
        error = _stage_error(clarification_result, "Clarifier")
        if error:
            return self._failed_result(
                stages,
                errors + [error],
                extraction=extraction,
                validation=validation,
                label_schema_errors=label_schema_errors,
            )

        clarification = ClarifierOutput.model_validate(
            clarification_result.get("parsed_output")
        ).model_dump(mode="json")
        questions = clarification["questions"]
        question_fields = [item["field"] for item in questions]
        if len(question_fields) != len(set(question_fields)):
            errors.append("Clarifier returned more than one question for a field.")
        if set(question_fields) != unresolved_fields:
            errors.append(
                "Clarifier must ask exactly one question for each unresolved field and none "
                "for supported fields."
            )
        valid_questions = [
            item
            for item in questions
            if item["field"] in unresolved_fields and item["question"].strip()
        ]
        if len(valid_questions) != len(questions):
            errors.append("Clarifier returned an empty or unnecessary follow-up question.")

        return {
            "status": "error" if errors else "ok",
            "errors": errors,
            "extraction": extraction,
            "validation": validation,
            "label_schema_errors": label_schema_errors,
            "clarification": clarification,
            "follow_up_questions": valid_questions,
            "stages": stages,
        }

    @staticmethod
    def _failed_result(
        stages: dict[str, dict[str, object]],
        errors: list[str],
        extraction: dict[str, object] | None = None,
        validation: dict[str, object] | None = None,
        label_schema_errors: list[dict[str, object]] | None = None,
    ) -> dict[str, object]:
        result: dict[str, object] = {
            "status": "error",
            "errors": errors,
            "extraction": extraction,
            "validation": validation,
            "label_schema_errors": label_schema_errors or [],
            "clarification": None,
            "follow_up_questions": [],
            "stages": stages,
        }
        return result


def _write_run_output(
    run_directory: Path,
    settings: Settings,
    records,
    rows: list[dict[str, object]],
    prompts: str,
) -> None:
    manifest = {
        "approach": "agents",
        "model": settings.openai_model,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "prompt_sha256": sha256(prompts.encode("utf-8")).hexdigest(),
        "sample_sha256": sha256(records.to_csv(index=False).encode("utf-8")).hexdigest(),
        "record_count": len(rows),
    }
    (run_directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with (run_directory / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    (run_directory / "predictions.pretty.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=True), encoding="utf-8"
    )


def run_agents(limit: int | None = None) -> Path:
    """Run the sequential pipeline on the held-out baseline records."""
    settings = Settings()
    _, records, labels = load_baseline_data(limit)
    labels_by_field = labels_by_output_field(labels)
    pipeline = AgentPipeline(LLMClient(settings))
    run_directory = create_run_directory(
        settings,
        "agents",
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
    )

    rows: list[dict[str, object]] = []
    for _, record in records.iterrows():
        result = pipeline.run_record(str(record["FinalNarrative"]), labels_by_field)
        extraction = result.get("extraction")
        rows.append(
            {
                "id": str(record["ID"]),
                "approach": "agents",
                "split": "held_out",
                "ground_truth": {field: record[column] for field, column in FIELD_MAP.items()},
                "predicted": extraction,
                **result,
                "agent_status": result["status"],
                "status": result["stages"].get("extractor", {}).get("status", "error"),
            }
        )

    prompts = (
        f"{pipeline.extractor_prompt}\n\n{pipeline.validator_prompt}\n\n{pipeline.clarifier_prompt}"
    )
    _write_run_output(run_directory, settings, records, rows, prompts)
    print(f"Saved {len(rows)} agent pipeline predictions to {run_directory}")
    return run_directory
