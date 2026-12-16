"""Sequential extractor-validator-clarifier experiment pipeline."""

import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import pandas as pd

from safety_triage.config import Settings
from safety_triage.experiments.baseline.data import (
    FIELD_MAP,
    canonical_label_block,
    labels_by_output_field,
    load_baseline_data,
)
from safety_triage.experiments.baseline.output import create_run_directory
from safety_triage.llm import LLMClient
from safety_triage.llm.prompts import prompt_text, select_few_shot_examples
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
)
UNRESOLVED_STATUSES = {"missing", "unsupported", "contradiction", "ambiguous"}


def format_agent_examples(examples: pd.DataFrame) -> str:
    """Format development examples for the extractor's three labeled fields."""
    formatted = [
        (
            "Few-shot examples from the development set provide labels only for "
            "event, body part, and injury nature."
        )
    ]
    for _, row in examples.iterrows():
        labels = {
            field: str(row[column]) if pd.notna(row[column]) else None
            for field, column in FIELD_MAP.items()
        }
        formatted.append(
            f"Narrative:\n{row['FinalNarrative']}\n"
            f"Classification labels:\n{_json_text(labels)}"
        )
    return "\n\n".join(formatted)


def select_agent_examples(development: pd.DataFrame, count: int = 8) -> pd.DataFrame:
    """Prioritize development examples that demonstrate grouping boundaries."""
    if count <= 0:
        return development.head(0).copy()

    narrative = development["FinalNarrative"].fillna("").astype(str)
    body_source = development["Part_of_Body_Title"].fillna("").astype(str)
    nature_source = development["NatureTitle"].fillna("").astype(str)
    boundary_masks = [
        (
            development["EventGroup"].eq("Struck")
            & narrative.str.contains(r"caught|trapped|pinched|pinned|wedged", case=False)
        ),
        (
            development["EventGroup"].eq("Fall")
            & narrative.str.contains(r"fell|fall", case=False)
            & narrative.str.contains(r"struck|hit|impact", case=False)
        ),
        (
            development["BodyPartGroup"].eq("Head / Face")
            & body_source.str.contains(r"\band\b", case=False)
        ),
        (
            development["BodyPartGroup"].eq("Other / Multiple / Trunk")
            & body_source.str.contains(r"jaw|chin", case=False)
        ),
        (
            development["NatureGroup"].eq("Fracture")
            & nature_source.str.contains(r"and|surface|wound|burn", case=False)
            & narrative.str.contains(r"fractur", case=False)
        ),
    ]

    selected: list[pd.DataFrame] = []
    selected_ids: set[str] = set()
    for mask in boundary_masks:
        candidates = development.loc[mask].copy()
        candidates = candidates[
            ~candidates["ID"].astype(str).isin(selected_ids)
        ].copy()
        if candidates.empty:
            continue
        candidates["_narrative_length"] = (
            candidates["FinalNarrative"].fillna("").astype(str).str.len()
        )
        example = candidates.sort_values("_narrative_length").iloc[[0]]
        selected.append(example.drop(columns="_narrative_length"))
        selected_ids.add(str(example.iloc[0]["ID"]))

    if len(selected) < count:
        for _, example in select_few_shot_examples(development, count=count).iterrows():
            example_id = str(example["ID"])
            if example_id not in selected_ids:
                selected.append(example.to_frame().T)
                selected_ids.add(example_id)
            if len(selected) == count:
                break

    if not selected:
        return development.head(0).copy()
    return pd.concat(selected, ignore_index=True).head(count)


def _json_text(value: object) -> str:
    return json.dumps(value, indent=2, ensure_ascii=True)


def _stage_error(result: dict[str, object], stage: str) -> str | None:
    if result.get("status") == "ok":
        return None
    error = result.get("error", "unspecified LLM error")
    return f"{stage} failed: {error}"


class AgentPipeline:
    """Run the three agents in order using one shared LLM client."""

    def __init__(self, client: LLMClient, extractor_examples: str = ""):
        self.client = client
        self.extractor_examples = extractor_examples
        self.extractor_prompt = prompt_text("extractor.txt")
        self.validator_prompt = prompt_text("validator.txt")
        self.clarifier_prompt = prompt_text("clarifier.txt")

    def run_record(
        self,
        narrative: str,
        labels_by_field: dict[str, list[str]],
        extract_only: bool = False,
    ) -> dict[str, object]:
        stages: dict[str, dict[str, object]] = {}
        errors: list[str] = []
        label_block = canonical_label_block(labels_by_field)
        extraction_input = "\n\n".join(
            section
            for section in (
                self.extractor_examples,
                label_block,
                f"Narrative:\n{narrative}",
            )
            if section
        )
        extraction_result = self.client.complete(
            self.extractor_prompt,
            extraction_input,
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
        if extract_only:
            return {
                "status": "ok",
                "errors": [],
                "extraction": extraction,
                "validation": None,
                "label_schema_errors": [],
                "clarification": None,
                "follow_up_questions": [],
                "stages": stages,
            }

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
    approach: str,
    split: str,
    extract_only: bool,
    few_shot_example_ids: list[str],
) -> None:
    manifest = {
        "approach": approach,
        "split": split,
        "extract_only": extract_only,
        "model": settings.openai_model,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "prompt_sha256": sha256(prompts.encode("utf-8")).hexdigest(),
        "sample_sha256": sha256(records.to_csv(index=False).encode("utf-8")).hexdigest(),
        "record_count": len(rows),
        "few_shot_example_ids": few_shot_example_ids,
    }
    (run_directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with (run_directory / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    (run_directory / "predictions.pretty.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=True), encoding="utf-8"
    )


def run_agents(
    limit: int | None = None,
    few_shot: bool = False,
    split: str = "held_out",
    extract_only: bool = False,
) -> Path:
    """Run the extractor or sequential pipeline on the requested split."""
    settings = Settings()
    development, records, labels = load_baseline_data(limit, split=split)
    labels_by_field = labels_by_output_field(labels)
    examples = select_agent_examples(development) if few_shot else development.head(0)
    example_prompt = format_agent_examples(examples) if few_shot else ""
    if extract_only:
        approach = "extractor_few_shot" if few_shot else "extractor"
        client = LLMClient(settings, max_retries=1)
    else:
        approach = "agents_few_shot" if few_shot else "agents"
        client = LLMClient(settings)
    pipeline = AgentPipeline(client, extractor_examples=example_prompt)
    run_directory = create_run_directory(
        settings,
        approach,
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
    )

    rows: list[dict[str, object]] = []
    for _, record in records.iterrows():
        result = pipeline.run_record(
            str(record["FinalNarrative"]),
            labels_by_field,
            extract_only=extract_only,
        )
        extraction = result.get("extraction")
        rows.append(
            {
                "id": str(record["ID"]),
                "approach": approach,
                "split": split,
                "ground_truth": {field: record[column] for field, column in FIELD_MAP.items()},
                "predicted": extraction,
                **result,
                "agent_status": result["status"],
                "status": result["stages"].get("extractor", {}).get("status", "error"),
            }
        )

    prompts = f"{example_prompt}\n\n{pipeline.extractor_prompt}"
    if not extract_only:
        prompts = f"{prompts}\n\n{pipeline.validator_prompt}\n\n{pipeline.clarifier_prompt}"
    _write_run_output(
        run_directory,
        settings,
        records,
        rows,
        prompts,
        approach,
        split,
        extract_only,
        examples["ID"].astype(str).tolist(),
    )
    print(f"Saved {len(rows)} agent pipeline predictions to {run_directory}")
    return run_directory
