from typing import Literal

from pydantic import BaseModel, ConfigDict

AgentField = Literal[
    "event_title",
    "part_of_body_title",
    "nature_title",
]


class AgentExtractionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_title: str | None
    part_of_body_title: str | None
    nature_title: str | None


class FieldFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field: AgentField
    status: Literal["supported", "missing", "unsupported", "contradiction", "ambiguous"]
    explanation: str
    evidence: list[str]


class ValidatorOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_valid: bool
    schema_errors: list[str]
    field_findings: list[FieldFinding]


class FollowUpQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field: AgentField
    question: str


class ClarifierOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    questions: list[FollowUpQuestion]
