from pydantic import BaseModel, ConfigDict


class ExtractionEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_title: list[str]
    part_of_body_title: list[str]
    nature_title: list[str]


class ExtractionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_title: str | None
    part_of_body_title: str | None
    nature_title: str | None
    evidence: ExtractionEvidence
