import json
import time
from collections.abc import Mapping

from openai import APIError, OpenAI
from pydantic import BaseModel, ValidationError

from safety_triage.config import Settings
from safety_triage.models.outputs import ExtractionOutput


def json_safe(value: object) -> object:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return json_safe(model_dump(mode="json"))
    if hasattr(value, "__dict__"):
        return json_safe(vars(value))
    return str(value)


class LLMClient:
    def __init__(self, settings: Settings | None = None, max_retries: int = 3):
        settings = settings or Settings()
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required. Add it to .env.")
        self.settings = settings
        self.max_retries = max_retries
        self.client = OpenAI(api_key=settings.openai_api_key)

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        temperature: float = 0,
        response_model: type[BaseModel] = ExtractionOutput,
        schema_name: str = "incident_extraction",
    ) -> dict[str, object]:
        schema = response_model.model_json_schema()
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            started = time.monotonic()
            try:
                response = self.client.responses.create(
                    model=model or self.settings.openai_model,
                    instructions=system_prompt,
                    input=user_prompt,
                    temperature=temperature,
                    text={
                        "format": {
                            "type": "json_schema",
                            "name": schema_name,
                            "strict": True,
                            "schema": schema,
                        }
                    },
                )
                raw = response.output_text
                parsed = response_model.model_validate(json.loads(raw))
                return {
                    "status": "ok",
                    "raw_output": raw,
                    "parsed_output": parsed.model_dump(mode="json"),
                    "latency_seconds": round(time.monotonic() - started, 4),
                    "usage": json_safe(response.usage),
                }
            except (APIError, json.JSONDecodeError, ValidationError) as error:
                last_error = error
                if attempt + 1 < self.max_retries:
                    time.sleep(2**attempt)

        return {
            "status": "error",
            "raw_output": "",
            "parsed_output": None,
            "error": f"{type(last_error).__name__}: {last_error}",
            "latency_seconds": round(time.monotonic() - started, 4),
        }
