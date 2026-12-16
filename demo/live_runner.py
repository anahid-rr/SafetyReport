"""Explicit live execution adapter for the existing incident pipeline."""


def add_clarification_details(
    narrative: str,
    answers: dict[str, str],
) -> str:
    """Add visitor answers as supplemental narrative without changing the pipeline."""
    details = [
        f"{field}: {answer.strip()}"
        for field, answer in answers.items()
        if answer.strip()
    ]
    if not details:
        return narrative.strip()
    return (
        f"{narrative.strip()}\n\n"
        "Additional details provided in response to clarification questions:\n"
        + "\n".join(details)
    )


def run_live_analysis(narrative: str, answers: dict[str, str] | None = None) -> dict[str, object]:
    """Run the existing pipeline only when called by the explicit live action."""
    if not narrative.strip():
        raise ValueError("Enter an incident narrative before running live analysis.")

    from safety_triage.config import Settings
    from safety_triage.experiments.agents.runner import AgentPipeline
    from safety_triage.experiments.baseline.data import (
        labels_by_output_field,
        load_baseline_data,
    )
    from safety_triage.llm import LLMClient

    _, _, labels = load_baseline_data()
    client = LLMClient(Settings())
    return AgentPipeline(client).run_record(
        add_clarification_details(narrative, answers or {}),
        labels_by_output_field(labels),
    )
