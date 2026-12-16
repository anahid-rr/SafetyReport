"""Small, deterministic helpers for stepping through prerecorded stages."""


def advance_stage(revealed_count: int, stage_count: int) -> int:
    """Reveal one more stage, stopping at the final stage."""
    if stage_count < 0:
        raise ValueError("stage_count cannot be negative.")
    return min(max(revealed_count, 0) + 1, stage_count)


def next_scenario_index(current_index: int, scenario_count: int) -> int:
    """Advance to the next scenario, wrapping to the first one."""
    if scenario_count < 1:
        raise ValueError("scenario_count must be positive.")
    return (current_index + 1) % scenario_count


def should_advance_scenario(
    revealed_count: int,
    stage_count: int,
    completed_at: float | None,
    now: float,
    hold_seconds: int,
) -> bool:
    """Return whether the completed report has been displayed for its hold period."""
    return (
        stage_count > 0
        and revealed_count >= stage_count
        and completed_at is not None
        and now - completed_at >= hold_seconds
    )
