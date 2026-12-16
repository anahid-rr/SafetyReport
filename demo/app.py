"""Streamlit showcase for Safety Intelligence."""

import time
from typing import Any

import pandas as pd
import streamlit as st

from demo.live_runner import run_live_analysis
from demo.replay_engine import (
    advance_stage,
    next_scenario_index,
    should_advance_scenario,
)
from demo.trace_loader import load_comparison, load_traces

STAGE_LABELS = {
    "extractor": ("Extraction Agent", "Extracts incident fields and supporting evidence."),
    "validator": ("Validation Agent", "Checks extracted fields against the narrative."),
    "clarifier": ("Clarification Agent", "Identifies unresolved fields and asks follow-up questions."),
}
FIELD_LABELS = {
    "event_title": "Event type",
    "part_of_body_title": "Body part",
    "nature_title": "Injury nature",
}

st.set_page_config(
    page_title="Safety Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _field_rows(result: dict[str, Any]) -> list[dict[str, str]]:
    extraction = result.get("extraction") or {}
    findings = {
        finding["field"]: finding
        for finding in (result.get("validation") or {}).get("field_findings", [])
    }
    rows = []
    for field, label in FIELD_LABELS.items():
        value = extraction.get(field)
        finding = findings.get(field, {})
        snippets = finding.get("evidence", [])
        rows.append(
            {
                "Field": label,
                "Extracted value": str(value) if value is not None else "Not specified",
                "Validation": finding.get("status", "Not available"),
                "Evidence": " | ".join(snippets) if snippets else "No evidence recorded",
            }
        )
    return rows


def _render_results(result: dict[str, Any]) -> None:
    extraction = result.get("extraction") or {}
    validation = result.get("validation") or {}
    findings = [
        finding
        for finding in validation.get("field_findings", [])
        if finding.get("field") in FIELD_LABELS
    ]
    questions = [
        question
        for question in result.get("follow_up_questions", [])
        if question.get("field") in FIELD_LABELS
    ]
    unresolved = [finding["field"] for finding in findings if finding["status"] != "supported"]

    st.subheader("Incident analysis")
    st.dataframe(
        pd.DataFrame(_field_rows(result)),
        use_container_width=True,
        hide_index=True,
    )

    left, right = st.columns(2)
    with left:
        st.markdown("#### Validation findings")
        if findings:
            for finding in findings:
                status = finding["status"].replace("_", " ").title()
                st.markdown(f"**{FIELD_LABELS.get(finding['field'], finding['field'])} · {status}**")
                st.write(finding["explanation"])
                if finding.get("evidence"):
                    st.caption("Evidence: " + " | ".join(finding["evidence"]))
        else:
            st.info("No validation findings were returned.")
        if validation.get("schema_errors"):
            st.warning("Schema findings")
            for error in validation["schema_errors"]:
                st.write(f"- {error}")

    with right:
        st.markdown("#### Clarification")
        if questions:
            for item in questions:
                st.warning(
                    f"{FIELD_LABELS.get(item['field'], item['field'])}: {item['question']}"
                )
        else:
            st.success("No follow-up questions were returned.")
        if unresolved:
            st.caption(
                "Unresolved fields: "
                + ", ".join(FIELD_LABELS.get(field, field) for field in unresolved)
            )
        if result.get("errors"):
            st.error("Pipeline errors")
            for error in result["errors"]:
                st.write(f"- {error}")

    with st.expander("Structured incident report", expanded=True):
        st.json(
            {
                "extracted_fields": {
                    field: extraction.get(field) for field in FIELD_LABELS
                },
                "validation_findings": findings,
                "unresolved_fields": unresolved,
                "follow_up_questions": questions,
                "pipeline_status": result.get("status", "not available"),
            },
            expanded=True,
        )


@st.fragment(run_every=1)
def _render_replay(traces: dict[str, Any]) -> None:
    scenarios = traces["scenarios"]
    st.session_state.setdefault("replay_scenario_index", 0)
    st.session_state.setdefault("replay_revealed_count", 0)
    st.session_state.setdefault("replay_paused", False)
    st.session_state.setdefault("replay_auto", True)
    st.session_state.setdefault("replay_last_advance", time.monotonic())
    st.session_state.setdefault("replay_completed_at", None)
    st.session_state.setdefault("replay_stage_delay", 4)
    st.session_state.setdefault("replay_hold_seconds", 10)

    st.checkbox(
        "Automatic replay",
        key="replay_auto",
        help="Turn this off to explore prerecorded results one stage at a time.",
    )
    control_columns = st.columns(5)
    with control_columns[0]:
        if st.button(
            "Pause" if not st.session_state["replay_paused"] else "Resume",
            disabled=not st.session_state["replay_auto"],
            width="stretch",
        ):
            st.session_state["replay_paused"] = not st.session_state["replay_paused"]
            st.session_state["replay_last_advance"] = time.monotonic()
    with control_columns[1]:
        if st.button("Restart", width="stretch"):
            st.session_state["replay_revealed_count"] = 0
            st.session_state["replay_paused"] = False
            st.session_state["replay_last_advance"] = time.monotonic()
            st.session_state["replay_completed_at"] = None
    with control_columns[2]:
        if st.button(
            "Previous stage",
            disabled=st.session_state["replay_auto"]
            or st.session_state["replay_revealed_count"] == 0,
            width="stretch",
        ):
            st.session_state["replay_revealed_count"] -= 1
    with control_columns[3]:
        if st.button(
            "Next stage",
            disabled=st.session_state["replay_auto"]
            or st.session_state["replay_revealed_count"] == len(
                scenarios[st.session_state["replay_scenario_index"]]["stages"]
            ),
            width="stretch",
        ):
            active = scenarios[st.session_state["replay_scenario_index"]]
            st.session_state["replay_revealed_count"] = advance_stage(
                st.session_state["replay_revealed_count"], len(active["stages"])
            )
    with control_columns[4]:
        if st.button("Next scenario", width="stretch"):
            st.session_state["replay_scenario_index"] = next_scenario_index(
                st.session_state["replay_scenario_index"], len(scenarios)
            )
            st.session_state["replay_revealed_count"] = 0
            st.session_state["replay_paused"] = False
            st.session_state["replay_last_advance"] = time.monotonic()
            st.session_state["replay_completed_at"] = None

    settings_left, settings_right = st.columns(2)
    with settings_left:
        st.session_state["replay_stage_delay"] = st.slider(
            "Seconds per stage",
            min_value=1,
            max_value=10,
            value=st.session_state["replay_stage_delay"],
        )
    with settings_right:
        st.session_state["replay_hold_seconds"] = st.slider(
            "Final report hold",
            min_value=5,
            max_value=30,
            value=st.session_state["replay_hold_seconds"],
        )

    scenario = scenarios[st.session_state["replay_scenario_index"]]
    stages = scenario["stages"]
    revealed_count = st.session_state["replay_revealed_count"]
    now = time.monotonic()
    if st.session_state["replay_auto"] and not st.session_state["replay_paused"]:
        elapsed = now - st.session_state["replay_last_advance"]
        if revealed_count < len(stages) and elapsed >= st.session_state["replay_stage_delay"]:
            revealed_count = advance_stage(revealed_count, len(stages))
            st.session_state["replay_revealed_count"] = revealed_count
            st.session_state["replay_last_advance"] = now
            if revealed_count == len(stages):
                st.session_state["replay_completed_at"] = now
        elif revealed_count == len(stages) and st.session_state["replay_completed_at"] is None:
            st.session_state["replay_completed_at"] = now
        elif should_advance_scenario(
            revealed_count,
            len(stages),
            st.session_state["replay_completed_at"],
            now,
            st.session_state["replay_hold_seconds"],
        ):
            next_index = next_scenario_index(
                st.session_state["replay_scenario_index"], len(scenarios)
            )
            st.session_state["replay_scenario_index"] = next_index
            st.session_state["replay_revealed_count"] = 0
            st.session_state["replay_last_advance"] = now
            st.session_state["replay_completed_at"] = None
            scenario = scenarios[next_index]
            stages = scenario["stages"]
            revealed_count = 0

    st.markdown(f"### {scenario['title']}")
    st.caption(
        f"Incident {scenario['incident_id']} · {scenario['source']} · "
        f"Recorded {scenario['recorded_at']}"
    )
    st.markdown("#### Original incident narrative")
    st.info(scenario["narrative"])

    st.markdown("#### Recorded agent timeline")
    for index, stage in enumerate(stages):
        label, description = STAGE_LABELS[stage["name"]]
        if index < revealed_count:
            badge = "Completed · replay"
            color = "🟢"
        elif index == revealed_count and revealed_count < len(stages):
            badge = "Next in replay"
            color = "🔵" if not st.session_state["replay_paused"] else "⚪"
        else:
            badge = "Queued"
            color = "⚪"
        with st.expander(f"{color} {label} — {badge}", expanded=index == revealed_count - 1):
            st.caption(description)
            if index < revealed_count:
                st.caption(f"Recorded status: {stage['status']} · {stage['latency_seconds']}s")
                st.json(stage["output"], expanded=False)
            elif index == revealed_count:
                st.write("The next prerecorded stage will appear here.")

    if revealed_count == len(stages):
        _render_results(scenario)
    else:
        st.info("The structured report appears after all recorded stages have played.")


def _render_live() -> None:
    st.warning(
        "Live execution sends the incident narrative to the configured OpenAI service. "
        "No request is made until you submit this form."
    )
    with st.form("live_incident_form"):
        narrative = st.text_area(
            "New incident narrative",
            height=180,
            placeholder="Describe what happened, the activity, and any injury details.",
            key="live_narrative_input",
        )
        submitted = st.form_submit_button("Run live analysis", type="primary")
    if submitted:
        st.session_state["live_result"] = None
        st.session_state["live_error"] = None
        if not narrative.strip():
            st.session_state["live_error"] = "Enter an incident narrative before submitting."
        else:
            st.session_state["live_original_narrative"] = narrative.strip()
            st.session_state["live_answers"] = {}
            try:
                st.session_state["live_result"] = run_live_analysis(narrative)
            except (FileNotFoundError, ValueError) as error:
                st.session_state["live_error"] = str(error)

    if st.session_state.get("live_error"):
        st.error(st.session_state["live_error"])
    result = st.session_state.get("live_result")
    if not result:
        st.info("Submit an incident narrative to start a live pipeline run.")
        return

    st.caption("LIVE EXECUTION · Existing extractor → validator → clarifier pipeline")
    for name, stage in result.get("stages", {}).items():
        label, description = STAGE_LABELS.get(name, (name.title(), "Pipeline stage"))
        with st.expander(f"{label} · {stage.get('status', 'unknown').upper()}"):
            st.caption(description)
            st.write(f"Recorded call latency: {stage.get('latency_seconds', 'unavailable')}s")
            if stage.get("parsed_output") is not None:
                st.json(stage["parsed_output"], expanded=False)
            if stage.get("error"):
                st.error(stage["error"])
    _render_results(result)

    questions = result.get("follow_up_questions", [])
    if questions:
        st.markdown("#### Answer clarification questions")
        st.caption(
            "Submitting answers runs the same existing pipeline again with your answers "
            "appended as supplemental incident details."
        )
        with st.form("clarification_answers_form"):
            answers = {
                item["field"]: st.text_input(
                    item["question"],
                    key=f"live_answer_{item['field']}",
                )
                for item in questions
            }
            continued = st.form_submit_button("Continue analysis with answers")
        if continued:
            try:
                st.session_state["live_result"] = run_live_analysis(
                    st.session_state["live_original_narrative"],
                    answers,
                )
                st.session_state["live_answers"] = answers
                st.session_state["live_error"] = None
                st.rerun()
            except (FileNotFoundError, ValueError) as error:
                st.session_state["live_error"] = str(error)
                st.error(str(error))


def _render_comparison() -> None:
    comparison = load_comparison()
    st.markdown("### Approach Comparison")
    st.write(comparison["description"])
    st.caption(
        f"Model: {comparison['model']} · Shared held-out sample: "
        f"{comparison['record_count']} records · "
        f"Sample fingerprint: `{comparison['sample_sha256'][:12]}`"
    )
    rows = []
    for approach in comparison["approaches"]:
        metrics = approach["metrics"]
        fields = metrics["fields"]
        rows.append(
            {
                "Approach": approach["label"],
                "Event macro F1": fields["event_title"]["macro_f1"],
                "Body-part macro F1": fields["part_of_body_title"]["macro_f1"],
                "Injury-nature macro F1": fields["nature_title"]["macro_f1"],
                "Exact match": metrics["exact_match_rate"],
            }
        )
    table = pd.DataFrame(rows).set_index("Approach")
    st.dataframe(table.style.format("{:.1%}"), width="stretch")
    st.markdown("#### Macro F1 by field")
    st.bar_chart(table.drop(columns="Exact match"))
    st.markdown("#### Exact match rate")
    st.bar_chart(table[["Exact match"]])
    st.caption(
        "Metrics are the saved evaluation outputs for the same held-out records. "
        "They describe this evaluation sample; they are not a guarantee of future performance."
    )
    with st.expander("Evaluation provenance"):
        for approach in comparison["approaches"]:
            st.write(
                f"**{approach['label']}** · {approach['run_id']} · "
                f"{approach['metrics']['record_count']} records"
            )


def main() -> None:
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1500px;}
        h1, h2, h3 {letter-spacing: -0.02em;}
        div[data-testid="stMetric"] {
            background: #111d30; border: 1px solid #263852;
            padding: 1rem; border-radius: 0.7rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("Safety Intelligence")
    st.caption("Generative AI for Workplace Incident Analysis")
    mode = st.sidebar.radio(
        "Execution mode",
        options=("DEMO / REPLAY", "LIVE EXECUTION"),
        index=0,
        help="Live mode requires an explicit incident submission before any API call.",
    )
    st.sidebar.caption(
        "Prerecorded outputs" if mode == "DEMO / REPLAY" else "Actual pipeline · API-enabled"
    )
    st.markdown(
        f"**Current mode:** {'🟢 DEMO / REPLAY' if mode == 'DEMO / REPLAY' else '🔴 LIVE EXECUTION'}"
    )

    dashboard_tab, comparison_tab = st.tabs(["Incident Dashboard", "Approach Comparison"])
    with dashboard_tab:
        if mode == "DEMO / REPLAY":
            traces = load_traces()
            _render_replay(traces)
        else:
            _render_live()
        with st.expander("About this demonstration"):
            st.write(
                "Replay uses saved agent execution results and does not initialize an LLM client. "
                "Live mode is intentionally separate and runs only after a visitor submits an "
                "incident. Baseline comparisons use saved evaluations; no evaluation or API "
                "requests are started when the showcase opens."
            )
    with comparison_tab:
        _render_comparison()


main()
