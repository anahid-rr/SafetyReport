"""Streamlit showcase for Safety Intelligence."""

import time
from typing import Any
from uuid import uuid4

import pandas as pd
import streamlit as st

from demo.live_runner import add_clarification_details, run_live_analysis
from demo.replay_engine import (
    advance_stage,
    next_scenario_index,
    should_advance_scenario,
)
from demo.report_generation import (
    REPORT_FIELDS,
    build_report,
    build_report_pdf,
    render_report_html,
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


def _clean_stage_card(
    name: str,
    output: dict[str, Any],
    *,
    narrative: str = "",
    result: dict[str, Any] | None = None,
    revealed: bool = True,
    status: str = "ok",
    latency: object = None,
) -> None:
    label, description = STAGE_LABELS[name]
    state = "Completed" if revealed else "Waiting"

    with st.container(border=True):
        st.markdown(f"**{label}**")
        st.caption(f"{state} · {status.title()}" + (
            f" · {latency}s" if latency is not None else ""
        ))

        if not revealed:
            st.markdown(
                "<div class='stage-placeholder'>This stage will appear as the replay advances.</div>",
                unsafe_allow_html=True,
            )
            return

        if name == "extractor":
            st.markdown("**Input**")
            st.write(narrative or "No narrative provided.")
            st.markdown("**Clean output**")
            for field, field_label in FIELD_LABELS.items():
                value = output.get(field)
                st.markdown(f"**{field_label}:** {value or 'Not specified'}")
            cause = output.get("cause")
            if cause:
                st.markdown(f"**Cause:** {cause}")

        elif name == "validator":
            extracted = (result or {}).get("extraction") or {}
            st.markdown("**Input**")
            if extracted:
                for field, field_label in FIELD_LABELS.items():
                    st.markdown(f"**{field_label}:** {extracted.get(field) or 'Not specified'}")
            else:
                st.write("No extracted fields provided.")
            st.markdown("**Clean output**")
            findings = output.get("field_findings", [])
            if findings:
                for finding in findings:
                    if finding.get("field") not in FIELD_LABELS:
                        continue
                    field_label = FIELD_LABELS[finding["field"]]
                    status_label = str(finding.get("status", "unknown")).replace("_", " ").title()
                    st.markdown(f"**{field_label}:** {status_label}")
                    st.caption(finding.get("explanation", "No explanation provided."))
            else:
                st.write("No validation findings returned.")
            if output.get("schema_errors"):
                st.caption("Schema notes: " + " | ".join(output["schema_errors"]))

        else:
            st.markdown("**Input**")
            validation = (result or {}).get("validation") or {}
            unresolved_fields = [
                finding["field"]
                for finding in validation.get("field_findings", [])
                if finding.get("status") != "supported"
                and finding.get("field") in FIELD_LABELS
            ]
            st.write("Fields requiring clarification: " + (
                ", ".join(FIELD_LABELS[field] for field in unresolved_fields)
                if unresolved_fields else "None"
            ))
            st.markdown("**Clean output**")
            questions = output.get("questions", [])
            if not questions:
                questions = [
                    item.get("question")
                    for item in (result or {}).get("follow_up_questions", [])
                    if item.get("question")
                ]
            if questions:
                for question in questions:
                    st.markdown(f"- {question}")
            else:
                st.success("No follow-up questions.")


def _render_results(
    result: dict[str, Any],
    *,
    report_context: dict[str, Any] | None = None,
    review_key: str = "incident",
) -> None:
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

    _render_safety_report(result, report_context or {}, review_key)


def _render_safety_report(
    result: dict[str, Any],
    report_context: dict[str, Any],
    review_key: str,
) -> None:
    st.subheader("Draft safety incident report")
    st.caption(
        "AI-extracted classifications are shown separately from human-reviewed values. "
        "The original narrative is preserved as provided."
    )
    extraction = result.get("extraction") or {}
    reviewed_classifications = {}
    review_columns = st.columns(3)
    for column, (field, label) in zip(review_columns, REPORT_FIELDS.items()):
        value_key = f"report_{review_key}_{field}_value"
        verified_key = f"report_{review_key}_{field}_verified"
        ai_value = extraction.get(field) or ""
        st.session_state.setdefault(value_key, str(ai_value))
        st.session_state.setdefault(verified_key, False)
        with column:
            st.markdown(f"**{label}**")
            st.caption(f"AI extracted: {ai_value or 'Not provided'}")
            st.text_input(
                "Human-reviewed value",
                key=value_key,
                help="Edit this value if needed, then mark it as human-verified.",
            )
            st.checkbox("Mark as human-verified", key=verified_key)
        reviewed_classifications[field] = {
            "value": st.session_state[value_key],
            "verified": st.session_state[verified_key],
        }

    additional_information = dict(report_context.get("additional_information") or {})
    additional_information.setdefault("Pipeline status", result.get("status"))
    report = build_report(
        result,
        report_context.get("narrative", ""),
        incident_id=report_context.get("incident_id"),
        incident_date=report_context.get("incident_date"),
        location=report_context.get("location"),
        additional_information=additional_information,
        reviewed_classifications=reviewed_classifications,
    )
    st.markdown(render_report_html(report), unsafe_allow_html=True)
    st.download_button(
        "Download report as PDF",
        data=build_report_pdf(report),
        file_name=f"safety-incident-{report['incident_id']}.pdf",
        mime="application/pdf",
        key=f"report_{review_key}_download",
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
    st.session_state.setdefault("replay_stage_delay", 8)
    st.session_state.setdefault("replay_hold_seconds", 15)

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
            min_value=3,
            max_value=15,
            value=st.session_state["replay_stage_delay"],
        )
    with settings_right:
        st.session_state["replay_hold_seconds"] = st.slider(
            "Final report hold",
            min_value=10,
            max_value=45,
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

    st.progress(
        revealed_count / len(stages),
        text=f"Pipeline progress · {revealed_count} of {len(stages)} stages completed",
    )
    st.markdown("#### Agent pipeline")
    stage_columns = st.columns(3)
    for index, (column, stage) in enumerate(zip(stage_columns, stages)):
        with column:
            _clean_stage_card(
                stage["name"],
                stage["output"],
                narrative=scenario["narrative"],
                result=scenario,
                revealed=index < revealed_count,
                status=stage["status"],
                latency=stage["latency_seconds"],
            )

    if revealed_count == len(stages):
        _render_results(
            scenario,
            report_context={
                "narrative": scenario["narrative"],
                "incident_id": scenario.get("incident_id"),
                "incident_date": scenario.get("incident_date"),
                "location": scenario.get("location"),
                "additional_information": {
                    "Source": scenario.get("source"),
                    "Recorded at": scenario.get("recorded_at"),
                },
            },
            review_key=f"replay_{scenario['scenario_id']}",
        )
    else:
        st.info("The structured report appears after all recorded stages have played.")


def _render_live() -> None:
    st.info(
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
            st.session_state["live_original_narrative"] = narrative
            st.session_state["live_report_key"] = uuid4().hex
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

    original_narrative = st.session_state["live_original_narrative"]
    live_answers = st.session_state.get("live_answers", {})
    pipeline_narrative = add_clarification_details(original_narrative, live_answers)
    if any(answer.strip() for answer in live_answers.values()):
        with st.container(border=True):
            st.markdown("#### Updated narrative sent to agents")
            st.caption(
                "The agents reran with the original narrative followed by your clarification answers."
            )
            st.write(pipeline_narrative)

    st.caption("LIVE EXECUTION · Existing extractor → validator → clarifier pipeline")
    live_columns = st.columns(3)
    for (name, stage), column in zip(result.get("stages", {}).items(), live_columns):
        with column:
            parsed_output = stage.get("parsed_output")
            if parsed_output is not None:
                _clean_stage_card(
                    name,
                    parsed_output,
                    narrative=pipeline_narrative,
                    result=result,
                    revealed=True,
                    status=stage.get("status", "unknown"),
                    latency=stage.get("latency_seconds"),
                )
            else:
                label, _ = STAGE_LABELS.get(name, (name.title(), ""))
                with st.container(border=True):
                    st.markdown(f"**{label}**")
                    st.error(stage.get("error") or "No output was returned.")
    report_context = {
        "narrative": original_narrative,
        "additional_information": {
            "Pipeline mode": "Live execution",
            "Supplemental clarification details": (
                "; ".join(
                    f"{field}: {answer}"
                    for field, answer in live_answers.items()
                    if answer.strip()
                )
                or None
            ),
        },
    }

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

    _render_results(
        result,
        report_context=report_context,
        review_key=f"live_{st.session_state.get('live_report_key', 'incident')}",
    )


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
        :root {
            --si-navy: #172033;
            --si-text: #263246;
            --si-muted: #64748b;
            --si-border: #dfe5ed;
            --si-soft: #f5f7fa;
        }
        html, body,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
            background: #f5f7fa !important;
            color: var(--si-text) !important;
        }
        [data-testid="stHeader"] {
            background: #f5f7fa !important;
            border-bottom: 1px solid #e8edf3;
        }
        [data-testid="stAppViewContainer"] .block-container {
            padding-top: 1.15rem;
            padding-bottom: 2.5rem;
            max-width: 1480px;
        }
        [data-testid="stSidebar"] {
            background: #eef2f7 !important;
            border-right: 1px solid #dde5ef;
        }
        [data-testid="stSidebar"] * {
            color: #263246 !important;
        }
        h1, h2, h3,
        [data-testid="stMarkdownContainer"] h1,
        [data-testid="stMarkdownContainer"] h2,
        [data-testid="stMarkdownContainer"] h3 {
            color: var(--si-navy) !important;
            letter-spacing: -0.025em;
        }
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stMarkdownContainer"] span,
        [data-testid="stMarkdownContainer"] strong {
            color: var(--si-text);
        }
        [data-testid="stCaptionContainer"] {
            color: var(--si-muted) !important;
        }
        [data-testid="stTabs"] [role="tablist"] {
            border-bottom: 1px solid #dfe5ed;
            gap: 1.5rem;
        }
        [data-testid="stTabs"] [role="tab"] {
            color: #64748b;
            font-weight: 600;
        }
        [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
            color: #3157d5 !important;
            border-bottom-color: #3157d5;
        }
        div[data-testid="stContainer"] {
            background: #ffffff;
            border: 1px solid var(--si-border) !important;
            border-radius: 12px;
            box-shadow: 0 3px 12px rgba(27, 45, 76, 0.06);
            padding: 1rem 1.1rem;
            min-height: 260px;
        }
        [data-testid="stForm"] {
            background: #ffffff;
            border: 1px solid var(--si-border);
            border-radius: 12px;
        }
        [data-testid="stTextArea"] textarea,
        [data-testid="stTextInput"] input {
            color: #1f2937 !important;
            background: #ffffff !important;
            -webkit-text-fill-color: #1f2937 !important;
            caret-color: #3157d5 !important;
        }
        [data-testid="stTextArea"] textarea::placeholder,
        [data-testid="stTextInput"] input::placeholder {
            color: #98a2b3 !important;
            -webkit-text-fill-color: #98a2b3 !important;
            opacity: 1;
        }
        div[data-testid="stButton"] > button,
        div[data-testid="stFormSubmitButton"] > button,
        div[data-testid="stDownloadButton"] > button,
        button[kind],
        button[data-testid^="baseButton-"] {
            background: #243552 !important;
            border: 1px solid #243552 !important;
            border-radius: 8px !important;
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
            min-height: 42px;
            font-weight: 600;
            box-shadow: none !important;
        }
        div[data-testid="stButton"] > button *,
        div[data-testid="stFormSubmitButton"] > button *,
        div[data-testid="stDownloadButton"] > button *,
        button[kind] *,
        button[data-testid^="baseButton-"] * {
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
            fill: currentColor;
        }
        div[data-testid="stButton"] > button:hover,
        div[data-testid="stFormSubmitButton"] > button:hover,
        div[data-testid="stDownloadButton"] > button:hover,
        button[kind]:hover,
        button[data-testid^="baseButton-"]:hover {
            background: #3157a5 !important;
            border-color: #3157a5 !important;
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
        }
        div[data-testid="stButton"] > button:disabled,
        div[data-testid="stFormSubmitButton"] > button:disabled,
        div[data-testid="stDownloadButton"] > button:disabled,
        button[kind]:disabled,
        button[data-testid^="baseButton-"]:disabled {
            background: #e8edf3 !important;
            border-color: #d3dce7 !important;
            color: #536174 !important;
            -webkit-text-fill-color: #536174 !important;
            opacity: 1 !important;
        }
        button[aria-label^="Help for"] {
            min-height: 28px !important;
            width: 28px !important;
            padding: 3px !important;
            background: #e8edf3 !important;
            border: 1px solid #cbd5e1 !important;
            color: #344256 !important;
            -webkit-text-fill-color: #344256 !important;
            box-shadow: none !important;
        }
        button[aria-label^="Help for"] *,
        button[aria-label^="Help for"] svg {
            color: #344256 !important;
            -webkit-text-fill-color: #344256 !important;
            fill: currentColor !important;
        }
        button[aria-label^="Help for"]:hover {
            background: #dce5ef !important;
            border-color: #aab8ca !important;
        }
        [data-testid="stAlert"] {
            border-radius: 10px;
        }
        [data-testid="stAlertContentInfo"],
        [data-testid="stAlertContentWarning"],
        [data-testid="stAlertContentSuccess"],
        [data-testid="stAlertContentError"],
        [data-testid="stAlertContentInfo"] *,
        [data-testid="stAlertContentWarning"] *,
        [data-testid="stAlertContentSuccess"] *,
        [data-testid="stAlertContentError"] * {
            color: inherit !important;
            -webkit-text-fill-color: currentColor !important;
        }
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]),
        [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) {
            background: #edf3ff !important;
            border: 1px solid #ccd9f7 !important;
            color: #263246 !important;
        }
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]),
        [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {
            background: #fff7df !important;
            border: 1px solid #efc86d !important;
            color: #664d13 !important;
        }
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]),
        [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {
            background: #edf8f1 !important;
            border: 1px solid #b9dac4 !important;
            color: #245b35 !important;
        }
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]),
        [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {
            background: #fff0f0 !important;
            border: 1px solid #efb4b4 !important;
            color: #8a2e2e !important;
        }
        [data-testid="stAlertContainer"] [data-testid^="stAlertContent"],
        [data-testid="stAlertContainer"] [data-testid="stMarkdownContainer"] {
            background: transparent !important;
            color: inherit !important;
            -webkit-text-fill-color: currentColor !important;
        }
        [data-testid="stAlert"],
        [data-testid="stInfo"],
        [data-testid="stNotification"] {
            color: #263246 !important;
        }
        [data-testid="stAlert"] *,
        [data-testid="stInfo"] *,
        [data-testid="stNotification"] * {
            color: inherit !important;
            -webkit-text-fill-color: currentColor !important;
        }
        [data-testid="stInfo"],
        [data-testid="stNotification"][kind="info"] {
            background: #edf3ff;
            border: 1px solid #ccd9f7;
            color: #263246;
        }
        [data-testid="stNotification"][kind="warning"] {
            background: #fff7df;
            border: 1px solid #efc86d;
            color: #664d13;
        }
        [data-testid="stNotification"][kind="success"] {
            background: #edf8f1;
            border: 1px solid #b9dac4;
            color: #245b35;
        }
        [data-testid="stNotification"][kind="error"] {
            background: #fff0f0;
            border: 1px solid #efb4b4;
            color: #8a2e2e;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid var(--si-border);
            border-radius: 10px;
            overflow: hidden;
        }
        .stage-placeholder {
            min-height: 210px;
            display: flex;
            align-items: center;
            justify-content: center;
            text-align: center;
            color: #7a8799;
            background: #f8fafc;
            border: 1px dashed #d6dee8;
            border-radius: 8px;
            padding: 1rem;
            font-size: 0.9rem;
        }
        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid var(--si-border);
            border-radius: 12px;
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
