"""Build printable safety incident reports from completed pipeline results."""

import re
from collections.abc import Mapping
from html import escape
from io import BytesIO
from typing import Any
from xml.sax.saxutils import escape as escape_xml

REPORT_FIELDS = {
    "event_title": "Event classification",
    "part_of_body_title": "Body part affected",
    "nature_title": "Nature of injury",
}
NOT_PROVIDED = "Not provided"
_SUMMARY_LIMIT = 360


def _display_value(value: object) -> str:
    if value is None:
        return NOT_PROVIDED
    text = str(value).strip()
    return text if text else NOT_PROVIDED


def _extractive_summary(narrative: str) -> str:
    """Return a short excerpt made only of text copied from the narrative."""
    sentences = re.split(r"(?<=[.!?])\s+", narrative.strip())
    summary = " ".join(sentence for sentence in sentences[:2] if sentence)
    if len(summary) <= _SUMMARY_LIMIT:
        return summary or NOT_PROVIDED

    shortened = summary[: _SUMMARY_LIMIT - 1].rsplit(" ", 1)[0].rstrip(" ,;:")
    return f"{shortened}…"


def build_report(
    result: Mapping[str, Any],
    narrative: str,
    *,
    incident_id: object = None,
    incident_date: object = None,
    location: object = None,
    additional_information: Mapping[str, object] | None = None,
    reviewed_classifications: Mapping[str, Mapping[str, object]] | None = None,
) -> dict[str, Any]:
    """Combine existing pipeline outputs and human review state into report data."""
    extraction = result.get("extraction") or {}
    validation = result.get("validation") or {}
    findings = {
        finding["field"]: finding
        for finding in validation.get("field_findings", [])
        if isinstance(finding, dict) and finding.get("field") in REPORT_FIELDS
    }
    reviewed = reviewed_classifications or {}
    classifications = []

    for field, label in REPORT_FIELDS.items():
        review = reviewed.get(field, {})
        ai_value = _display_value(extraction.get(field))
        current_value = _display_value(review.get("value", extraction.get(field)))
        finding = findings.get(field, {})
        classifications.append(
            {
                "field": field,
                "label": label,
                "ai_value": ai_value,
                "reviewed_value": current_value,
                "verified": bool(review.get("verified", False)),
                "review_status": (
                    "Human verified"
                    if review.get("verified", False)
                    else "Pending review"
                ),
                "validation_status": _display_value(finding.get("status")),
                "evidence": finding.get("evidence") or [],
            }
        )

    additional = [
        {"label": str(label), "value": _display_value(value)}
        for label, value in (additional_information or {}).items()
    ]
    return {
        "incident_id": _display_value(incident_id),
        "incident_date": _display_value(incident_date),
        "location": _display_value(location),
        "report_status": "Draft – AI Generated",
        "review_status": (
            "Human verified"
            if classifications and all(item["verified"] for item in classifications)
            else "Pending human review"
        ),
        "narrative": narrative,
        "summary": _extractive_summary(narrative),
        "classifications": classifications,
        "additional_information": additional,
    }


def render_report_html(report: Mapping[str, Any]) -> str:
    """Render a self-contained, printable HTML preview from report data."""
    classification_rows = "".join(
        (
            "<tr>"
            f"<th>{escape(item['label'])}</th>"
            f"<td><strong>AI extracted</strong><br>{escape(item['ai_value'])}</td>"
            f"<td><strong>{escape(item['review_status'])}</strong><br>"
            f"{escape(item['reviewed_value'])}</td>"
            f"<td>{escape(item['validation_status'])}<br>"
            f"<strong>Evidence:</strong> "
            f"{escape('; '.join(item['evidence']) or NOT_PROVIDED)}</td>"
            "</tr>"
        )
        for item in report["classifications"]
    )
    additional_rows = "".join(
        f"<tr><th>{escape(item['label'])}</th><td>{escape(item['value'])}</td></tr>"
        for item in report["additional_information"]
    )
    if not additional_rows:
        additional_rows = f"<tr><th>Other details</th><td>{NOT_PROVIDED}</td></tr>"

    return f"""
    <style>
      .safety-report {{ color: #172235; font: 14px/1.55 Arial, sans-serif;
        background: #fff; border: 1px solid #d5deea; border-radius: 10px;
        padding: 28px; max-width: 1000px; }}
      .safety-report h2 {{ margin: 0; color: #17365d; }}
      .safety-report h3 {{ margin: 24px 0 8px; color: #17365d; }}
      .safety-report .report-heading {{ display: flex; justify-content: space-between;
        gap: 16px; border-bottom: 2px solid #17365d; padding-bottom: 16px; }}
      .safety-report .status {{ color: #805500; font-weight: bold; }}
      .safety-report table {{ width: 100%; border-collapse: collapse; }}
      .safety-report th, .safety-report td {{ border: 1px solid #d5deea;
        padding: 9px; text-align: left; vertical-align: top; }}
      .safety-report th {{ background: #f0f4f8; }}
      .safety-report .narrative {{ white-space: pre-wrap; }}
      @media print {{ .safety-report {{ border: 0; padding: 0; }} }}
    </style>
    <article class="safety-report">
      <header class="report-heading">
        <div><h2>Safety Incident Report</h2>
        <div>Incident ID: {escape(report['incident_id'])}</div></div>
        <div class="status">{escape(report['report_status'])}<br>
        {escape(report['review_status'])}</div>
      </header>
      <h3>Incident information</h3>
      <table><tbody>
        <tr><th>Incident date</th><td>{escape(report['incident_date'])}</td></tr>
        <tr><th>Location</th><td>{escape(report['location'])}</td></tr>
      </tbody></table>
      <h3>Injury classification</h3>
      <p>AI-extracted and human-reviewed values are shown separately.</p>
      <table><thead><tr><th>Field</th><th>AI extracted</th>
        <th>Human review</th><th>Validation and evidence</th></tr></thead>
        <tbody>{classification_rows}</tbody>
      </table>
      <h3>Incident summary</h3><p>{escape(report['summary'])}</p>
      <h3>Original incident narrative</h3>
      <div class="narrative">{escape(report['narrative'])}</div>
      <h3>Additional information</h3>
      <table><tbody>{additional_rows}</tbody></table>
    </article>
    """


def build_report_pdf(report: Mapping[str, Any]) -> bytes:
    """Create a downloadable PDF using the same structured report data."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title=f"Safety Incident Report - {report['incident_id']}",
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            textColor=colors.HexColor("#17365d"),
            alignment=TA_CENTER,
            spaceAfter=12,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            textColor=colors.HexColor("#17365d"),
            spaceBefore=14,
            spaceAfter=6,
        )
    )
    body = styles["BodyText"]
    body.leading = 15
    cell = ParagraphStyle("ReportCell", parent=body, fontSize=8, leading=10)

    def paragraph(value: object, style=body) -> Paragraph:
        return Paragraph(escape_xml(str(value)).replace("\n", "<br/>"), style)

    table_style = TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf0f6")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c8d2df")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]
    )
    content = [
        paragraph("Safety Incident Report", styles["ReportTitle"]),
        paragraph(
            f"{report['report_status']} · {report['review_status']}", styles["Heading3"]
        ),
        paragraph("Incident information", styles["SectionHeading"]),
        Table(
            [
                [paragraph("Incident ID", cell), paragraph(report["incident_id"], cell)],
                [paragraph("Incident date", cell), paragraph(report["incident_date"], cell)],
                [paragraph("Location", cell), paragraph(report["location"], cell)],
            ],
            colWidths=[1.6 * inch, 5.2 * inch],
            style=table_style,
        ),
        paragraph("Injury classification", styles["SectionHeading"]),
    ]
    classification_table = [
        [
            paragraph("Field", cell),
            paragraph("AI extracted", cell),
            paragraph("Human review", cell),
            paragraph("Validation", cell),
        ]
    ]
    classification_table.extend(
        [
            paragraph(item["label"], cell),
            paragraph(item["ai_value"], cell),
            paragraph(f"{item['review_status']}: {item['reviewed_value']}", cell),
            paragraph(
                f"{item['validation_status']}<br/>Evidence: "
                f"{'; '.join(item['evidence']) or NOT_PROVIDED}",
                cell,
            ),
        ]
        for item in report["classifications"]
    )
    content.extend(
        [
            Table(
                classification_table,
                colWidths=[1.25 * inch, 1.75 * inch, 2.45 * inch, 1.35 * inch],
                repeatRows=1,
                style=table_style,
            ),
            paragraph("Incident summary", styles["SectionHeading"]),
            paragraph(report["summary"]),
            paragraph("Original incident narrative", styles["SectionHeading"]),
            paragraph(report["narrative"]),
            paragraph("Additional information", styles["SectionHeading"]),
        ]
    )
    additional_table = [
        [paragraph("Detail", cell), paragraph("Value", cell)]
    ] + [
        [paragraph(item["label"], cell), paragraph(item["value"], cell)]
        for item in report["additional_information"]
    ]
    if len(additional_table) == 1:
        additional_table.append(
            [paragraph("Other details", cell), paragraph(NOT_PROVIDED, cell)]
        )
    content.extend(
        [
            Table(
                additional_table,
                colWidths=[1.6 * inch, 5.2 * inch],
                style=table_style,
            ),
            Spacer(1, 8),
        ]
    )
    document.build(content)
    return buffer.getvalue()
