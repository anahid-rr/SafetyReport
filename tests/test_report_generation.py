from demo.report_generation import (
    NOT_PROVIDED,
    build_report,
    build_report_pdf,
    render_report_html,
)


def test_report_preserves_narrative_and_separates_ai_from_human_review():
    narrative = "  Worker fell while carrying a box. The worker injured an arm.  "
    report = build_report(
        {
            "extraction": {"event_title": "Fall", "part_of_body_title": None},
            "validation": {
                "field_findings": [
                    {"field": "event_title", "status": "supported", "evidence": ["fell"]}
                ]
            },
        },
        narrative,
        incident_id="123",
        reviewed_classifications={
            "event_title": {"value": "Fall", "verified": True},
            "part_of_body_title": {"value": "Arm", "verified": False},
        },
    )

    assert report["narrative"] == narrative
    assert report["summary"] == "Worker fell while carrying a box. The worker injured an arm."
    assert report["incident_id"] == "123"
    assert report["incident_date"] == NOT_PROVIDED
    assert report["location"] == NOT_PROVIDED
    assert report["review_status"] == "Pending human review"
    assert report["classifications"][0]["ai_value"] == "Fall"
    assert report["classifications"][0]["review_status"] == "Human verified"
    assert report["classifications"][0]["evidence"] == ["fell"]
    assert report["classifications"][1]["ai_value"] == NOT_PROVIDED
    assert report["classifications"][1]["reviewed_value"] == "Arm"


def test_report_html_escapes_user_content_and_pdf_is_downloadable():
    report = build_report(
        {"extraction": {}, "validation": {}},
        "<script>Not safe</script>",
    )

    html = render_report_html(report)
    pdf = build_report_pdf(report)

    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert pdf.startswith(b"%PDF-")
