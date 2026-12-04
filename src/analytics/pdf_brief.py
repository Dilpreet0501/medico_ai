"""Generate a clean, printable 1-page Doctor Visit Brief PDF using ReportLab."""

from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.analytics.clinical_groups import RelatedMarkerGroup
from src.analytics.longitudinal import LongitudinalSummary
from src.extraction.schemas import LabReport, SeverityFlag
from src.generation.schemas import ExplanationOutput


def _ascii_safe(text: str) -> str:
    """Replace unicode symbols unsupported by default ReportLab Helvetica font cleanly."""
    return (
        text.replace("→", "->")
        .replace("–", "-")
        .replace("—", "-")
        .replace("µ", "u")
        .replace("μ", "u")
        .replace("≤", "<=")
        .replace("≥", ">=")
    )


def generate_doctor_visit_brief_pdf(
    lab_report: LabReport,
    explanation: ExplanationOutput,
    related_groups: list[RelatedMarkerGroup] | None = None,
    longitudinal: LongitudinalSummary | None = None,
    report_date: str | None = None,
) -> bytes:
    """Render a compact clinician-prep PDF brief (without raw patient PHI)."""
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.45 * inch,
        bottomMargin=0.45 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "BriefTitle",
        parent=styles["Heading1"],
        fontSize=14,
        leading=17,
        textColor=colors.HexColor("#0F3D5E"),
        spaceAfter=4,
    )
    h2_style = ParagraphStyle(
        "BriefH2",
        parent=styles["Heading2"],
        fontSize=10.5,
        leading=13,
        textColor=colors.HexColor("#0F3D5E"),
        spaceBefore=6,
        spaceAfter=3,
    )
    body_style = ParagraphStyle(
        "BriefBody",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#1E293B"),
    )
    disclaimer_style = ParagraphStyle(
        "BriefDisclaimer",
        parent=styles["Normal"],
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#475569"),
    )

    story = []
    eff_date = report_date or lab_report.report_date or "Date not detected"
    story.append(Paragraph("MedicoAI - Doctor Visit Preparation Brief", title_style))
    story.append(
        Paragraph(
            escape(
                _ascii_safe(
                    f"Report Date: {eff_date}  |  Total Markers: {len(lab_report.results)}  |  "
                    f"Out of Range: {lab_report.abnormal_count}  |  Critical Alerts: {len(lab_report.critical_alerts)}"
                )
            ),
            disclaimer_style,
        )
    )
    story.append(
        Paragraph(
            escape(
                _ascii_safe(
                    "Educational preparation sheet only (no diagnosis or treatment advice). "
                    "Review all values with your qualified healthcare provider."
                )
            ),
            disclaimer_style,
        )
    )
    story.append(Spacer(1, 0.08 * inch))

    if lab_report.critical_alerts:
        alert_text = "URGENT CRITICAL ALERTS: " + " ; ".join(lab_report.critical_alerts[:5])
        story.append(
            Paragraph(
                f'<font color="#991B1B"><b>{escape(_ascii_safe(alert_text))}</b></font>',
                body_style,
            )
        )
        story.append(Spacer(1, 0.06 * inch))

    story.append(Paragraph("Plain-English Overview", h2_style))
    story.append(Paragraph(escape(_ascii_safe(explanation.overall_summary or "")), body_style))

    # Out-of-range markers table (capped cleanly to fit on 1 page)
    abnormal = [
        r
        for r in lab_report.results
        if r.flag in (SeverityFlag.CRITICAL_HIGH, SeverityFlag.CRITICAL_LOW, SeverityFlag.HIGH, SeverityFlag.LOW)
    ]
    story.append(Paragraph("Out-of-Range Results", h2_style))
    if abnormal:
        rows = [["Test", "Value", "Unit", "Reference Range", "Flag"]]
        for r in abnormal[:14]:
            rows.append(
                [
                    _ascii_safe(r.canonical_name)[:36],
                    _ascii_safe(r.display_value)[:14],
                    _ascii_safe(r.unit or "-")[:14],
                    _ascii_safe(r.ref_range_raw or "-")[:24],
                    r.flag.value,
                ]
            )
        tbl = Table(rows, colWidths=[175, 58, 68, 125, 74])
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F3D5E")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("PADDING", (0, 0), (-1, -1), 3.5),
                ]
            )
        )
        story.append(tbl)
        if len(abnormal) > 14:
            story.append(
                Paragraph(
                    f"({len(abnormal) - 14} additional out-of-range markers included in the interactive report.)",
                    disclaimer_style,
                )
            )
    else:
        story.append(Paragraph("All evaluated biomarkers fell within their printed reference intervals.", body_style))

    if related_groups:
        story.append(Paragraph("Related Markers to Review Together", h2_style))
        for grp in related_groups[:3]:
            line = f"<b>{escape(_ascii_safe(grp.group_title))}:</b> {escape(_ascii_safe(', '.join(grp.abnormal_markers[:5])))}"
            story.append(Paragraph(f"- {line}", body_style))

    if longitudinal and longitudinal.highlights:
        story.append(Paragraph("Key Changes Across Uploaded Reports", h2_style))
        for hl in longitudinal.highlights[:4]:
            story.append(Paragraph(f"- {escape(_ascii_safe(hl))}", body_style))

    story.append(Paragraph("Questions for Your Doctor", h2_style))
    for q in (explanation.questions_for_doctor or [])[:5]:
        story.append(Paragraph(f"[ ] {escape(_ascii_safe(q))}", body_style))

    if explanation.citations:
        story.append(Paragraph("Top Verified NIH MedlinePlus Sources", h2_style))
        for cit in explanation.citations[:4]:
            story.append(
                Paragraph(
                    f"[{cit.citation_id}] {escape(_ascii_safe(cit.test_title))} - {escape(cit.source_url)}",
                    disclaimer_style,
                )
            )

    doc.build(story)
    return buf.getvalue()
