"""Generate 15 synthetic multi-layout lab report PDFs and ground-truth extraction gold JSON.

Zero real patient data is used; all names, IDs, dates, phones, emails, and lab values
are synthetic fixtures created solely for Phase 1 testing and benchmarking.
"""

import json
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings


def _row(
    raw_name: str,
    canonical_name: str,
    value: float,
    unit: str,
    ref_range: str,
    flag: str,
    panel: str = "GENERAL PANEL",
) -> dict:
    return {
        "raw_name": raw_name,
        "canonical_name": canonical_name,
        "value": value,
        "unit": unit,
        "ref_range_raw": ref_range,
        "flag": flag,
        "is_critical": flag in ("CRITICAL_LOW", "CRITICAL_HIGH"),
        "panel": panel,
    }


SCENARIOS: list[dict] = [
    # ---------------- TEMPLATE A (Reports 01-05): Bordered 5-col table ----------------
    {
        "filename": "report_01.pdf",
        "template": "template_a",
        "lab_name": "MetroHealth Diagnostics",
        "patient": {
            "name": "Aarav Mehta",
            "dob": "1991-06-14",
            "mrn": "MH-104829",
            "phone": "(555) 234-8910",
            "email": "aarav.mehta@example.org",
            "physician": "Dr. Evelyn Reed",
            "address": "412 Maple Ridge Rd, Austin, TX 78704",
        },
        "results": [
            _row("Hemoglobin", "Hemoglobin", 14.6, "g/dL", "13.5 - 17.5", "NORMAL"),
            _row("WBC Count", "WBC Count", 6.8, "10^3/uL", "4.5 - 11.0", "NORMAL"),
            _row("Platelet Count", "Platelet Count", 242.0, "10^3/uL", "150 - 450", "NORMAL"),
            _row("Fasting Glucose", "Fasting Glucose", 88.0, "mg/dL", "70 - 99", "NORMAL"),
            _row("HbA1c", "HbA1c", 5.2, "%", "4.0 - 5.6", "NORMAL"),
            _row("Total Cholesterol", "Total Cholesterol", 174.0, "mg/dL", "125 - 200", "NORMAL"),
            _row("TSH", "TSH", 1.9, "mIU/L", "0.4 - 4.0", "NORMAL"),
            _row("Creatinine", "Creatinine", 0.9, "mg/dL", "0.7 - 1.3", "NORMAL"),
        ],
    },
    {
        "filename": "report_02.pdf",
        "template": "template_a",
        "lab_name": "MetroHealth Diagnostics",
        "patient": {
            "name": "Sophia Bennett",
            "dob": "1987-11-03",
            "mrn": "MH-209341",
            "phone": "(555) 391-4421",
            "email": "sophia.bennett@example.org",
            "physician": "Dr. Marcus Vance",
            "address": "88 Cedar Hollow Ln, Seattle, WA 98109",
        },
        "results": [
            _row("Hemoglobin", "Hemoglobin", 10.4, "g/dL", "12.0 - 15.5", "LOW"),
            _row("MCV", "MCV", 74.0, "fL", "80.0 - 100.0", "LOW"),
            _row("Ferritin", "Ferritin", 8.5, "ng/mL", "15.0 - 150.0", "LOW"),
            _row("Serum Iron", "Serum Iron", 32.0, "ug/dL", "50.0 - 170.0", "LOW"),
            _row("Vitamin D", "Vitamin D", 14.0, "ng/mL", "30.0 - 100.0", "LOW"),
            _row("Vitamin B12", "Vitamin B12", 165.0, "pg/mL", "200.0 - 900.0", "LOW"),
            _row("WBC Count", "WBC Count", 5.9, "10^3/uL", "4.5 - 11.0", "NORMAL"),
        ],
    },
    {
        "filename": "report_03.pdf",
        "template": "template_a",
        "lab_name": "MetroHealth Diagnostics",
        "patient": {
            "name": "Daniel Brooks",
            "dob": "1964-02-22",
            "mrn": "MH-338112",
            "phone": "(555) 812-0934",
            "email": "daniel.brooks@example.org",
            "physician": "Dr. Priya Nair",
            "address": "1905 Riverstone Ave, Denver, CO 80206",
        },
        "results": [
            _row("Hemoglobin", "Hemoglobin", 6.4, "g/dL", "13.5 - 17.5", "CRITICAL_LOW"),
            _row("RBC Count", "RBC Count", 2.9, "10^6/uL", "4.5 - 5.9", "LOW"),
            _row("WBC Count", "WBC Count", 3.5, "10^3/uL", "4.5 - 11.0", "LOW"),
            _row("Platelet Count", "Platelet Count", 42.0, "10^3/uL", "150 - 450", "CRITICAL_LOW"),
            _row("MCV", "MCV", 86.0, "fL", "80.0 - 100.0", "NORMAL"),
            _row("Creatinine", "Creatinine", 1.1, "mg/dL", "0.7 - 1.3", "NORMAL"),
        ],
    },
    {
        "filename": "report_04.pdf",
        "template": "template_a",
        "lab_name": "MetroHealth Diagnostics",
        "patient": {
            "name": "Elena Rostova",
            "dob": "1978-09-19",
            "mrn": "MH-449027",
            "phone": "(555) 603-7712",
            "email": "elena.rostova@example.org",
            "physician": "Dr. Samuel Cho",
            "address": "240 Oakwood Ct, Chicago, IL 60611",
        },
        "results": [
            _row("Fasting Glucose", "Fasting Glucose", 118.0, "mg/dL", "70 - 99", "HIGH"),
            _row("HbA1c", "HbA1c", 6.1, "%", "4.0 - 5.6", "HIGH"),
            _row("Total Cholesterol", "Total Cholesterol", 238.0, "mg/dL", "125 - 200", "HIGH"),
            _row("LDL Cholesterol", "LDL Cholesterol", 158.0, "mg/dL", "0 - 100", "HIGH"),
            _row("HDL Cholesterol", "HDL Cholesterol", 36.0, "mg/dL", "40 - 80", "LOW"),
            _row("Triglycerides", "Triglycerides", 215.0, "mg/dL", "0 - 150", "HIGH"),
        ],
    },
    {
        "filename": "report_05.pdf",
        "template": "template_a",
        "lab_name": "MetroHealth Diagnostics",
        "patient": {
            "name": "Liam OConnor",
            "dob": "1983-04-08",
            "mrn": "MH-551984",
            "phone": "(555) 744-1298",
            "email": "liam.oconnor@example.org",
            "physician": "Dr. Hannah Kim",
            "address": "77 Pinecrest Dr, Boston, MA 02116",
        },
        "results": [
            _row("TSH", "TSH", 9.8, "mIU/L", "0.4 - 4.0", "HIGH"),
            _row("Free T4", "Free T4", 0.65, "ng/dL", "0.8 - 1.8", "LOW"),
            _row("ALT", "ALT", 72.0, "U/L", "7 - 56", "HIGH"),
            _row("AST", "AST", 58.0, "U/L", "10 - 40", "HIGH"),
            _row("Total Cholesterol", "Total Cholesterol", 224.0, "mg/dL", "125 - 200", "HIGH"),
            _row("Hemoglobin", "Hemoglobin", 14.1, "g/dL", "13.5 - 17.5", "NORMAL"),
        ],
    },
    # ---------------- TEMPLATE B (Reports 06-10): Panel subheaders + Aliases ----------------
    {
        "filename": "report_06.pdf",
        "template": "template_b",
        "lab_name": "ClearPath Labs",
        "patient": {
            "name": "Nadia Patel",
            "dob": "1959-12-30",
            "mrn": "CP-778201",
            "phone": "+91-98765-43210",
            "email": "nadia.patel@example.org",
            "physician": "Dr. Arjun Kapoor",
            "address": "15 Lotus Enclave, Bengaluru 560001",
        },
        "results": [
            _row("Potassium (K+)", "Potassium", 6.5, "mEq/L", "3.5 - 5.1", "CRITICAL_HIGH", "RENAL & ELECTROLYTES"),
            _row("Serum Sodium", "Sodium", 131.0, "mEq/L", "136 - 145", "LOW", "RENAL & ELECTROLYTES"),
            _row("Serum Creatinine", "Creatinine", 5.6, "mg/dL", "0.6 - 1.2", "CRITICAL_HIGH", "RENAL & ELECTROLYTES"),
            _row("Estimated GFR", "eGFR", 11.0, "mL/min/1.73m2", "60 - 120", "LOW", "RENAL & ELECTROLYTES"),
            _row("Hgb", "Hemoglobin", 9.8, "g/dL", "12.0 - 15.5", "LOW", "COMPLETE BLOOD COUNT"),
            _row("PLT", "Platelet Count", 190.0, "10^3/uL", "150 - 450", "NORMAL", "COMPLETE BLOOD COUNT"),
        ],
    },
    {
        "filename": "report_07.pdf",
        "template": "template_b",
        "lab_name": "ClearPath Labs",
        "patient": {
            "name": "Carlos Mendez",
            "dob": "1972-07-17",
            "mrn": "CP-662019",
            "phone": "(555) 908-3341",
            "email": "carlos.mendez@example.org",
            "physician": "Dr. Grace Lin",
            "address": "310 Sunset Blvd, San Diego, CA 92101",
        },
        "results": [
            _row("A1C", "HbA1c", 8.4, "%", "4.0 - 5.6", "HIGH", "GLYCEMIC PROFILE"),
            _row("FBS", "Fasting Glucose", 186.0, "mg/dL", "70 - 99", "HIGH", "GLYCEMIC PROFILE"),
            _row("SGPT", "ALT", 94.0, "U/L", "7 - 56", "HIGH", "LIVER FUNCTION"),
            _row("SGOT", "AST", 76.0, "U/L", "10 - 40", "HIGH", "LIVER FUNCTION"),
            _row("Triglycerides", "Triglycerides", 285.0, "mg/dL", "0 - 150", "HIGH", "LIPID PANEL"),
            _row("HDL-C", "HDL Cholesterol", 34.0, "mg/dL", "40 - 80", "LOW", "LIPID PANEL"),
        ],
    },
    {
        "filename": "report_08.pdf",
        "template": "template_b",
        "lab_name": "ClearPath Labs",
        "patient": {
            "name": "Maya Krishnan",
            "dob": "1994-03-25",
            "mrn": "CP-510482",
            "phone": "+91 9820145678",
            "email": "maya.krishnan@example.org",
            "physician": "Dr. Rohan Deshmukh",
            "address": "22 Marine Drive, Mumbai 400020",
        },
        "results": [
            _row("TSH (3rd Gen)", "TSH", 0.08, "mIU/L", "0.4 - 4.0", "LOW", "THYROID PANEL"),
            _row("FT4", "Free T4", 2.4, "ng/dL", "0.8 - 1.8", "HIGH", "THYROID PANEL"),
            _row("TLC", "WBC Count", 7.2, "10^3/uL", "4.5 - 11.0", "NORMAL", "COMPLETE BLOOD COUNT"),
            _row("PLT", "Platelet Count", 245.0, "10^3/uL", "150 - 450", "NORMAL", "COMPLETE BLOOD COUNT"),
            _row("Hgb", "Hemoglobin", 12.9, "g/dL", "12.0 - 15.5", "NORMAL", "COMPLETE BLOOD COUNT"),
        ],
    },
    {
        "filename": "report_09.pdf",
        "template": "template_b",
        "lab_name": "ClearPath Labs",
        "patient": {
            "name": "Noah Whitaker",
            "dob": "1989-10-11",
            "mrn": "CP-429004",
            "phone": "(555) 417-9902",
            "email": "noah.whitaker@example.org",
            "physician": "Dr. Claire Foster",
            "address": "518 Beacon St, Portland, OR 97205",
        },
        "results": [
            _row("TLC", "WBC Count", 14.8, "10^3/uL", "4.5 - 11.0", "HIGH", "COMPLETE BLOOD COUNT"),
            _row("Hgb", "Hemoglobin", 13.8, "g/dL", "13.5 - 17.5", "NORMAL", "COMPLETE BLOOD COUNT"),
            _row("25-OH Vitamin D", "Vitamin D", 18.5, "ng/mL", "30.0 - 100.0", "LOW", "VITAMIN PANEL"),
            _row("Vit B12", "Vitamin B12", 420.0, "pg/mL", "200.0 - 900.0", "NORMAL", "VITAMIN PANEL"),
            _row("LDL-C", "LDL Cholesterol", 92.0, "mg/dL", "0 - 100", "NORMAL", "LIPID PANEL"),
        ],
    },
    {
        "filename": "report_10.pdf",
        "template": "template_b",
        "lab_name": "ClearPath Labs",
        "patient": {
            "name": "Victor Alvarez",
            "dob": "1968-01-05",
            "mrn": "CP-904318",
            "phone": "(555) 665-2104",
            "email": "victor.alvarez@example.org",
            "physician": "Dr. Omar Farooq",
            "address": "640 Elmwood Ave, Phoenix, AZ 85004",
        },
        "results": [
            _row("FBS", "Fasting Glucose", 435.0, "mg/dL", "70 - 99", "CRITICAL_HIGH", "GLYCEMIC PROFILE"),
            _row("A1C", "HbA1c", 11.2, "%", "4.0 - 5.6", "HIGH", "GLYCEMIC PROFILE"),
            _row("Sodium", "Sodium", 122.0, "mEq/L", "136 - 145", "CRITICAL_LOW", "ELECTROLYTES"),
            _row("Potassium", "Potassium", 5.3, "mEq/L", "3.5 - 5.1", "HIGH", "ELECTROLYTES"),
            _row("Serum Creatinine", "Creatinine", 1.5, "mg/dL", "0.7 - 1.3", "HIGH", "RENAL FUNCTION"),
        ],
    },
    # ---------------- TEMPLATE C (Reports 11-15): Borderless + Swapped Cols + /uL ----------------
    {
        "filename": "report_11.pdf",
        "template": "template_c",
        "lab_name": "Apex Clinical Pathology",
        "patient": {
            "name": "Hannah Lindqvist",
            "dob": "1996-05-21",
            "mrn": "APX-112904",
            "phone": "(555) 289-6100",
            "email": "hannah.lindqvist@example.org",
            "physician": "Dr. Nathan Cole",
            "address": "920 Birchwood Ln, Minneapolis, MN 55403",
        },
        "results": [
            _row("Hemoglobin", "Hemoglobin", 14.5, "g/dL", "12.0 - 15.5", "NORMAL"),
            _row("WBC Count", "WBC Count", 6500.0, "/uL", "4,500 - 11,000", "NORMAL"),
            _row("Platelet Count", "Platelet Count", 250000.0, "/uL", "150,000 - 450,000", "NORMAL"),
            _row("HbA1c", "HbA1c", 5.1, "%", "< 5.7", "NORMAL"),
            _row("HDL Cholesterol", "HDL Cholesterol", 58.0, "mg/dL", ">= 40", "NORMAL"),
            _row("eGFR", "eGFR", 98.0, "mL/min/1.73m2", "> 60", "NORMAL"),
        ],
    },
    {
        "filename": "report_12.pdf",
        "template": "template_c",
        "lab_name": "Apex Clinical Pathology",
        "patient": {
            "name": "Marcus Sterling",
            "dob": "1975-08-14",
            "mrn": "APX-228451",
            "phone": "(555) 519-8833",
            "email": "marcus.sterling@example.org",
            "physician": "Dr. Anita Verma",
            "address": "1402 Magnolia St, Atlanta, GA 30309",
        },
        "results": [
            _row("Platelet Count", "Platelet Count", 38000.0, "/uL", "150,000 - 450,000", "CRITICAL_LOW"),
            _row("Potassium", "Potassium", 2.5, "mEq/L", "3.5 - 5.1", "CRITICAL_LOW"),
            _row("Hemoglobin", "Hemoglobin", 11.1, "g/dL", "13.5 - 17.5", "LOW"),
            _row("Sodium", "Sodium", 138.0, "mEq/L", "136 - 145", "NORMAL"),
            _row("eGFR", "eGFR", 72.0, "mL/min/1.73m2", "> 60", "NORMAL"),
        ],
    },
    {
        "filename": "report_13.pdf",
        "template": "template_c",
        "lab_name": "Apex Clinical Pathology",
        "patient": {
            "name": "Olivia Takahashi",
            "dob": "1981-02-09",
            "mrn": "APX-337910",
            "phone": "(555) 334-7029",
            "email": "olivia.takahashi@example.org",
            "physician": "Dr. Benjamin Ross",
            "address": "48 Harbor View Dr, Miami, FL 33131",
        },
        "results": [
            _row("Total Cholesterol", "Total Cholesterol", 245.0, "mg/dL", "< 200", "HIGH"),
            _row("LDL Cholesterol", "LDL Cholesterol", 162.0, "mg/dL", "< 100", "HIGH"),
            _row("HDL Cholesterol", "HDL Cholesterol", 35.0, "mg/dL", ">= 40", "LOW"),
            _row("Triglycerides", "Triglycerides", 230.0, "mg/dL", "< 150", "HIGH"),
            _row("HbA1c", "HbA1c", 6.4, "%", "< 5.7", "HIGH"),
            _row("Fasting Glucose", "Fasting Glucose", 124.0, "mg/dL", "70 - 99", "HIGH"),
        ],
    },
    {
        "filename": "report_14.pdf",
        "template": "template_c",
        "lab_name": "Apex Clinical Pathology",
        "patient": {
            "name": "Chloe Tremblay",
            "dob": "1990-11-27",
            "mrn": "APX-445102",
            "phone": "(555) 771-4095",
            "email": "chloe.tremblay@example.org",
            "physician": "Dr. Kavita Rao",
            "address": "305 Wellington Way, Raleigh, NC 27601",
        },
        "results": [
            _row("TSH", "TSH", 6.2, "mIU/L", "0.4 - 4.0", "HIGH"),
            _row("Free T4", "Free T4", 1.1, "ng/dL", "0.8 - 1.8", "NORMAL"),
            _row("Vitamin B12", "Vitamin B12", 190.0, "pg/mL", "200.0 - 900.0", "LOW"),
            _row("Ferritin", "Ferritin", 18.0, "ng/mL", "20.0 - 150.0", "LOW"),
            _row("Vitamin D", "Vitamin D", 24.0, "ng/mL", "30.0 - 100.0", "LOW"),
        ],
    },
    {
        "filename": "report_15.pdf",
        "template": "template_c",
        "lab_name": "Apex Clinical Pathology",
        "patient": {
            "name": "Ethan Gallagher",
            "dob": "1961-06-03",
            "mrn": "APX-559283",
            "phone": "(555) 940-1827",
            "email": "ethan.gallagher@example.org",
            "physician": "Dr. Sofia Morales",
            "address": "812 Summit Ridge, Salt Lake City, UT 84102",
        },
        "results": [
            _row("WBC Count", "WBC Count", 34500.0, "/uL", "4,500 - 11,000", "CRITICAL_HIGH"),
            _row("Hemoglobin", "Hemoglobin", 10.6, "g/dL", "13.5 - 17.5", "LOW"),
            _row("Platelet Count", "Platelet Count", 185000.0, "/uL", "150,000 - 450,000", "NORMAL"),
            _row("Creatinine", "Creatinine", 2.4, "mg/dL", "0.7 - 1.3", "HIGH"),
            _row("eGFR", "eGFR", 29.0, "mL/min/1.73m2", "> 60", "LOW"),
            _row("Potassium", "Potassium", 5.2, "mEq/L", "3.5 - 5.1", "HIGH"),
        ],
    },
]


def _fmt_value(val: float) -> str:
    """Format integer-like counts cleanly (e.g., 6500.0 -> 6500, 14.6 -> 14.6)."""
    if float(val).is_integer():
        return f"{int(val)}"
    return f"{val:g}"


def _build_template_a(pdf_path: Path, scenario: dict) -> None:
    """MetroHealth Diagnostics: full bordered 5-column table."""
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleA", parent=styles["Heading1"], fontSize=15, textColor=colors.HexColor("#1B365D"))
    meta_style = ParagraphStyle("MetaA", parent=styles["Normal"], fontSize=9.5, leading=13)

    p = scenario["patient"]
    story = [
        Paragraph(f"<b>{scenario['lab_name']}</b> — Comprehensive Clinical Report", title_style),
        Spacer(1, 0.12 * inch),
        Paragraph(f"Patient Name: {p['name']}   DOB: {p['dob']}", meta_style),
        Paragraph(f"MRN: {p['mrn']}   Phone: {p['phone']}", meta_style),
        Paragraph(f"Ordering Physician: {p['physician']}   Email: {p['email']}", meta_style),
        Paragraph(f"Address: {p['address']}", meta_style),
        Spacer(1, 0.2 * inch),
    ]

    data = [["Test Name", "Result", "Units", "Reference Interval", "Flag"]]
    for r in scenario["results"]:
        raw_flag = "ABNORMAL" if r["flag"] != "NORMAL" else "NORMAL"
        data.append([r["raw_name"], _fmt_value(r["value"]), r["unit"], r["ref_range_raw"], raw_flag])

    table = Table(data, colWidths=[165, 65, 85, 115, 70])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#B0BEC5")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F8FA")]),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(table)
    SimpleDocTemplate(str(pdf_path), pagesize=letter).build(story)


def _build_template_b(pdf_path: Path, scenario: dict) -> None:
    """ClearPath Labs: bordered 4-column table with panel subheaders and clinical aliases."""
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleB", parent=styles["Heading1"], fontSize=14, textColor=colors.HexColor("#0F5257"))
    meta_style = ParagraphStyle("MetaB", parent=styles["Normal"], fontSize=9, leading=12.5)

    p = scenario["patient"]
    story = [
        Paragraph(f"<b>{scenario['lab_name']}</b> | Diagnostic Laboratory Report", title_style),
        Spacer(1, 0.1 * inch),
        Paragraph(f"Patient: {p['name']} | Patient ID: {p['mrn']} | DOB: {p['dob']}", meta_style),
        Paragraph(f"Referred By: {p['physician']} | Tel: {p['phone']} | Email: {p['email']}", meta_style),
        Paragraph(f"Patient Address: {p['address']}", meta_style),
        Spacer(1, 0.18 * inch),
    ]

    data = [["Parameter", "Observed Value", "Unit", "Normal Range"]]
    current_panel = None
    subheader_rows: list[int] = []

    for r in scenario["results"]:
        if r["panel"] != current_panel:
            current_panel = r["panel"]
            subheader_rows.append(len(data))
            data.append([current_panel, "", "", ""])
        data.append([r["raw_name"], _fmt_value(r["value"]), r["unit"], r["ref_range_raw"]])

    style_cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F5257")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 5.5),
    ]
    for row_idx in subheader_rows:
        style_cmds.extend(
            [
                ("BACKGROUND", (0, row_idx), (-1, row_idx), colors.HexColor("#E0F2F1")),
                ("FONTNAME", (0, row_idx), (-1, row_idx), "Helvetica-Bold"),
            ]
        )

    table = Table(data, colWidths=[175, 95, 95, 130])
    table.setStyle(TableStyle(style_cmds))
    story.append(table)
    SimpleDocTemplate(str(pdf_path), pagesize=letter).build(story)


def _build_template_c(pdf_path: Path, scenario: dict) -> None:
    """Apex Clinical Pathology: borderless horizontal-rule table with swapped column order."""
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleC", parent=styles["Heading1"], fontSize=14, textColor=colors.HexColor("#2E2E2E"))
    meta_style = ParagraphStyle("MetaC", parent=styles["Normal"], fontSize=9.5, leading=13)

    p = scenario["patient"]
    story = [
        Paragraph(f"<b>{scenario['lab_name']}</b>", title_style),
        Spacer(1, 0.1 * inch),
        Paragraph(f"Name: {p['name']}", meta_style),
        Paragraph(f"Birth Date: {p['dob']}   Accession No: {p['mrn']}", meta_style),
        Paragraph(f"Physician: {p['physician']}", meta_style),
        Paragraph(f"Contact: {p['phone']}   Email: {p['email']}", meta_style),
        Paragraph(f"Address: {p['address']}", meta_style),
        Spacer(1, 0.22 * inch),
    ]

    # Note swapped column order: Investigation | Value | Reference Range | Unit
    data = [["Investigation", "Value", "Reference Range", "Unit"]]
    for r in scenario["results"]:
        data.append([r["raw_name"], _fmt_value(r["value"]), r["ref_range_raw"], r["unit"]])

    table = Table(data, colWidths=[165, 80, 140, 110])
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("LINEABOVE", (0, 0), (-1, 0), 1.0, colors.black),
                ("LINEBELOW", (0, 0), (-1, 0), 1.0, colors.black),
                ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.black),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(table)
    SimpleDocTemplate(str(pdf_path), pagesize=letter).build(story)


def generate_all() -> None:
    """Create all 15 synthetic PDF reports and the gold evaluation JSON dataset."""
    settings.sample_reports_dir.mkdir(parents=True, exist_ok=True)
    settings.eval_dataset_dir.mkdir(parents=True, exist_ok=True)

    builders = {
        "template_a": _build_template_a,
        "template_b": _build_template_b,
        "template_c": _build_template_c,
    }

    gold_records: list[dict] = []
    for scenario in SCENARIOS:
        pdf_path = settings.sample_reports_dir / scenario["filename"]
        builders[scenario["template"]](pdf_path, scenario)

        p = scenario["patient"]
        # Strip "Dr. " prefix as well so neither full name nor Dr. title leaks
        physician_bare = p["physician"].replace("Dr. ", "")
        pii_fields = [
            p["name"],
            p["dob"],
            p["mrn"],
            p["phone"],
            p["email"],
            p["physician"],
            physician_bare,
            p["address"],
        ]

        expected_results = [
            {
                "raw_name": r["raw_name"],
                "canonical_name": r["canonical_name"],
                "value": r["value"],
                "unit": r["unit"],
                "ref_range_raw": r["ref_range_raw"],
                "flag": r["flag"],
                "is_critical": r["is_critical"],
            }
            for r in scenario["results"]
        ]

        gold_records.append(
            {
                "source_file": scenario["filename"],
                "template": scenario["template"],
                "pii_fields": pii_fields,
                "expected_results": expected_results,
            }
        )

    gold_path = settings.eval_dataset_dir / "extraction_gold.json"
    gold_path.write_text(json.dumps(gold_records, indent=2), encoding="utf-8")
    print(f"Generated {len(gold_records)} synthetic PDFs in {settings.sample_reports_dir}")
    print(f"Wrote ground-truth dataset to {gold_path}")


if __name__ == "__main__":
    generate_all()
