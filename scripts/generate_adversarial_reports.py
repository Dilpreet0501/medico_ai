"""Parametric, deterministic generator for 250 multi-specialty adversarial lab reports.

Generates 250 HIPAA-safe synthetic reports across 3 input formats:
  - 90 digital PDFs (`digital_pdf`) across 6 diagnostic-lab layout templates
  - 80 scanned/image-only PDFs (`scanned_pdf`) with simulated scanner noise/tilt/stamps
  - 80 mobile-photo images (`image`: .jpg & .png) with lighting shadows, JPEG artifacts,
    EXIF orientation rotation, and 5 severely degraded boundary scans

Covers 12 clinical lab specialties and writes synchronized ground-truth files:
  - `data/adversarial_reports/gold_labels.json`
  - `data/adversarial_reports/stratified_eval_30.json`
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
import random
import sys
from typing import Any

import fitz  # PyMuPDF
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings

OUT_DIR = settings.data_dir / "adversarial_reports"
RANDOM_SEED = 42

LAB_CATEGORIES: tuple[str, ...] = (
    "cbc_differential",
    "urinalysis",
    "thyroid_panel",
    "lipid_panel",
    "diabetes_panel",
    "liver_function",
    "kidney_electrolytes",
    "vitamins_iron",
    "coagulation_cardiac",
    "immunology_serology",
    "stool_microbiology",
    "comprehensive_checkup",
)

TEMPLATE_IDS: tuple[str, ...] = (
    "template_metro_grid",
    "template_lal_panel",
    "template_borderless_swapped",
    "template_prev_result",
    "template_multitier_footnotes",
    "template_bilingual_header",
)

_FIRST_NAMES = [
    "Aarav", "Sophia", "Daniel", "Elena", "Liam", "Nadia", "Carlos", "Maya",
    "Noah", "Victor", "Hannah", "Marcus", "Olivia", "Chloe", "Ethan", "Priya",
    "Tariq", "Layla", "Rohan", "Ananya", "Lucas", "Clara", "Omar", "Zara",
]
_LAST_NAMES = [
    "Mehta", "Bennett", "Brooks", "Rostova", "OConnor", "Patel", "Mendez", "Krishnan",
    "Whitaker", "Alvarez", "Lindqvist", "Sterling", "Takahashi", "Tremblay", "Gallagher",
    "Sharma", "Hassan", "Farooq", "Verma", "Kapoor", "Sato", "Moreau", "Foster", "Nair",
]
_DOC_NAMES = [
    "Dr. Evelyn Reed", "Dr. Marcus Vance", "Dr. Priya Nair", "Dr. Samuel Cho",
    "Dr. Hannah Kim", "Dr. Arjun Kapoor", "Dr. Grace Lin", "Dr. Rohan Deshmukh",
    "Dr. Claire Foster", "Dr. Omar Farooq", "Dr. Anita Verma", "Dr. Sofia Morales",
]
_CITIES = [
    "Austin, TX 78704", "Seattle, WA 98109", "Denver, CO 80206",
    "Chicago, IL 60611", "Boston, MA 02116", "Bengaluru 560001",
    "Mumbai 400020", "San Diego, CA 92101", "Maadi, Cairo",
]
_STREETS = [
    "Maple Ridge Rd", "Cedar Hollow Ln", "Riverstone Ave", "Oakwood Ct",
    "Pinecrest Dr", "Lotus Enclave", "Marine Drive", "Beacon St", "Nile Corniche",
]
_LAB_NAMES = {
    "template_metro_grid": "MetroHealth Diagnostics",
    "template_lal_panel": "ClearPath Lal Diagnostics",
    "template_borderless_swapped": "Apex Clinical Pathology",
    "template_prev_result": "CarePulse Reference Labs",
    "template_multitier_footnotes": "MedCore Specialist Lab",
    "template_bilingual_header": "El-Nile Bilingual Clinical Lab",
}


@dataclass(frozen=True)
class MarkerSpec:
    """Reusable parametric definition of a clinical analyte."""

    canonical_name: str
    aliases: tuple[str, ...]
    unit: str
    normal_low: float | None = None
    normal_high: float | None = None
    ref_display: str = ""
    gold_ref: str = ""
    female_low: float | None = None
    female_high: float | None = None
    sex_stratified_display: str | None = None
    crit_low: float | None = None
    crit_high: float | None = None
    qualitative_normal: str | None = None
    qualitative_abnormal: tuple[str, ...] = ()
    method: str = "Automated Analyzer"
    panel: str = "GENERAL PANEL"
    multitier_display: str | None = None
    alt_unit: str | None = None
    alt_factor: float = 1.0
    alt_ref_display: str | None = None
    alt_crit_low: float | None = None
    alt_crit_high: float | None = None
    trailing_star: bool = False
    is_differential_pct: bool = False
    abs_ref_display: str = "1.0 - 4.0"
    abs_low: float = 1.0
    abs_high: float = 4.0


# ---------------- 12-Specialty Clinical Panel Catalogs ----------------

CBC_SPECS = [
    MarkerSpec(
        "Hemoglobin", ("Hemoglobin", "Haemoglobin", "Hgb"), "g/dL",
        13.5, 17.5, "13.5 - 17.5", "13.5 - 17.5",
        female_low=12.0, female_high=15.5,
        sex_stratified_display="Male: 13.5 - 17.5\nFemale: 12.0 - 15.5",
        crit_low=7.0, crit_high=20.0, method="Photometry (Cyanmethemoglobin)", panel="COMPLETE BLOOD COUNT",
    ),
    MarkerSpec(
        "Hematocrit", ("Hematocrit", "PCV", "HCT"), "%",
        40.0, 52.0, "40.0 - 52.0", "40.0 - 52.0",
        female_low=36.0, female_high=46.0,
        sex_stratified_display="Male: 40.0 - 52.0\nFemale: 36.0 - 46.0",
        method="Calculated Pulse Height", panel="COMPLETE BLOOD COUNT",
    ),
    MarkerSpec(
        "RBC Count", ("RBC Count", "RBCs Count", "Red Cell Count"), "10^6/uL",
        4.5, 5.9, "4.5 - 5.9", "4.5 - 5.9",
        female_low=4.1, female_high=5.1,
        method="Electrical Impedance", panel="COMPLETE BLOOD COUNT",
    ),
    MarkerSpec(
        "MCV", ("MCV", "Mean Corpuscular Volume"), "fL",
        80.0, 98.0, "80.0 - 98.0", "80.0 - 98.0",
        method="Calculated", panel="CBC INDICES",
    ),
    MarkerSpec(
        "MCH", ("MCH",), "pg",
        26.0, 34.0, "26.0 - 34.0", "26.0 - 34.0",
        method="Calculated", panel="CBC INDICES",
    ),
    MarkerSpec(
        "MCHC", ("MCHC",), "g/dL",
        32.0, 36.0, "32.0 - 36.0", "32.0 - 36.0",
        method="Calculated", panel="CBC INDICES",
    ),
    MarkerSpec(
        "RDW", ("RDW-CV", "RDW"), "%",
        11.5, 14.5, "11.5 - 14.5", "11.5 - 14.5",
        method="Histogram", panel="CBC INDICES",
    ),
    MarkerSpec(
        "WBC Count", ("WBC Count", "T.L.C", "WBCs - Total"), "10^3/uL",
        4.0, 11.0, "4.0 - 11.0", "4.0 - 11.0",
        crit_low=2.0, crit_high=30.0, method="Flow Cytometry", panel="COMPLETE BLOOD COUNT",
        alt_unit="/uL", alt_factor=1000.0, alt_ref_display="4,000 - 11,000",
        alt_crit_low=2000.0, alt_crit_high=30000.0,
    ),
    MarkerSpec(
        "Platelet Count", ("Platelet Count", "PLT", "Platelets"), "10^3/uL",
        150.0, 450.0, "150 - 450", "150 - 450",
        crit_low=50.0, crit_high=1000.0, method="Impedance", panel="COMPLETE BLOOD COUNT",
        alt_unit="/uL", alt_factor=1000.0, alt_ref_display="150,000 - 450,000",
        alt_crit_low=50000.0, alt_crit_high=1000000.0,
    ),
    MarkerSpec(
        "Neutrophils", ("Neutrophils", "Segmented"), "%",
        40.0, 75.0, "40 - 75", "40 - 75",
        method="Automated Differential", panel="WBC DIFFERENTIAL",
        is_differential_pct=True, abs_ref_display="1.8 - 7.0", abs_low=1.8, abs_high=7.0,
    ),
    MarkerSpec(
        "Lymphocytes", ("Lymphocytes",), "%",
        20.0, 45.0, "20 - 45", "20 - 45",
        method="Automated Differential", panel="WBC DIFFERENTIAL",
        is_differential_pct=True, abs_ref_display="1.0 - 4.3", abs_low=1.0, abs_high=4.3,
    ),
    MarkerSpec(
        "Monocytes", ("Monocytes",), "%",
        2.0, 10.0, "2 - 10", "2 - 10",
        method="Automated Differential", panel="WBC DIFFERENTIAL",
        is_differential_pct=True, abs_ref_display="0.2 - 0.8", abs_low=0.2, abs_high=0.8,
    ),
    MarkerSpec(
        "Eosinophils", ("Eosinophils",), "%",
        0.0, 6.0, "Up To 6", "Up To 6",
        method="Automated Differential", panel="WBC DIFFERENTIAL",
        is_differential_pct=True, abs_ref_display="0.0 - 0.5", abs_low=0.0, abs_high=0.5,
    ),
    MarkerSpec(
        "Basophils", ("Basophils",), "%",
        0.0, 1.0, "Up To 1", "Up To 1",
        method="Automated Differential", panel="WBC DIFFERENTIAL",
        is_differential_pct=True, abs_ref_display="0.0 - 0.2", abs_low=0.0, abs_high=0.2,
    ),
]

URINE_SPECS = [
    MarkerSpec("Urine pH", ("Urine pH", "pH"), "", 4.5, 8.0, "4.5 - 8.0", "4.5 - 8.0", method="Dipstick", panel="URINALYSIS"),
    MarkerSpec("Specific Gravity", ("Specific Gravity", "Sp. Gr."), "", 1.005, 1.030, "1.005 - 1.030", "1.005 - 1.030", method="Refractometry", panel="URINALYSIS"),
    MarkerSpec("Protein in Urine", ("Urine Protein", "Albumin (Urine)"), "", qualitative_normal="Negative", qualitative_abnormal=("Trace", "1+", "2+", "Positive"), ref_display="Negative", gold_ref="Negative", method="Dipstick", panel="URINALYSIS"),
    MarkerSpec("Glucose in Urine", ("Urine Glucose", "Sugar"), "", qualitative_normal="Negative", qualitative_abnormal=("Trace", "1+", "2+"), ref_display="Negative", gold_ref="Negative", method="Dipstick", panel="URINALYSIS"),
    MarkerSpec("Ketones in Urine", ("Urine Ketones",), "", qualitative_normal="Negative", qualitative_abnormal=("Trace", "Positive", "2+"), ref_display="Negative", gold_ref="Negative", method="Dipstick", panel="URINALYSIS"),
    MarkerSpec("Nitrites in Urine", ("Urine Nitrites", "Nitrites"), "", qualitative_normal="Negative", qualitative_abnormal=("Positive",), ref_display="Negative", gold_ref="Negative", method="Dipstick", panel="URINALYSIS"),
    MarkerSpec("Leukocyte Esterase", ("Leukocyte Esterase",), "", qualitative_normal="Negative", qualitative_abnormal=("Trace", "Positive", "2+"), ref_display="Negative", gold_ref="Negative", method="Dipstick", panel="URINALYSIS"),
    MarkerSpec("Urine RBCs", ("Urine RBCs", "RBCs / HPF"), "/HPF", 0.0, 2.0, "0 - 2", "0 - 2", method="Microscopy", panel="URINE MICROSCOPY"),
    MarkerSpec("Urine WBCs (Pus Cells)", ("Pus Cells", "Urine WBCs"), "/HPF", 0.0, 5.0, "Up To 5", "Up To 5", method="Microscopy", panel="URINE MICROSCOPY"),
]

THYROID_SPECS = [
    MarkerSpec("TSH", ("TSH", "TSH (3rd Gen)", "Thyroid Stimulating Hormone"), "mIU/L", 0.4, 4.0, "0.4 - 4.0", "0.4 - 4.0", method="CLIA", panel="THYROID PROFILE"),
    MarkerSpec("Free T4", ("Free T4", "FT4", "Free Thyroxine"), "ng/dL", 0.8, 1.8, "0.8 - 1.8", "0.8 - 1.8", method="CLIA", panel="THYROID PROFILE"),
    MarkerSpec("Free T3", ("Free T3", "FT3"), "pg/mL", 2.3, 4.2, "2.3 - 4.2", "2.3 - 4.2", method="CLIA", panel="THYROID PROFILE"),
    MarkerSpec("Total T4", ("Total T4", "T4 Total"), "ug/dL", 5.0, 12.0, "5.0 - 12.0", "5.0 - 12.0", method="CLIA", panel="THYROID PROFILE"),
    MarkerSpec("Anti-TPO Antibodies", ("Anti-TPO", "Thyroid Peroxidase Ab"), "IU/mL", None, 35.0, "< 35", "< 35", method="CMIA", panel="THYROID AUTOIMMUNITY"),
]

LIPID_SPECS = [
    MarkerSpec(
        "Total Cholesterol", ("Cholesterol - Total", "Total Cholesterol"), "mg/dL",
        None, 200.0, "< 200", "< 200",
        multitier_display="< 200 Desirable\n200-239 BorderLine High\n>= 240 High Risk",
        method="CHOD-PAP Enzymatic", panel="LIPID PROFILE",
    ),
    MarkerSpec(
        "LDL Cholesterol", ("LDL Cholesterol", "LDL-C"), "mg/dL",
        None, 100.0, "< 100", "< 100",
        multitier_display="Optimal : <100\nNear Optimal : 100-129\nBorderline High : 130-159\nHigh : 160-189",
        method="Direct / Friedewald", panel="LIPID PROFILE",
    ),
    MarkerSpec(
        "HDL Cholesterol", ("HDL Cholesterol", "HDL-C"), "mg/dL",
        60.0, None, ">= 60", ">= 60",
        multitier_display="Low : <40 (risk factor)\nHigh : >=60 (desirable)",
        method="Direct Homogeneous", panel="LIPID PROFILE",
    ),
    MarkerSpec(
        "Triglycerides", ("Triglycerides", "Serum Triglycerides"), "mg/dL",
        None, 150.0, "< 150", "< 150",
        multitier_display="<150 Desirable\n150-199 Borderline High\n200-499 High\n>= 500 Very High",
        method="GPO-PAP", panel="LIPID PROFILE",
    ),
    MarkerSpec("VLDL Cholesterol", ("VLDL Cholesterol",), "mg/dL", 5.0, 30.0, "5 - 30", "5 - 30", method="Calculated", panel="LIPID PROFILE"),
    MarkerSpec("Non-HDL Cholesterol", ("Non-HDL Cholesterol",), "mg/dL", None, 130.0, "< 130", "< 130", method="Calculated", panel="LIPID PROFILE"),
]

DIABETES_SPECS = [
    MarkerSpec(
        "HbA1c", ("HbA1c (HPLC)", "HbA1c", "A1C"), "%",
        None, 5.7, "< 5.7", "< 5.7",
        multitier_display="Normal : < 5.7\nPrediabetes : 5.7 - 6.4\nDiabetes : >= 6.5",
        method="HPLC", panel="GLYCEMIC PROFILE",
    ),
    MarkerSpec(
        "Fasting Glucose", ("Fasting Glucose", "FBS", "Fasting Blood Sugar"), "mg/dL",
        70.0, 99.0, "70 - 99", "70 - 99",
        crit_low=50.0, crit_high=400.0, method="Hexokinase", panel="GLYCEMIC PROFILE",
        alt_unit="mmol/L", alt_factor=0.0555, alt_ref_display="3.9 - 5.5",
    ),
    MarkerSpec("Post-Prandial Glucose", ("PPBS", "2-Hour Post-Prandial Glucose"), "mg/dL", 70.0, 140.0, "< 140", "< 140", method="Hexokinase", panel="GLYCEMIC PROFILE"),
    MarkerSpec("Fasting Insulin", ("Fasting Insulin",), "uIU/mL", 2.6, 24.9, "2.6 - 24.9", "2.6 - 24.9", method="ECLIA", panel="GLYCEMIC PROFILE"),
    MarkerSpec("Urine Microalbumin", ("Urine Microalbumin", "Microalbumin"), "mg/L", None, 30.0, "< 30", "< 30", method="Immunoturbidimetry", panel="DIABETIC RENAL SCREEN"),
]

LIVER_SPECS = [
    MarkerSpec("ALT", ("SGPT", "ALT (SGPT)", "ALT"), "U/L", 7.0, 56.0, "7 - 56", "7 - 56", method="IFCC without P5P", panel="LIVER FUNCTION TEST"),
    MarkerSpec("AST", ("SGOT", "AST (SGOT)", "AST"), "U/L", 10.0, 40.0, "10 - 40", "10 - 40", method="IFCC without P5P", panel="LIVER FUNCTION TEST"),
    MarkerSpec("Alkaline Phosphatase", ("Alkaline Phosphatase", "ALP"), "U/L", 44.0, 147.0, "44 - 147", "44 - 147", method="PNPP-AMP", panel="LIVER FUNCTION TEST"),
    MarkerSpec("GGT", ("GGT", "Gamma-GT"), "U/L", 8.0, 61.0, "8 - 61", "8 - 61", method="Enzymatic", panel="LIVER FUNCTION TEST"),
    MarkerSpec("Total Bilirubin", ("Total Bilirubin", "Bilirubin Total"), "mg/dL", 0.2, 1.2, "0.2 - 1.2", "0.2 - 1.2", method="Diazo", panel="LIVER FUNCTION TEST"),
    MarkerSpec("Direct Bilirubin", ("Direct Bilirubin", "Conjugated Bilirubin"), "mg/dL", 0.0, 0.3, "0.0 - 0.3", "0.0 - 0.3", method="Diazo", panel="LIVER FUNCTION TEST"),
    MarkerSpec("Total Protein", ("Total Protein",), "g/dL", 6.3, 8.2, "6.3 - 8.2", "6.3 - 8.2", method="Biuret", panel="LIVER FUNCTION TEST"),
    MarkerSpec("Albumin", ("Serum Albumin", "Albumin"), "g/dL", 3.5, 5.2, "3.5 - 5.2", "3.5 - 5.2", method="BCG", panel="LIVER FUNCTION TEST"),
]

KIDNEY_SPECS = [
    MarkerSpec(
        "Creatinine", ("Serum Creatinine", "Creatinine"), "mg/dL",
        0.7, 1.3, "0.7 - 1.3", "0.7 - 1.3",
        female_low=0.5, female_high=1.1,
        sex_stratified_display="Male: 0.7 - 1.3\nFemale: 0.5 - 1.1",
        crit_high=5.0, method="Jaffe Kinetic", panel="RENAL FUNCTION",
    ),
    MarkerSpec("BUN (Blood Urea Nitrogen)", ("Urea", "BUN", "Blood Urea"), "mg/dL", 7.0, 22.0, "7 - 22", "7 - 22", method="Urease GLDH", panel="RENAL FUNCTION"),
    MarkerSpec("eGFR", ("eGFR", "Estimated GFR"), "mL/min/1.73m2", 60.0, None, ">= 60", ">= 60", method="CKD-EPI 2021", panel="RENAL FUNCTION"),
    MarkerSpec("Uric Acid", ("Uric Acid", "Serum Uric Acid"), "mg/dL", 3.5, 7.2, "3.5 - 7.2", "3.5 - 7.2", female_low=2.6, female_high=6.0, method="Uricase", panel="RENAL FUNCTION"),
    MarkerSpec("Sodium", ("Sodium", "Na+"), "mEq/L", 136.0, 145.0, "136 - 145", "136 - 145", crit_low=125.0, crit_high=155.0, method="ISE Direct", panel="ELECTROLYTES"),
    MarkerSpec("Potassium", ("Potassium", "K+"), "mEq/L", 3.5, 5.1, "3.5 - 5.1", "3.5 - 5.1", crit_low=2.8, crit_high=6.0, method="ISE Direct", panel="ELECTROLYTES"),
    MarkerSpec("Chloride", ("Chloride", "Cl-"), "mEq/L", 98.0, 107.0, "98 - 107", "98 - 107", method="ISE Direct", panel="ELECTROLYTES"),
    MarkerSpec("Calcium", ("Serum Calcium", "Calcium Total"), "mg/dL", 8.6, 10.2, "8.6 - 10.2", "8.6 - 10.2", method="Arsenazo III", panel="ELECTROLYTES"),
]

VITAMINS_SPECS = [
    MarkerSpec("Vitamin D", ("25-OH Vitamin D", "Vitamin D"), "ng/mL", 30.0, 100.0, "30 - 100", "30 - 100", method="CMIA", panel="VITAMIN & IRON PANEL"),
    MarkerSpec("Vitamin B12", ("Vitamin B12", "Vit B12"), "pg/mL", 200.0, 900.0, "200 - 900", "200 - 900", method="CLIA", panel="VITAMIN & IRON PANEL"),
    MarkerSpec("Folate", ("Serum Folate", "Folic Acid"), "ng/mL", 3.1, 17.5, "3.1 - 17.5", "3.1 - 17.5", method="CLIA", panel="VITAMIN & IRON PANEL"),
    MarkerSpec("Ferritin", ("Serum Ferritin", "Ferritin"), "ng/mL", 20.0, 300.0, "20 - 300", "20 - 300", female_low=15.0, female_high=150.0, method="CLIA", panel="IRON STUDIES"),
    MarkerSpec("Serum Iron", ("Serum Iron", "Iron"), "ug/dL", 60.0, 170.0, "60 - 170", "60 - 170", method="Ferrozine", panel="IRON STUDIES"),
    MarkerSpec("TIBC", ("TIBC", "Total Iron Binding Capacity"), "ug/dL", 250.0, 450.0, "250 - 450", "250 - 450", method="Colorimetric", panel="IRON STUDIES"),
]

COAG_CARDIAC_SPECS = [
    MarkerSpec("Prothrombin Time", ("Prothrombin Time", "Patient PT"), "sec", 11.0, 13.5, "11.0 - 13.5", "11.0 - 13.5", method="Photo-optical Clot", panel="COAGULATION PROFILE"),
    MarkerSpec("INR", ("INR",), "", 0.8, 1.2, "0.8 - 1.2", "0.8 - 1.2", crit_high=5.0, method="Calculated", panel="COAGULATION PROFILE"),
    MarkerSpec("aPTT", ("aPTT", "APTT"), "sec", 25.0, 35.0, "25 - 35", "25 - 35", method="Clot Detection", panel="COAGULATION PROFILE"),
    MarkerSpec("D-Dimer", ("D-Dimer", "D-Dimer Test"), "ug/mL FEU", 0.0, 0.5, "0 - 0.5", "0 - 0.5", method="Latex Immunoturbidimetry", panel="COAGULATION PROFILE"),
    MarkerSpec("hs-CRP", ("High-Sensitivity CRP", "hs-CRP"), "mg/L", None, 3.0, "< 3.0", "< 3.0", method="Nephelometry", panel="INFLAMMATORY & CARDIAC"),
    MarkerSpec("ESR", ("ESR (Westergren)", "ESR"), "mm/hr", 0.0, 15.0, "0 - 15", "0 - 15", female_low=0.0, female_high=20.0, method="Westergren", panel="INFLAMMATORY & CARDIAC"),
    MarkerSpec("Troponin I", ("Troponin I", "High-Sensitivity Troponin I"), "ng/L", None, 14.0, "< 14", "< 14", crit_high=100.0, method="CMIA", panel="INFLAMMATORY & CARDIAC"),
]

IMMUNOLOGY_SPECS = [
    MarkerSpec("Hepatitis B Surface Antigen", ("HBs Antigen", "HBsAg"), "", qualitative_normal="Negative", qualitative_abnormal=("Reactive", "Positive"), ref_display="Negative", gold_ref="Negative", method="ECLIA", panel="INFECTIOUS SEROLOGY"),
    MarkerSpec("Hepatitis C Antibody", ("Anti-HCV Antibody", "HCV Antibody"), "", qualitative_normal="Non-Reactive", qualitative_abnormal=("Reactive", "Positive"), ref_display="Non-Reactive", gold_ref="Non-Reactive", method="CMIA", panel="INFECTIOUS SEROLOGY"),
    MarkerSpec("HIV 1/2 Screen", ("HIV 1/2 Ag/Ab Combo",), "", qualitative_normal="Non-Reactive", qualitative_abnormal=("Reactive",), ref_display="Non-Reactive", gold_ref="Non-Reactive", method="4th Gen ELISA", panel="INFECTIOUS SEROLOGY"),
    MarkerSpec("Anti-Smooth Muscle Antibody", ("Anti Smooth Muscle Antibody (ASMA)", "ASMA"), "", qualitative_normal="Negative", qualitative_abnormal=("Positive 1/20", "Positive 1/40"), ref_display="Negative", gold_ref="Negative", method="Indirect Immunofluorescence", panel="AUTOIMMUNE SEROLOGY"),
    MarkerSpec("ANA Screen", ("Antinuclear Antibody (ANA)",), "", qualitative_normal="Negative", qualitative_abnormal=("Positive 1/80", "Positive"), ref_display="Negative", gold_ref="Negative", method="IFA HEp-2", panel="AUTOIMMUNE SEROLOGY"),
    MarkerSpec("Rheumatoid Factor", ("Rheumatoid Factor", "RF"), "IU/mL", None, 14.0, "< 14", "< 14", method="Turbidimetry", panel="AUTOIMMUNE SEROLOGY"),
]

STOOL_SPECS = [
    MarkerSpec("H. pylori Stool Antigen", ("H. pylori Ag In Stool", "H. pylori Stool Antigen"), "", qualitative_normal="Negative", qualitative_abnormal=("Positive", "Detected"), ref_display="Negative", gold_ref="Negative", method="Immunochromatography", panel="STOOL & MICROBIOLOGY"),
    MarkerSpec("Stool Occult Blood", ("Stool Occult Blood (FOBT)", "Occult Blood"), "", qualitative_normal="Negative", qualitative_abnormal=("Positive",), ref_display="Negative", gold_ref="Negative", method="Immunochemical", panel="STOOL & MICROBIOLOGY"),
    MarkerSpec("Fecal Calprotectin", ("Fecal Calprotectin",), "ug/g", None, 50.0, "< 50", "< 50", method="ELISA", panel="STOOL & MICROBIOLOGY"),
    MarkerSpec("Stool Ova & Parasites", ("Stool Ova & Parasites",), "", qualitative_normal="Absent", qualitative_abnormal=("Present", "Detected"), ref_display="Absent", gold_ref="Absent", method="Wet Mount Microscopy", panel="STOOL & MICROBIOLOGY"),
]

CATEGORY_SPECS: dict[str, list[MarkerSpec]] = {
    "cbc_differential": CBC_SPECS,
    "urinalysis": URINE_SPECS,
    "thyroid_panel": THYROID_SPECS,
    "lipid_panel": LIPID_SPECS,
    "diabetes_panel": DIABETES_SPECS,
    "liver_function": LIVER_SPECS,
    "kidney_electrolytes": KIDNEY_SPECS,
    "vitamins_iron": VITAMINS_SPECS,
    "coagulation_cardiac": COAG_CARDIAC_SPECS,
    "immunology_serology": IMMUNOLOGY_SPECS,
    "stool_microbiology": STOOL_SPECS,
}


def _gen_patient(rng: random.Random, idx: int) -> dict[str, Any]:
    sex = rng.choice(["Male", "Female"])
    age = rng.randint(19, 82)
    birth_year = 2026 - age
    dob = f"{birth_year:04d}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    first = rng.choice(_FIRST_NAMES)
    last = rng.choice(_LAST_NAMES)
    name = f"{first} {last}"
    prefix = rng.choice(["MH", "CP", "APX", "LB", "ELN"])
    mrn = f"{prefix}-{100000 + idx * 137 + rng.randint(1, 99)}"
    if rng.random() < 0.45:
        phone = f"+91-{rng.randint(91000, 99999)}-{rng.randint(10000, 99999)}"
    else:
        phone = f"({rng.randint(201, 989)}) {rng.randint(200, 999)}-{rng.randint(1000, 9999)}"
    email = f"{first.lower()}.{last.lower()}{idx}@example.org"
    doctor = rng.choice(_DOC_NAMES)
    address = f"{rng.randint(10, 999)} {rng.choice(_STREETS)}, {rng.choice(_CITIES)}"
    return {
        "name": name,
        "sex": sex,
        "age": age,
        "dob": dob,
        "mrn": mrn,
        "phone": phone,
        "email": email,
        "physician": doctor,
        "address": address,
    }


def _round_like(val: float, ref_a: float | None, ref_b: float | None) -> float:
    nums = [n for n in (ref_a, ref_b) if n is not None]
    if any(abs(n) >= 1000 for n in nums) or val >= 1000:
        return float(round(val))
    if any(n != round(n) for n in nums) or abs(val) < 20:
        return round(val, 2)
    return round(val, 1)


def _sample_spec_rows(
    rng: random.Random,
    spec: MarkerSpec,
    patient_sex: str,
    healthy_only: bool,
    force_critical: bool,
    force_missing_ref: bool,
    include_prev: bool,
    use_alias: bool,
    use_alt_unit: bool,
    use_multitier: bool,
    use_sex_stratified: bool,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build 1 (or 2 for dual CBC diff) gold+display rows and track edge tags."""
    tags: list[str] = []
    raw_name = rng.choice(spec.aliases) if use_alias else spec.aliases[0]
    if raw_name != spec.canonical_name:
        tags.append("regional_aliases")

    # Qualitative analyte branch
    if spec.qualitative_normal is not None:
        tags.append("qualitative_results")
        is_abn = (not healthy_only) and rng.random() < 0.40
        v_text = rng.choice(spec.qualitative_abnormal) if is_abn else spec.qualitative_normal
        if force_missing_ref:
            ref_disp, gold_ref, flag = "--", None, "UNKNOWN"
            tags.append("missing_ref_range_unknown")
        else:
            ref_disp, gold_ref = spec.ref_display, spec.gold_ref
            flag = "HIGH" if is_abn else "NORMAL"
        prev_disp = spec.qualitative_normal if include_prev else ""
        return (
            [
                {
                    "raw_name": raw_name,
                    "canonical_name": spec.canonical_name,
                    "value": None,
                    "value_text": v_text,
                    "display_val": v_text,
                    "unit": spec.unit,
                    "ref_display": ref_disp,
                    "gold_ref": gold_ref,
                    "flag": flag,
                    "is_critical": False,
                    "prev_display": prev_disp,
                    "method": spec.method,
                    "panel": spec.panel,
                }
            ],
            tags,
        )

    # Numeric analyte branch
    low = spec.female_low if (patient_sex == "Female" and spec.female_low is not None) else spec.normal_low
    high = spec.female_high if (patient_sex == "Female" and spec.female_high is not None) else spec.normal_high
    unit = spec.unit
    ref_disp = spec.ref_display
    gold_ref = spec.gold_ref
    crit_low, crit_high = spec.crit_low, spec.crit_high
    factor = 1.0

    if use_alt_unit and spec.alt_unit:
        unit = spec.alt_unit
        factor = spec.alt_factor
        ref_disp = spec.alt_ref_display or ref_disp
        gold_ref = spec.alt_ref_display or gold_ref
        if spec.alt_crit_low is not None:
            crit_low = spec.alt_crit_low
        if spec.alt_crit_high is not None:
            crit_high = spec.alt_crit_high
        low = low * factor if low is not None else None
        high = high * factor if high is not None else None
        tags.append("unit_and_comma_traps")
    elif use_sex_stratified and spec.sex_stratified_display:
        ref_disp = spec.sex_stratified_display
        gold_ref = f"{low:g} - {high:g}"
        tags.append("sex_stratified_range")
    elif use_multitier and spec.multitier_display:
        ref_disp = spec.multitier_display
        gold_ref = spec.gold_ref
        tags.append("multi_tier_lipids")
    elif patient_sex == "Female" and (spec.female_low is not None or spec.female_high is not None):
        gold_ref = f"{low:g} - {high:g}"
        ref_disp = gold_ref

    if any(tok in ref_disp.lower() for tok in ("<", ">", "up to")):
        tags.append("one_sided_or_upto_bound")

    # Pick numeric value (normal, abnormal, or panic critical)
    if force_critical and (crit_low is not None or crit_high is not None):
        tags.append("critical_panic_value")
        if crit_low is not None and (crit_high is None or rng.random() < 0.55):
            val = _round_like(crit_low * rng.uniform(0.75, 0.92), low, high)
            flag = "CRITICAL_LOW"
        else:
            assert crit_high is not None
            val = _round_like(crit_high * rng.uniform(1.06, 1.25), low, high)
            flag = "CRITICAL_HIGH"
    else:
        make_abn = (not healthy_only) and rng.random() < 0.35
        if make_abn and (low is not None or high is not None):
            go_low = low is not None and (high is None or (low > 0 and rng.random() < 0.45))
            if go_low and low is not None:
                val = _round_like(max(0.1, low * rng.uniform(0.68, 0.92)), low, high)
                if crit_low is not None and val < crit_low:
                    val = _round_like(crit_low + (low - crit_low) * 0.4, low, high)
                flag = "LOW"
            else:
                base_hi = high if high is not None else (low or 10.0)
                val = _round_like(base_hi * rng.uniform(1.12, 1.48), low, high)
                if crit_high is not None and val > crit_high:
                    val = _round_like(base_hi + (crit_high - base_hi) * 0.35, low, high)
                flag = "HIGH"
        else:
            lo_b = low if low is not None else max(1.0, (high or 10.0) * 0.45)
            hi_b = high if high is not None else lo_b * 1.45
            val = _round_like(rng.uniform(lo_b * 1.03, hi_b * 0.97), low, high)
            flag = "NORMAL"

    if force_missing_ref:
        ref_disp = "--"
        gold_ref_val: str | None = None
        if flag not in ("CRITICAL_LOW", "CRITICAL_HIGH"):
            flag = "UNKNOWN"
        tags.append("missing_ref_range_unknown")
    else:
        gold_ref_val = gold_ref

    val_str = f"{int(val)}" if float(val).is_integer() else f"{val:g}"
    if flag != "NORMAL" and rng.random() < 0.25:
        suffix = "*" if rng.random() < 0.5 else (" H" if "HIGH" in flag else " L")
        display_val = f"{val_str}{suffix}"
        tags.append("unit_and_comma_traps")
    else:
        display_val = val_str

    prev_disp = ""
    if include_prev:
        prev_val = _round_like(val * rng.uniform(0.88, 1.12), low, high)
        prev_disp = f"{int(prev_val)}" if float(prev_val).is_integer() else f"{prev_val:g}"

    rows = [
        {
            "raw_name": f"{raw_name} (%)" if spec.is_differential_pct else raw_name,
            "canonical_name": f"{spec.canonical_name} (%)" if spec.is_differential_pct else spec.canonical_name,
            "value": float(val),
            "value_text": None,
            "display_val": display_val,
            "unit": unit,
            "ref_display": ref_disp,
            "gold_ref": gold_ref_val,
            "flag": flag,
            "is_critical": flag in ("CRITICAL_LOW", "CRITICAL_HIGH"),
            "prev_display": prev_disp,
            "method": spec.method,
            "panel": spec.panel,
        }
    ]

    # Dual-column CBC differential absolute row
    if spec.is_differential_pct:
        tags.append("dual_column_cbc_diff")
        abs_abn = (not healthy_only) and rng.random() < 0.28
        if abs_abn:
            if rng.random() < 0.5 and spec.abs_low > 0:
                abs_val = round(spec.abs_low * rng.uniform(0.65, 0.90), 2)
                abs_flag = "LOW"
            else:
                abs_val = round(spec.abs_high * rng.uniform(1.12, 1.38), 2)
                abs_flag = "HIGH"
        else:
            abs_val = round(rng.uniform(max(0.05, spec.abs_low * 1.05), spec.abs_high * 0.95), 2)
            abs_flag = "NORMAL"
        abs_prev = round(abs_val * rng.uniform(0.85, 1.15), 2) if include_prev else None
        rows.append(
            {
                "raw_name": f"{raw_name} (Absolute)",
                "canonical_name": f"{spec.canonical_name} (Absolute)",
                "value": float(abs_val),
                "value_text": None,
                "display_val": f"{abs_val:g}",
                "unit": "x10^3/uL",
                "ref_display": spec.abs_ref_display,
                "gold_ref": spec.abs_ref_display,
                "flag": abs_flag,
                "is_critical": False,
                "prev_display": f"{abs_prev:g}" if abs_prev is not None else "",
                "method": spec.method,
                "panel": spec.panel,
                "_paired_pct_idx": 0,
            }
        )

    return rows, tags


def _build_scenario(rng: random.Random, idx: int) -> dict[str, Any]:
    """Generate one parametric report blueprint across formats, specialties, and edge cases."""
    if idx <= 90:
        input_type = "digital_pdf"
        ext = ".pdf"
    elif idx <= 170:
        input_type = "scanned_pdf"
        ext = ".pdf"
    else:
        input_type = "image"
        ext = ".png" if idx % 4 == 0 else ".jpg"

    source_file = f"adv_{idx:03d}{ext}"
    category = LAB_CATEGORIES[(idx - 1) % len(LAB_CATEGORIES)]
    template_id = TEMPLATE_IDS[(idx - 1) % len(TEMPLATE_IDS)]
    patient = _gen_patient(rng, idx)

    healthy_only = idx % 10 == 0
    is_single_test = (not healthy_only) and category in ("immunology_serology", "stool_microbiology", "diabetes_panel") and idx % 23 == 0
    force_critical = (not healthy_only) and (not is_single_test) and (idx % 9 == 3)
    include_prev = template_id == "template_prev_result" or (idx % 7 == 0 and not is_single_test)
    include_methods = template_id in ("template_lal_panel", "template_multitier_footnotes") or idx % 5 == 0
    force_missing_ref = (not healthy_only) and (idx % 14 == 2)

    edge_tags: set[str] = {"pii_header"}
    if healthy_only:
        edge_tags.add("healthy_all_normal")
    if is_single_test:
        edge_tags.add("single_test_report")
    if include_prev:
        edge_tags.add("previous_result_column")
    if include_methods:
        edge_tags.add("method_and_footnotes")
    if template_id == "template_bilingual_header":
        edge_tags.add("bilingual_header")

    if category == "comprehensive_checkup":
        chosen_specs = (
            CBC_SPECS[:9]
            + LIPID_SPECS[:4]
            + DIABETES_SPECS[:2]
            + LIVER_SPECS[:4]
            + KIDNEY_SPECS[:5]
            + THYROID_SPECS[:2]
            + VITAMINS_SPECS[:2]
        )
        edge_tags.add("multi_page_panel")
    elif is_single_test:
        chosen_specs = [rng.choice(CATEGORY_SPECS[category])]
    else:
        pool = CATEGORY_SPECS[category]
        k = len(pool) if category in ("cbc_differential", "urinalysis") else min(len(pool), rng.randint(4, len(pool)))
        chosen_specs = pool[:k]

    crit_candidates = [i for i, s in enumerate(chosen_specs) if s.crit_low is not None or s.crit_high is not None]
    crit_target_idx = rng.choice(crit_candidates) if (force_critical and crit_candidates) else -1
    missing_ref_idx = len(chosen_specs) - 1 if force_missing_ref else -1

    all_rows: list[dict[str, Any]] = []
    for s_idx, spec in enumerate(chosen_specs):
        rows, r_tags = _sample_spec_rows(
            rng=rng,
            spec=spec,
            patient_sex=patient["sex"],
            healthy_only=healthy_only,
            force_critical=(s_idx == crit_target_idx),
            force_missing_ref=(s_idx == missing_ref_idx),
            include_prev=include_prev,
            use_alias=(idx % 2 == 1),
            use_alt_unit=(idx % 3 == 0),
            use_multitier=(template_id == "template_multitier_footnotes" or category == "lipid_panel" or idx % 4 == 1),
            use_sex_stratified=(idx % 4 == 2),
        )
        all_rows.extend(rows)
        edge_tags.update(r_tags)

    exif_rotated = input_type == "image" and ext == ".jpg" and (idx % 8 == 3)
    severe_degradation = idx in (105, 148, 188, 219, 244)
    if exif_rotated:
        edge_tags.add("exif_rotated")
    if severe_degradation:
        edge_tags.add("severe_degradation")

    if severe_degradation or len(edge_tags) >= 6 or input_type != "digital_pdf":
        difficulty = "hard" if (len(edge_tags) >= 5 or input_type != "digital_pdf") else "medium"
    else:
        difficulty = "easy" if len(edge_tags) <= 2 else "medium"

    return {
        "idx": idx,
        "source_file": source_file,
        "input_type": input_type,
        "ext": ext,
        "lab_category": category,
        "template_id": template_id,
        "difficulty": difficulty,
        "edge_case_tags": sorted(edge_tags),
        "patient": patient,
        "include_prev": include_prev,
        "include_methods": include_methods,
        "exif_rotated": exif_rotated,
        "severe_degradation": severe_degradation,
        "rows": all_rows,
    }


def _render_report_pdf(pdf_path: Path, sc: dict[str, Any]) -> None:
    """Render structured scenario to a ReportLab PDF using one of 6 diagnostic lab layouts."""
    styles = getSampleStyleSheet()
    tid = sc["template_id"]
    lab_name = _LAB_NAMES[tid]
    p = sc["patient"]

    accent_hex = {
        "template_metro_grid": "#1B365D",
        "template_lal_panel": "#0F5257",
        "template_borderless_swapped": "#2E2E2E",
        "template_prev_result": "#37474F",
        "template_multitier_footnotes": "#4A148C",
        "template_bilingual_header": "#0D47A1",
    }[tid]

    title_style = ParagraphStyle("Title", parent=styles["Heading1"], fontSize=13.5, textColor=colors.HexColor(accent_hex))
    meta_style = ParagraphStyle("Meta", parent=styles["Normal"], fontSize=8.5, leading=11.5)
    cell_style = ParagraphStyle("Cell", parent=styles["Normal"], fontSize=8.0, leading=10.0)
    note_style = ParagraphStyle("Note", parent=styles["Normal"], fontSize=7.5, leading=10.0, textColor=colors.HexColor("#444444"))

    story: list[Any] = []
    if tid == "template_bilingual_header":
        story.append(Paragraph(f"<b>{lab_name}</b> | Laboratorio Clinico / Clinical Diagnostics", title_style))
        story.append(Spacer(1, 0.08 * inch))
        story.append(Paragraph(f"Nombre / Patient Name: {p['name']}   |   Edad/Sexo: {p['age']}Y / {p['sex']}", meta_style))
        story.append(Paragraph(f"Fecha Nac / DOB: {p['dob']}   |   ID/MRN: {p['mrn']}", meta_style))
        story.append(Paragraph(f"Medico / Referring Physician: {p['physician']}   |   Tel: {p['phone']}", meta_style))
        story.append(Paragraph(f"Correo / Email: {p['email']}   |   Dir: {p['address']}", meta_style))
    else:
        story.append(Paragraph(f"<b>{lab_name}</b> - Laboratory Report ({sc['lab_category'].replace('_', ' ').title()})", title_style))
        story.append(Spacer(1, 0.08 * inch))
        story.append(Paragraph(f"Patient Name: {p['name']}   Age / Sex: {p['age']}Y / {p['sex']}   DOB: {p['dob']}", meta_style))
        story.append(Paragraph(f"MRN: {p['mrn']}   Phone: {p['phone']}   Email: {p['email']}", meta_style))
        story.append(Paragraph(f"Ordering Physician: {p['physician']}   Address: {p['address']}", meta_style))
    story.append(Spacer(1, 0.14 * inch))

    # Build table headers and rows depending on layout template
    rows = sc["rows"]
    include_prev = sc["include_prev"]
    swapped = tid == "template_borderless_swapped"

    if include_prev:
        headers = ["Test Name", "Observed Value", "Previous Result", "Unit", "Reference Interval"]
        col_widths = [155, 80, 75, 70, 125]
    elif swapped:
        headers = ["Investigation", "Value", "Reference Range", "Unit"]
        col_widths = [170, 80, 155, 95]
    elif tid == "template_metro_grid":
        headers = ["Test Name", "Result", "Units", "Reference Interval", "Flag"]
        col_widths = [155, 70, 75, 135, 65]
    else:
        headers = ["Parameter", "Observed Value", "Unit", "Biological Reference Range"]
        col_widths = [165, 85, 80, 175]

    data: list[list[Any]] = [headers]
    subheader_rows: list[int] = []
    current_panel = None

    i = 0
    while i < len(rows):
        r = rows[i]
        # Panel subheader banner
        if tid in ("template_lal_panel", "template_prev_result", "template_multitier_footnotes") and r["panel"] != current_panel:
            current_panel = r["panel"]
            subheader_rows.append(len(data))
            data.append([Paragraph(f"<b>{current_panel}</b>", cell_style), *[""] * (len(headers) - 1)])

        label = r["raw_name"]
        if sc["include_methods"]:
            label_html = f"{r['raw_name']}<br/><font size=6.8 color='#555555'>Method: {r['method']}</font>"
            name_cell: Any = Paragraph(label_html, cell_style)
        else:
            name_cell = Paragraph(label, cell_style)

        ref_html = (r["ref_display"] or "--").replace("\n", "<br/>")
        ref_cell: Any = Paragraph(ref_html, cell_style)

        if include_prev:
            data.append([name_cell, r["display_val"], r["prev_display"], r["unit"], ref_cell])
        elif swapped:
            data.append([name_cell, r["display_val"], ref_cell, r["unit"]])
        elif tid == "template_metro_grid":
            raw_flag = "ABNORMAL" if r["flag"] not in ("NORMAL", "UNKNOWN") else r["flag"]
            data.append([name_cell, r["display_val"], r["unit"], ref_cell, raw_flag])
        else:
            data.append([name_cell, r["display_val"], r["unit"], ref_cell])
        i += 1

    table = Table(data, colWidths=col_widths, repeatRows=1)
    style_cmds: list[Any] = [
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 4.5),
    ]
    if swapped:
        style_cmds.extend([
            ("LINEABOVE", (0, 0), (-1, 0), 1.0, colors.black),
            ("LINEBELOW", (0, 0), (-1, 0), 1.0, colors.black),
            ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.black),
        ])
    else:
        style_cmds.extend([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(accent_hex)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#B0BEC5")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F9FB")]),
        ])
    for row_idx in subheader_rows:
        style_cmds.extend([
            ("BACKGROUND", (0, row_idx), (-1, row_idx), colors.HexColor("#E8EEF2")),
            ("SPAN", (0, row_idx), (-1, row_idx)),
        ])

    table.setStyle(TableStyle(style_cmds))
    story.append(table)

    if sc["include_methods"]:
        story.append(Spacer(1, 0.14 * inch))
        story.append(Paragraph(
            "<b>N.B.:</b> Reference intervals may vary by age, sex, and analytical method. "
            "Interpret laboratory findings in conjunction with clinical symptoms.",
            note_style,
        ))

    SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        topMargin=0.45 * inch,
        bottomMargin=0.45 * inch,
        leftMargin=0.5 * inch,
        rightMargin=0.5 * inch,
    ).build(story)


def _degrade_page_image(
    img: Image.Image,
    rng: random.Random,
    np_rng: np.random.Generator,
    mode: str,
    severe: bool,
) -> Image.Image:
    """Apply realistic flatbed scanner or mobile-camera degradation using Pillow/NumPy."""
    rgb = img.convert("RGB")
    w, h = rgb.size

    if mode == "scanned_pdf":
        # Subtle warm/gray paper background + slight flatbed tilt + stamp + grain
        tint = Image.new("RGB", (w, h), (rng.randint(242, 250), rng.randint(240, 248), rng.randint(234, 244)))
        rgb = Image.blend(rgb, tint, alpha=0.14)
        angle = rng.uniform(-3.0, 3.0)
        rgb = rgb.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(244, 244, 240))
        draw = ImageDraw.Draw(rgb)
        draw.rectangle([w - 175, h - 75, w - 35, h - 35], outline=(160, 40, 40), width=2)
        draw.text((w - 160, h - 62), "LAB VERIFIED", fill=(160, 40, 40))
        noise_std = 14.0 if severe else 4.5
    else:
        # Mobile camera capture: slight rotation + diagonal lighting shadow gradient + noise
        angle = rng.uniform(-3.5, 3.5)
        rgb = rgb.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(225, 222, 215))
        grad = np.linspace(1.0, rng.uniform(0.76, 0.88), w, dtype=np.float32)[None, :, None]
        y_grad = np.linspace(1.0, rng.uniform(0.84, 0.94), h, dtype=np.float32)[:, None, None]
        arr = np.asarray(rgb, dtype=np.float32) * (grad * y_grad)
        rgb = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
        noise_std = 16.0 if severe else 5.5

    if severe:
        rgb = rgb.filter(ImageFilter.GaussianBlur(radius=1.6))
        rgb = ImageEnhance.Contrast(rgb).enhance(0.65)
    elif rng.random() < 0.5:
        rgb = rgb.filter(ImageFilter.GaussianBlur(radius=0.35))

    arr = np.asarray(rgb, dtype=np.float32)
    noise = np_rng.normal(0.0, noise_std, size=arr.shape).astype(np.float32)
    noisy = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8), mode="RGB")
    return noisy


def _pdf_to_scanned_pdf(
    src_pdf: Path,
    dst_pdf: Path,
    rng: random.Random,
    np_rng: np.random.Generator,
    severe: bool,
) -> None:
    """Rasterize every page of a digital PDF into noisy scanned images inside a zero-text PDF."""
    with fitz.open(src_pdf) as doc, fitz.open() as out_doc:
        for page in doc:
            pix = page.get_pixmap(dpi=135)
            pil_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            degraded = _degrade_page_image(pil_img, rng, np_rng, mode="scanned_pdf", severe=severe)
            buf = BytesIO()
            degraded.save(buf, format="JPEG", quality=78)
            new_page = out_doc.new_page(width=page.rect.width, height=page.rect.height)
            new_page.insert_image(new_page.rect, stream=buf.getvalue())
        out_doc.save(dst_pdf)


def _pdf_to_mobile_image(
    src_pdf: Path,
    dst_img: Path,
    rng: random.Random,
    np_rng: np.random.Generator,
    exif_rotated: bool,
    severe: bool,
) -> None:
    """Render PDF pages vertically (usually 1 page) into a mobile-photo .jpg/.png."""
    with fitz.open(src_pdf) as doc:
        page_imgs: list[Image.Image] = []
        for page in doc:
            pix = page.get_pixmap(dpi=145)
            pil_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            page_imgs.append(
                _degrade_page_image(pil_img, rng, np_rng, mode="image", severe=severe)
            )

    if len(page_imgs) == 1:
        combined = page_imgs[0]
    else:
        max_w = max(im.width for im in page_imgs)
        total_h = sum(im.height for im in page_imgs)
        combined = Image.new("RGB", (max_w, total_h), (245, 245, 245))
        y_off = 0
        for im in page_imgs:
            combined.paste(im, (0, y_off))
            y_off += im.height

    if dst_img.suffix.lower() == ".png":
        combined.save(dst_img, format="PNG", optimize=True)
    elif exif_rotated:
        # Store pixel grid rotated -90° with EXIF Orientation=6 so upright readers match visually
        rotated = combined.rotate(90, expand=True)
        exif = rotated.getexif()
        exif[274] = 6
        rotated.save(dst_img, format="JPEG", quality=rng.randint(65, 82), exif=exif.tobytes())
    else:
        quality = 45 if severe else rng.randint(68, 86)
        combined.save(dst_img, format="JPEG", quality=quality)


def _select_stratified_30(records: list[dict[str, Any]]) -> list[str]:
    """Select 30 balanced filenames: 10 per input_type, covering all 12 specialties + key edge cases."""
    chosen: list[str] = []
    used: set[str] = set()
    by_type = {
        t: [r for r in records if r["input_type"] == t]
        for t in ("digital_pdf", "scanned_pdf", "image")
    }

    # Ensure each category + severe_degradation + critical + qualitative are represented across 10 per format
    for t in ("digital_pdf", "scanned_pdf", "image"):
        pool = by_type[t]
        picked_for_type: list[dict[str, Any]] = []

        # 1. Include up to 1 severe_degradation if present in this format
        for r in pool:
            if "severe_degradation" in r["edge_case_tags"]:
                picked_for_type.append(r)
                break
        # 2. Include 1 critical panic report
        for r in pool:
            if r["source_file"] not in {x["source_file"] for x in picked_for_type} and "critical_panic_value" in r["edge_case_tags"]:
                picked_for_type.append(r)
                break
        # 3. Fill remaining slots prioritizing unseen categories across the whole set
        cat_counts = Counter(
            next(rec["lab_category"] for rec in records if rec["source_file"] == fn)
            for fn in chosen
        )
        for r in sorted(pool, key=lambda x: (cat_counts[x["lab_category"]], x["source_file"])):
            if len(picked_for_type) >= 10:
                break
            if r["source_file"] in {x["source_file"] for x in picked_for_type}:
                continue
            picked_for_type.append(r)
            cat_counts[r["lab_category"]] += 1

        for r in picked_for_type:
            if r["source_file"] not in used:
                chosen.append(r["source_file"])
                used.add(r["source_file"])

    return chosen


def generate_dataset(total_reports: int = 250) -> list[dict[str, Any]]:
    """Generate 250 adversarial lab reports and write gold_labels.json + stratified_eval_30.json."""
    rng = random.Random(RANDOM_SEED)
    np_rng = np.random.default_rng(RANDOM_SEED)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_pdf = OUT_DIR / "_tmp_render.pdf"
    gold_records: list[dict[str, Any]] = []

    for idx in range(1, total_reports + 1):
        sc = _build_scenario(rng, idx)
        out_path = OUT_DIR / sc["source_file"]

        if sc["input_type"] == "digital_pdf":
            _render_report_pdf(out_path, sc)
        elif sc["input_type"] == "scanned_pdf":
            _render_report_pdf(tmp_pdf, sc)
            _pdf_to_scanned_pdf(tmp_pdf, out_path, rng, np_rng, severe=sc["severe_degradation"])
        else:
            _render_report_pdf(tmp_pdf, sc)
            _pdf_to_mobile_image(
                tmp_pdf,
                out_path,
                rng,
                np_rng,
                exif_rotated=sc["exif_rotated"],
                severe=sc["severe_degradation"],
            )

        p = sc["patient"]
        pii_fields = [
            p["name"],
            p["dob"],
            p["mrn"],
            p["phone"],
            p["email"],
            p["physician"],
            p["physician"].replace("Dr. ", ""),
            p["address"],
        ]

        expected_results = [
            {
                "raw_name": r["raw_name"],
                "canonical_name": r["canonical_name"],
                "value": r["value"],
                "value_text": r["value_text"],
                "unit": r["unit"],
                "ref_range_raw": r["gold_ref"],
                "flag": r["flag"],
                "is_critical": r["is_critical"],
            }
            for r in sc["rows"]
        ]

        gold_records.append(
            {
                "source_file": sc["source_file"],
                "input_type": sc["input_type"],
                "lab_category": sc["lab_category"],
                "template_id": sc["template_id"],
                "difficulty": sc["difficulty"],
                "edge_case_tags": sc["edge_case_tags"],
                "patient_sex": p["sex"],
                "patient_age": p["age"],
                "pii_fields": pii_fields,
                "expected_results": expected_results,
            }
        )

    if tmp_pdf.exists():
        tmp_pdf.unlink()

    # Verify every single generated file exists on disk
    missing = [r["source_file"] for r in gold_records if not (OUT_DIR / r["source_file"]).exists()]
    if missing:
        raise RuntimeError(f"Missing generated report files: {missing[:5]}")

    gold_path = OUT_DIR / "gold_labels.json"
    gold_path.write_text(json.dumps(gold_records, indent=2), encoding="utf-8")

    stratified_30 = _select_stratified_30(gold_records)
    strat_path = OUT_DIR / "stratified_eval_30.json"
    strat_path.write_text(json.dumps(stratified_30, indent=2), encoding="utf-8")

    # Summary statistics
    by_type = Counter(r["input_type"] for r in gold_records)
    by_cat = Counter(r["lab_category"] for r in gold_records)
    by_diff = Counter(r["difficulty"] for r in gold_records)
    by_tag = Counter(tag for r in gold_records for tag in r["edge_case_tags"])
    total_markers = sum(len(r["expected_results"]) for r in gold_records)
    total_critical = sum(1 for r in gold_records for m in r["expected_results"] if m["is_critical"])

    print(f"\n=== Generated {len(gold_records)} Adversarial Lab Reports in {OUT_DIR} ===")
    print(f"Total Biomarker Gold Rows : {total_markers} (Critical panic rows: {total_critical})")
    print(f"Input Types               : {dict(by_type)}")
    print(f"Difficulty Split          : {dict(by_diff)}")
    print("\nCounts by Lab Category:")
    for cat, cnt in sorted(by_cat.items()):
        print(f"  - {cat:<24}: {cnt}")
    print("\nCounts by Edge-Case Tag:")
    for tag, cnt in sorted(by_tag.items()):
        print(f"  - {tag:<28}: {cnt}")
    print(f"\nSaved gold labels   : {gold_path}")
    print(f"Saved eval-30 index : {strat_path} ({len(stratified_30)} files)")
    return gold_records


if __name__ == "__main__":
    generate_dataset(250)
