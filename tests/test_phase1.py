"""Unit and integration tests for Phase 1 ingestion, PII redaction, rule engine, and pipeline."""

from src.config import settings
from src.extraction.rule_engine import (
    canonicalize_test_name,
    evaluate_flag,
    parse_reference_range,
)
from src.extraction.schemas import SeverityFlag
from src.ingestion.pii_redactor import redact_pii
from src.pipeline import run_phase1_pipeline


def test_pii_redactor_masks_all_phi_and_preserves_labs() -> None:
    sample_text = (
        "MetroHealth Diagnostics\n"
        "Patient Name: Aarav Mehta   DOB: 1991-06-14\n"
        "MRN: MH-104829   Phone: (555) 234-8910\n"
        "Ordering Physician: Dr. Evelyn Reed   Email: aarav.mehta@example.org\n"
        "Address: 412 Maple Ridge Rd, Austin, TX 78704\n"
        "SSN: 123-45-6789\n\n"
        "Test Name       Result   Units    Reference Interval\n"
        "HbA1c           6.1      %        4.0 - 5.6\n"
        "Vitamin B12     165      pg/mL    200.0 - 900.0\n"
        "Free T4         1.2      ng/dL    0.8 - 1.8\n"
        "Platelet Count  245000   /uL      150,000 - 450,000\n"
    )
    res = redact_pii(sample_text)

    for leaked in [
        "Aarav Mehta",
        "1991-06-14",
        "MH-104829",
        "(555) 234-8910",
        "Evelyn Reed",
        "aarav.mehta@example.org",
        "412 Maple Ridge",
        "123-45-6789",
    ]:
        assert leaked not in res.redacted_text

    # Biomarker names and lab values must remain intact
    for preserved in ["HbA1c", "Vitamin B12", "Free T4", "150,000 - 450,000", "245000"]:
        assert preserved in res.redacted_text
    assert res.total_redacted >= 7


def test_parse_reference_range() -> None:
    assert parse_reference_range("12.0 - 15.5") == (12.0, 15.5, None)
    assert parse_reference_range("12.0–15.5") == (12.0, 15.5, None)
    assert parse_reference_range("12.0 to 15.5") == (12.0, 15.5, None)
    assert parse_reference_range("150,000 - 450,000") == (150000.0, 450000.0, None)
    assert parse_reference_range("< 5.7") == (None, 5.7, "<")
    assert parse_reference_range("<= 150") == (None, 150.0, "<=")
    assert parse_reference_range("> 60") == (60.0, None, ">")
    assert parse_reference_range(">= 40") == (40.0, None, ">=")
    assert parse_reference_range("15% - 50%") == (15.0, 50.0, None)
    assert evaluate_flag("% OF IRON SATURATION", 10.0, "%", 15.0, 50.0) == SeverityFlag.LOW


def test_rule_engine_flags_and_critical_thresholds() -> None:
    # Standard intervals
    assert evaluate_flag("Hemoglobin", 10.4, "g/dL", 12.0, 15.5) == SeverityFlag.LOW
    assert evaluate_flag("Hemoglobin", 14.0, "g/dL", 12.0, 15.5) == SeverityFlag.NORMAL
    assert evaluate_flag("HbA1c", 6.2, "%", None, 5.7, "<") == SeverityFlag.HIGH
    assert evaluate_flag("eGFR", 72.0, "mL/min/1.73m2", 60.0, None, ">") == SeverityFlag.NORMAL

    # Critical bounds
    assert evaluate_flag("Hemoglobin", 6.4, "g/dL", 13.5, 17.5) == SeverityFlag.CRITICAL_LOW
    assert evaluate_flag("Potassium", 6.5, "mEq/L", 3.5, 5.1) == SeverityFlag.CRITICAL_HIGH
    assert evaluate_flag("Fasting Glucose", 435.0, "mg/dL", 70.0, 99.0) == SeverityFlag.CRITICAL_HIGH

    # Unit-aware Platelet Count check: 45 in 10^3/uL vs 45000 in /uL vs 185000 in /uL
    assert evaluate_flag("Platelet Count", 45.0, "10^3/uL", 150.0, 450.0) == SeverityFlag.CRITICAL_LOW
    assert evaluate_flag("Platelet Count", 45000.0, "/uL", 150000.0, 450000.0) == SeverityFlag.CRITICAL_LOW
    assert evaluate_flag("Platelet Count", 185000.0, "/uL", 150000.0, 450000.0) == SeverityFlag.NORMAL


def test_canonicalize_aliases() -> None:
    assert canonicalize_test_name("Hgb") == "Hemoglobin"
    assert canonicalize_test_name("SGPT") == "ALT"
    assert canonicalize_test_name("25-OH Vitamin D") == "Vitamin D"
    assert canonicalize_test_name("A1C") == "HbA1c"
    assert canonicalize_test_name("LDL-C") == "LDL Cholesterol"
    assert canonicalize_test_name("TLC") == "WBC Count"


def test_end_to_end_synthetic_reports() -> None:
    # Verify one report per visual layout (Template A, B, C)
    sample_cases = [
        ("report_03.pdf", "Daniel Brooks", ["Hemoglobin", "Platelet Count"]),
        ("report_06.pdf", "Nadia Patel", ["Potassium", "Creatinine"]),
        ("report_12.pdf", "Marcus Sterling", ["Platelet Count", "Potassium"]),
    ]

    for filename, patient_name, expected_criticals in sample_cases:
        pdf_path = settings.sample_reports_dir / filename
        redaction, report = run_phase1_pipeline(pdf_path, use_llm=False)

        assert patient_name not in redaction.redacted_text
        assert len(report.results) >= 5
        critical_names = {r.canonical_name for r in report.results if r.is_critical}
        for name in expected_criticals:
            assert name in critical_names
        assert len(report.critical_alerts) >= len(expected_criticals)
