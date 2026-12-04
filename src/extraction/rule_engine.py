"""Deterministic clinical rule engine for test canonicalization, range parsing, and flags.

LLMs should never perform arithmetic comparisons on patient lab values. All
Normal / Low / High / Critical evaluations happen deterministically here.
"""

import re
from src.extraction.schemas import LabReport, LabResult, SeverityFlag


# Canonical test name mapping covering 23+ common pathology biomarkers & aliases
TEST_ALIASES: dict[str, str] = {
    # Complete Blood Count (CBC)
    "hemoglobin": "Hemoglobin",
    "haemoglobin": "Hemoglobin",
    "hgb": "Hemoglobin",
    "hb": "Hemoglobin",
    "hemoglobin (hb)": "Hemoglobin",
    "wbc": "WBC Count",
    "wbc count": "WBC Count",
    "wbcs - total": "WBC Count",
    "wbcs total": "WBC Count",
    "total wbc count": "WBC Count",
    "wbc -total leucocytes count": "WBC Count",
    "wbc - total leucocytes count": "WBC Count",
    "total leucocytes count": "WBC Count",
    "white blood cell count": "WBC Count",
    "white blood cells": "WBC Count",
    "total leukocyte count": "WBC Count",
    "tlc": "WBC Count",
    "t.l.c": "WBC Count",
    "t.l.c.": "WBC Count",
    "leukocytes": "WBC Count",
    "rbc": "RBC Count",
    "rbc count": "RBC Count",
    "rbcs count": "RBC Count",
    "red blood cell count": "RBC Count",
    "red blood cells": "RBC Count",
    "red cell count": "RBC Count",
    "erythrocytes": "RBC Count",
    "hematocrit": "Hematocrit",
    "haematocrit": "Hematocrit",
    "hct": "Hematocrit",
    "pcv": "Hematocrit",
    "pcv (haematocrit)": "Hematocrit",
    "pcv (hematocrit)": "Hematocrit",
    "platelet count": "Platelet Count",
    "platelets": "Platelet Count",
    "plt": "Platelet Count",
    "thrombocytes": "Platelet Count",
    "mcv": "MCV",
    "mean corpuscular volume": "MCV",
    "mch": "MCH",
    "mean corpuscular hemoglobin": "MCH",
    "mean corpuscular haemoglobin": "MCH",
    "mchc": "MCHC",
    "mean corpuscular hb concentration": "MCHC",
    "mean corpuscular hemoglobin concentration": "MCHC",
    "mean corpuscular haemoglobin concentration": "MCHC",
    "rdw": "RDW",
    "red cell distribution width": "RDW",
    "red cell distribution width (rdw)": "RDW",
    "rdw-cv": "RDW",
    "rdwcv": "RDW",
    "rdw-sd": "RDW-SD",
    "rdwsd": "RDW-SD",
    "neutrophil": "Neutrophils",
    "lymphocyte": "Lymphocytes",
    "eosinophil": "Eosinophils",
    "basophil": "Basophils",
    "mpv": "MPV",
    "mean platelet volume": "MPV",
    "mean platelet volume (mpv)": "MPV",
    # Diabetes / Glycemic
    "hba1c": "HbA1c",
    "a1c": "HbA1c",
    "hemoglobin a1c": "HbA1c",
    "glycated hemoglobin": "HbA1c",
    "glycosylated hemoglobin": "HbA1c",
    "fasting glucose": "Fasting Glucose",
    "fbs": "Fasting Glucose",
    "fasting blood sugar": "Fasting Glucose",
    "fasting plasma glucose": "Fasting Glucose",
    "glucose, fasting": "Fasting Glucose",
    "blood glucose (fasting)": "Fasting Glucose",
    "glucose fasting": "Fasting Glucose",
    # Lipid Panel
    "total cholesterol": "Total Cholesterol",
    "cholesterol, total": "Total Cholesterol",
    "cholesterol total": "Total Cholesterol",
    "cholesterol - total": "Total Cholesterol",
    "cholesterol-total": "Total Cholesterol",
    "serum cholesterol": "Total Cholesterol",
    "ldl cholesterol": "LDL Cholesterol",
    "ldl": "LDL Cholesterol",
    "ldl-c": "LDL Cholesterol",
    "ldl cholesterol (calc)": "LDL Cholesterol",
    "low density lipoprotein": "LDL Cholesterol",
    "hdl cholesterol": "HDL Cholesterol",
    "hdl": "HDL Cholesterol",
    "hdl-c": "HDL Cholesterol",
    "high density lipoprotein": "HDL Cholesterol",
    "triglycerides": "Triglycerides",
    "tg": "Triglycerides",
    "trigs": "Triglycerides",
    "serum triglycerides": "Triglycerides",
    # Thyroid Panel
    "tsh": "TSH",
    "thyroid stimulating hormone": "TSH",
    "thyrotropin": "TSH",
    "tsh (3rd gen)": "TSH",
    "free t4": "Free T4",
    "ft4": "Free T4",
    "t4, free": "Free T4",
    "thyroxine, free": "Free T4",
    "free thyroxine": "Free T4",
    # Liver Function
    "alt": "ALT",
    "sgpt": "ALT",
    "alt (sgpt)": "ALT",
    "alanine aminotransferase": "ALT",
    "ast": "AST",
    "sgot": "AST",
    "ast (sgot)": "AST",
    "aspartate aminotransferase": "AST",
    # Kidney & Electrolytes
    "urea": "Urea",
    "blood urea": "Urea",
    "serum urea": "Urea",
    "urea, serum": "Urea",
    "bun": "BUN (Blood Urea Nitrogen)",
    "blood urea nitrogen": "BUN (Blood Urea Nitrogen)",
    "blood urea nitrogen (bun)": "BUN (Blood Urea Nitrogen)",
    "blood urea nitrogen (bun), serum": "BUN (Blood Urea Nitrogen)",
    "creatinine": "Creatinine",
    "serum creatinine": "Creatinine",
    "creatinine, serum": "Creatinine",
    "creat": "Creatinine",
    "urinary creatinine": "Urinary Creatinine",
    "urine creatinine": "Urinary Creatinine",
    "urinary albumin": "Urinary Albumin",
    "urine albumin": "Urinary Albumin",
    "albumin/creatinine ratio": "Urine Albumin/Creatinine Ratio",
    "albumin/ creatinine ratio": "Urine Albumin/Creatinine Ratio",
    "albumin creatinine ratio": "Urine Albumin/Creatinine Ratio",
    "acr": "Urine Albumin/Creatinine Ratio",
    "egfr": "eGFR",
    "estimated gfr": "eGFR",
    "gfr, estimated": "eGFR",
    "glomerular filtration rate": "eGFR",
    "potassium": "Potassium",
    "k+": "Potassium",
    "serum potassium": "Potassium",
    "potassium (k+)": "Potassium",
    "sodium": "Sodium",
    "na+": "Sodium",
    "serum sodium": "Sodium",
    "sodium (na+)": "Sodium",
    # Coagulation & Immunology / Microbiology
    "d-dimer": "D-Dimer",
    "d-dimer test": "D-Dimer",
    "d dimer": "D-Dimer",
    "inr": "INR",
    "prothrombin time": "Prothrombin Time",
    "patient prothrombin time": "Prothrombin Time",
    "hbs antigen": "Hepatitis B Surface Antigen",
    "hbsag": "Hepatitis B Surface Antigen",
    "hcv antibody": "Hepatitis C Antibody",
    "hcv ab": "Hepatitis C Antibody",
    "h. pylori ag in stool": "H. pylori Stool Antigen",
    "h. pylori ag": "H. pylori Stool Antigen",
    # Vitamins & Iron Studies
    "vitamin d": "Vitamin D",
    "25-oh vitamin d": "Vitamin D",
    "25 oh vitamin d": "Vitamin D",
    "25-oh vitamin d (d2+d3)": "Vitamin D",
    "25-hydroxyvitamin d": "Vitamin D",
    "25-hydroxy vitamin d": "Vitamin D",
    "vitamin d, 25-oh": "Vitamin D",
    "vitamin d (25-oh)": "Vitamin D",
    "vitamin d total": "Vitamin D",
    "25 oh cholecalciferol": "Vitamin D",
    "25-oh cholecalciferol": "Vitamin D",
    "25 oh cholecalciferol (d2+d3)": "Vitamin D",
    "25-oh cholecalciferol (d2+d3)": "Vitamin D",
    "cholecalciferol (d2+d3)": "Vitamin D",
    "vit d": "Vitamin D",
    "vitamin b12": "Vitamin B12",
    "vitamin b12 level": "Vitamin B12",
    "vitamin b-12": "Vitamin B12",
    "vitamin b - 12": "Vitamin B12",
    "vitamin b-12 level": "Vitamin B12",
    "vitamin b - 12 level": "Vitamin B12",
    "vit b12": "Vitamin B12",
    "b12": "Vitamin B12",
    "cobalamin": "Vitamin B12",
    "cyanocobalamin": "Vitamin B12",
    "ferritin": "Ferritin",
    "serum ferritin": "Ferritin",
    "serum iron": "Serum Iron",
    "iron": "Serum Iron",
    "iron, serum": "Serum Iron",
    "tibc": "TIBC",
    "tibc, serum": "TIBC",
    "total iron binding capacity": "TIBC",
    "total iron binding capacity (tibc)": "TIBC",
    "total iron binding capacity (tibc), serum": "TIBC",
    "uibc": "UIBC",
    "uibc, serum": "UIBC",
    "% of iron saturation": "Iron Saturation (%)",
    "iron saturation": "Iron Saturation (%)",
    "transferrin saturation": "Iron Saturation (%)",
    "non hdl cholesterol": "Non-HDL Cholesterol",
    "non hdl cholesterol, serum": "Non-HDL Cholesterol",
    "non-hdl cholesterol": "Non-HDL Cholesterol",
    "red cell distribution width cv": "RDW",
}


# Unit-aware critical alert cutoffs: canonical_name -> list of (unit_keys, low, high)
# `None` for unit_keys acts as a default when standard lab units apply.
CRITICAL_THRESHOLDS: dict[str, list[tuple[set[str] | None, float | None, float | None]]] = {
    "Hemoglobin": [({"g/dl"}, 7.0, 20.0)],
    "Potassium": [({"meq/l", "mmol/l"}, 2.8, 6.0)],
    "Sodium": [({"meq/l", "mmol/l"}, 125.0, 155.0)],
    "Fasting Glucose": [({"mg/dl"}, 50.0, 400.0)],
    "Platelet Count": [
        ({"10^3/ul", "k/ul", "x10^3/ul", "10^9/l"}, 50.0, 1000.0),
        ({"/ul", "cells/ul", "/mm3"}, 50000.0, 1000000.0),
    ],
    "WBC Count": [
        ({"10^3/ul", "k/ul", "x10^3/ul", "10^9/l"}, 2.0, 30.0),
        ({"/ul", "cells/ul", "/mm3"}, 2000.0, 30000.0),
    ],
    "Creatinine": [({"mg/dl"}, None, 5.0)],
    "INR": [(None, None, 5.0)],
    "Troponin I": [({"ng/l", "pg/ml"}, None, 100.0)],
}


def normalize_unit(unit: str | None) -> str:
    """Normalize display formatting of measurement units (e.g., µ -> u)."""
    if not unit:
        return ""
    cleaned = unit.strip()
    cleaned = cleaned.replace("\u00b5", "u").replace("\u03bc", "u").replace("\u00d7", "x")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def _unit_key(unit: str | None) -> str:
    """Return a canonical lowercase key for unit comparisons."""
    normalized = normalize_unit(unit).lower().replace(" ", "")
    normalized = normalized.replace("10*3", "10^3").replace("10*6", "10^6")
    return normalized


_SPECIMEN_COMPOUND_GUARD = (
    "urin",
    "stool",
    "ratio",
    "csf",
    "fluid",
    "semen",
    "sputum",
    "binding",
    "capacity",
    "tibc",
    "uibc",
    "saturation",
    "non hdl",
    "non-hdl",
    "vldl",
)
_MODIFIER_WORD_GUARD_RE = re.compile(r"\b(?:abs|absolute|sd|free)\b", re.IGNORECASE)


def canonicalize_test_name(raw_name: str) -> str:
    """Map raw test labels and clinical aliases to canonical biomarker names."""
    cleaned = re.sub(r"\s+", " ", raw_name).strip()
    key = cleaned.lower()
    if key in TEST_ALIASES:
        return TEST_ALIASES[key]

    # Strip trailing parenthetical method hints unless it changes scale/type (Abs, %, SD)
    stripped = re.sub(r"\s*\([^)]*\)\s*$", "", key).strip()
    if stripped in TEST_ALIASES and not re.search(
        r"\(\s*(?:abs|absolute|%|sd)\s*\)\s*$", key, re.IGNORECASE
    ):
        return TEST_ALIASES[stripped]

    # Substring containment fallback for verbose headers (guard against specimen/compound cross-mapping)
    key_mods = set(_MODIFIER_WORD_GUARD_RE.findall(key))
    for alias in sorted(TEST_ALIASES.keys(), key=len, reverse=True):
        if len(alias) >= 4 and re.search(rf"\b{re.escape(alias)}\b", key):
            if any(mod in key and mod not in alias for mod in _SPECIMEN_COMPOUND_GUARD):
                continue
            alias_mods = set(_MODIFIER_WORD_GUARD_RE.findall(alias))
            if any(m not in alias_mods for m in key_mods):
                continue
            return TEST_ALIASES[alias]

    return cleaned


_QUALITATIVE_NORMAL = {
    "negative",
    "non-reactive",
    "non reactive",
    "nonreactive",
    "absent",
    "nil",
    "normal",
    "not detected",
    "none",
    "normal trace",
    "normal traces",
    "n. trace",
}
_QUALITATIVE_ABNORMAL = {
    "positive",
    "reactive",
    "detected",
    "present",
    "trace",
    "+",
    "++",
    "+++",
    "++++",
    "1+",
    "2+",
    "3+",
    "4+",
    "small",
    "moderate",
    "large",
    "many",
    "few",
    "several",
    "numerous",
    "occasional",
}
_DESCRIPTIVE_NORMALS: dict[str, tuple[str, ...]] = {
    "yellow": ("yellow",),
    "clear": ("clear",),
    "clear - s.turbid": ("clear", "s.turbid", "slight turbid", "slightly turbid"),
    "aromatic": ("aromatic",),
    "acidic": ("acidic",),
    "brownish": ("brownish", "brown"),
}
_DESCRIPTIVE_ABNORMAL_WORDS = ("deep", "dark", "turbid", "cloudy", "alkaline", "foul", "red", "bloody")


def _contains_qualitative_term(text: str, term: str) -> bool:
    """Match qualitative terms safely, including standalone/parenthesized '+' dipstick grades."""
    if all(ch == "+" for ch in term) or term.endswith("+"):
        return bool(re.search(rf"(?<!\w)(?<!\+){re.escape(term)}(?!\w)(?!\+)", text))
    return bool(re.search(rf"\b{re.escape(term)}\b", text))


def _parse_single_range_segment(segment: str) -> tuple[float | None, float | None, str | None]:
    """Parse one contiguous reference range segment into `(low, high, operator)`."""
    cleaned = segment.strip()
    cleaned = cleaned.replace("\u2013", "-").replace("\u2014", "-")
    cleaned = cleaned.replace("\u2264", "<=").replace("\u2265", ">=")

    # "Up To X" / "Less Than X" upper bounds (skip ratio titers such as "Less than 1/80")
    up_or_less = re.search(
        r"\b(?:up\s+to|less\s+than)\s+(-?\d[\d,]*(?:\.\d+)?)(?!\s*/\s*\d)",
        cleaned,
        flags=re.IGNORECASE,
    )
    if up_or_less:
        op = "<" if "less" in up_or_less.group(0).lower() else "<="
        return None, float(up_or_less.group(1).replace(",", "")), op

    more_than = re.search(
        r"\b(?:more|greater)\s+than\s+(-?\d[\d,]*(?:\.\d+)?)(?!\s*/\s*\d)",
        cleaned,
        flags=re.IGNORECASE,
    )
    if more_than:
        return float(more_than.group(1).replace(",", "")), None, ">"

    # One-sided explicit operator: check first if no two-sided hyphen/to range appears before/independently
    two_sided = re.search(
        r"(-?\d[\d,]*(?:\.\d+)?)\s*%?\s*(?:-|to)\s*(-?\d[\d,]*(?:\.\d+)?)\s*%?",
        cleaned,
        flags=re.IGNORECASE,
    )
    one_sided = re.search(
        r"(<=|>=|<|>)\s*(-?\d[\d,]*(?:\.\d+)?)(?!\s*/\s*\d)",
        cleaned,
    )

    if one_sided and (not two_sided or one_sided.start() < two_sided.start()):
        op = one_sided.group(1)
        bound = float(one_sided.group(2).replace(",", ""))
        if op in ("<", "<="):
            return None, bound, op
        return bound, None, op

    if two_sided:
        low = float(two_sided.group(1).replace(",", ""))
        high = float(two_sided.group(2).replace(",", ""))
        return low, high, None

    if one_sided:
        op = one_sided.group(1)
        bound = float(one_sided.group(2).replace(",", ""))
        if op in ("<", "<="):
            return None, bound, op
        return bound, None, op

    return None, None, None


def parse_reference_range(
    range_str: str | None,
) -> tuple[float | None, float | None, str | None]:
    """Parse common clinical reference interval formats into numeric bounds.

    Supports:
    - Two-sided ranges: '12.0 - 15.5', '12.0–15.5', '12.0 to 15.5', '150,000 - 450,000'
    - One-sided upper/lower bounds: '< 5.7', '<= 5.7', '≤ 150', '> 60', '>= 40', 'Up To 6'
    - Multi-tier clinical intervals (prefers desirable/optimal/normal tier first)
    """
    if not range_str:
        return None, None, None

    segments = [seg.strip() for seg in re.split(r"[\n;]+", range_str) if seg.strip()]
    if len(segments) > 1:
        for seg in segments:
            low_seg = seg.lower()
            is_near_opt = "near optimal" in low_seg or "suboptimal" in low_seg
            if not is_near_opt and any(
                kw in low_seg for kw in ("desirable", "optimal", "normal")
            ):
                parsed = _parse_single_range_segment(seg)
                if parsed != (None, None, None):
                    return parsed
        for seg in segments:
            parsed = _parse_single_range_segment(seg)
            if parsed != (None, None, None):
                return parsed

    return _parse_single_range_segment(range_str)


def _evaluate_qualitative_flag(
    value_text: str | None,
    ref_range_raw: str | None = None,
) -> SeverityFlag:
    """Evaluate qualitative results such as 'Negative', 'Nil', '+', 'Many', or descriptive normals."""
    if not value_text or not ref_range_raw:
        return SeverityFlag.UNKNOWN

    val_low = re.sub(r"\s+", " ", value_text).strip().lower()
    ref_low = re.sub(r"\s+", " ", ref_range_raw).strip().lower()

    if val_low == ref_low:
        return SeverityFlag.NORMAL

    # Descriptive macroscopic states (e.g., Colour: Yellow/Deep Yellow, Aspect: Clear/Turbid, Acidic 6.0)
    if ref_low in _DESCRIPTIVE_NORMALS:
        allowed = _DESCRIPTIVE_NORMALS[ref_low]
        has_allowed = any(tok in val_low for tok in allowed)
        has_abn_mod = any(
            bad in val_low and bad not in allowed
            for bad in _DESCRIPTIVE_ABNORMAL_WORDS
        )
        if has_allowed and not has_abn_mod:
            return SeverityFlag.NORMAL
        return SeverityFlag.HIGH

    ref_expects_normal = any(
        _contains_qualitative_term(ref_low, term) for term in _QUALITATIVE_NORMAL
    )
    if not ref_expects_normal:
        return SeverityFlag.UNKNOWN

    if any(_contains_qualitative_term(val_low, term) for term in _QUALITATIVE_NORMAL):
        return SeverityFlag.NORMAL
    if any(_contains_qualitative_term(val_low, term) for term in _QUALITATIVE_ABNORMAL):
        return SeverityFlag.HIGH
    return SeverityFlag.UNKNOWN


def _evaluate_text_interval(
    value_text: str | None,
    ref_low: float | None,
    ref_high: float | None,
    ref_operator: str | None,
) -> SeverityFlag | None:
    """Evaluate microscopy intervals ('6-8', '10-15') or inequality text ('Over 100') against numeric bounds."""
    if not value_text or (ref_low is None and ref_high is None):
        return None
    cleaned = value_text.strip()

    range_m = re.match(
        r"^(-?\d[\d,]*(?:\.\d+)?)\s*(?:-|–|to)\s*(-?\d[\d,]*(?:\.\d+)?)$",
        cleaned,
        flags=re.IGNORECASE,
    )
    if range_m:
        lo_v = float(range_m.group(1).replace(",", ""))
        hi_v = float(range_m.group(2).replace(",", ""))
        if ref_high is not None and (
            hi_v > ref_high or (ref_operator == "<" and hi_v >= ref_high)
        ):
            return SeverityFlag.HIGH
        if ref_low is not None and (
            lo_v < ref_low or (ref_operator == ">" and lo_v <= ref_low)
        ):
            return SeverityFlag.LOW
        return SeverityFlag.NORMAL

    over_m = re.match(
        r"^(?:over|above|more\s+than|>|>=)\s*(-?\d[\d,]*(?:\.\d+)?)$",
        cleaned,
        flags=re.IGNORECASE,
    )
    if over_m:
        bound_v = float(over_m.group(1).replace(",", ""))
        if ref_high is not None and bound_v >= ref_high:
            return SeverityFlag.HIGH
    return None


def evaluate_flag(
    canonical_name: str,
    value: float | None,
    unit: str = "",
    ref_low: float | None = None,
    ref_high: float | None = None,
    ref_operator: str | None = None,
    value_text: str | None = None,
    ref_range_raw: str | None = None,
) -> SeverityFlag:
    """Compute deterministic SeverityFlag using critical cutoffs, reference bounds, or qualitative rules."""
    if value is None:
        interval_flag = _evaluate_text_interval(value_text, ref_low, ref_high, ref_operator)
        if interval_flag is not None:
            return interval_flag
        return _evaluate_qualitative_flag(value_text=value_text, ref_range_raw=ref_range_raw)

    ukey = _unit_key(unit)

    # 1. Check unit-aware life-critical cutoffs first
    for unit_keys, crit_low, crit_high in CRITICAL_THRESHOLDS.get(canonical_name, []):
        if unit_keys is None or not ukey or ukey in unit_keys:
            if crit_low is not None and value < crit_low:
                return SeverityFlag.CRITICAL_LOW
            if crit_high is not None and value > crit_high:
                return SeverityFlag.CRITICAL_HIGH
            # Only apply the matching unit entry if one matched
            if unit_keys is not None and ukey in unit_keys:
                break

    # 2. Check one-sided operator reference bounds
    if ref_operator == "<" and ref_high is not None:
        return SeverityFlag.NORMAL if value < ref_high else SeverityFlag.HIGH
    if ref_operator == "<=" and ref_high is not None:
        return SeverityFlag.NORMAL if value <= ref_high else SeverityFlag.HIGH
    if ref_operator == ">" and ref_low is not None:
        return SeverityFlag.NORMAL if value > ref_low else SeverityFlag.LOW
    if ref_operator == ">=" and ref_low is not None:
        return SeverityFlag.NORMAL if value >= ref_low else SeverityFlag.LOW

    # 3. Check standard two-sided interval
    if ref_low is not None and ref_high is not None:
        if value < ref_low:
            return SeverityFlag.LOW
        if value > ref_high:
            return SeverityFlag.HIGH
        return SeverityFlag.NORMAL

    if ref_low is not None and value < ref_low:
        return SeverityFlag.LOW
    if ref_high is not None and value > ref_high:
        return SeverityFlag.HIGH

    return SeverityFlag.UNKNOWN


def enrich_report(report: LabReport) -> LabReport:
    """Normalize test names/units, parse bounds, and recompute deterministic flags."""
    enriched_results: list[LabResult] = []
    critical_alerts: list[str] = []
    abnormal_count = 0

    for item in report.results:
        canonical = canonicalize_test_name(item.raw_name or item.canonical_name)
        unit = normalize_unit(item.unit)

        ref_low, ref_high, ref_op = item.ref_low, item.ref_high, item.ref_operator
        if ref_low is None and ref_high is None and item.ref_range_raw:
            ref_low, ref_high, ref_op = parse_reference_range(item.ref_range_raw)

        flag = evaluate_flag(
            canonical_name=canonical,
            value=item.value,
            unit=unit,
            ref_low=ref_low,
            ref_high=ref_high,
            ref_operator=ref_op,
            value_text=item.value_text,
            ref_range_raw=item.ref_range_raw,
        )
        is_critical = flag in (SeverityFlag.CRITICAL_LOW, SeverityFlag.CRITICAL_HIGH)
        if flag not in (SeverityFlag.NORMAL, SeverityFlag.UNKNOWN):
            abnormal_count += 1
        if is_critical:
            direction = "critically low" if flag == SeverityFlag.CRITICAL_LOW else "critically high"
            critical_alerts.append(
                f"{canonical}: {item.display_value} {unit} is {direction} — seek urgent medical review."
            )

        enriched_results.append(
            LabResult(
                raw_name=item.raw_name,
                canonical_name=canonical,
                value=item.value,
                value_text=item.value_text,
                unit=unit,
                ref_range_raw=item.ref_range_raw,
                ref_low=ref_low,
                ref_high=ref_high,
                ref_operator=ref_op,
                flag=flag,
                is_critical=is_critical,
            )
        )

    return LabReport(
        source_file=report.source_file,
        results=enriched_results,
        critical_alerts=critical_alerts,
        abnormal_count=abnormal_count,
        extractor_used=report.extractor_used,
        input_type=report.input_type,
    )
