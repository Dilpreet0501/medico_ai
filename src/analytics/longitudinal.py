"""Longitudinal multi-report trend tracking, report date extraction, and cross-lab unit harmonization."""

from datetime import datetime
import re
from typing import Literal

from fastembed import TextEmbedding
from pydantic import BaseModel, Field

from src.analytics.entity_matcher import (
    SemanticEntityMatcher,
    clean_display_label,
    normalize_label_for_exact,
    unit_dimension_tag,
)
from src.extraction.rule_engine import canonicalize_test_name, normalize_unit
from src.extraction.schemas import LabReport, SeverityFlag
from src.llm_client import LLMClient

_MONTHS: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_DATE_TOKEN_RE = re.compile(
    r"\b("
    r"\d{4}[-/]\d{1,2}[-/]\d{1,2}"
    r"|\d{1,2}[-/\s](?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)[-/\s,]*\d{2,4}"
    r"|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}"
    r")\b",
    re.IGNORECASE,
)


def _parse_date_str(token: str) -> str | None:
    """Convert common clinical date string variants into ISO YYYY-MM-DD."""
    cleaned = re.sub(r"\s+", " ", token.strip().replace(",", " "))

    # 1. YYYY-MM-DD or YYYY/MM/DD
    m_iso = re.fullmatch(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", cleaned)
    if m_iso:
        y, mo, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        try:
            return datetime(y, mo, d).strftime("%Y-%m-%d")
        except ValueError:
            return None

    # 2. DD-Mon-YYYY / DD Mon YYYY
    m_mon = re.fullmatch(r"(\d{1,2})[-/\s]+([A-Za-z]+)[-/\s]+(\d{2,4})", cleaned)
    if m_mon:
        d = int(m_mon.group(1))
        mo = _MONTHS.get(m_mon.group(2).lower())
        y = int(m_mon.group(3))
        if y < 100:
            y += 2000
        if mo is not None:
            try:
                return datetime(y, mo, d).strftime("%Y-%m-%d")
            except ValueError:
                return None

    # 3. DD-MM-YYYY or MM/DD/YYYY (prefer DD-MM for lab reports unless second part > 12)
    m_num = re.fullmatch(r"(\d{1,2})([-/])(\d{1,2})[-/](\d{2,4})", cleaned)
    if m_num:
        a, sep, b, y_raw = int(m_num.group(1)), m_num.group(2), int(m_num.group(3)), int(m_num.group(4))
        if y_raw < 100:
            y_raw += 2000
        if a > 12:
            d, mo = a, b
        elif b > 12:
            mo, d = a, b
        elif sep == "/" and b <= 12 and a <= 12:
            d, mo = a, b
        else:
            d, mo = a, b
        try:
            return datetime(y_raw, mo, d).strftime("%Y-%m-%d")
        except ValueError:
            try:
                return datetime(y_raw, a, b).strftime("%Y-%m-%d")
            except ValueError:
                return None

    return None


def extract_report_date(text: str) -> str | None:
    """Extract ISO `YYYY-MM-DD` test date, prioritizing sample collection over report print dates while skipping DOB."""
    if not text:
        return None

    collected_candidates: list[str] = []
    reported_candidates: list[str] = []
    fallback_candidates: list[str] = []

    for line in text.splitlines():
        low = line.lower()
        scrubbed = re.sub(
            r"(?i)\b(?:dob|date\s+of\s+birth|birth\s+date)\b[^|\n;]{0,40}",
            " ",
            line,
        )
        matches = _DATE_TOKEN_RE.findall(scrubbed)
        if not matches:
            continue
        parsed_dates = [iso for tok in matches if (iso := _parse_date_str(tok))]
        if not parsed_dates:
            continue

        if any(k in low for k in ("collected", "sample date", "collection", "reg date")):
            collected_candidates.extend(parsed_dates)
        elif any(k in low for k in ("reported", "report date", "received", "printed on")):
            reported_candidates.extend(parsed_dates)
        else:
            fallback_candidates.extend(parsed_dates)

    if collected_candidates:
        return collected_candidates[0]
    if reported_candidates:
        return reported_candidates[0]
    return fallback_candidates[0] if fallback_candidates else None


def _unit_scale_factor(canonical_name: str, value: float | None, unit: str) -> tuple[float, str, bool]:
    """Return `(multiplier, harmonized_unit, converted_flag)` for standard cross-lab harmonization."""
    raw = (unit or "").strip()
    norm = normalize_unit(raw)
    low = norm.lower().replace(" ", "")
    cname = f"{canonical_name} {canonicalize_test_name(canonical_name)}".lower()

    # Pure notation canonicalizations (factor 1.0)
    if low in ("g%", "gm/dl", "g/dl"):
        return 1.0, "g/dL", raw not in ("g/dL", "")
    if low in ("pg",):
        return 1.0, "pg", False
    if low in ("fl",):
        return 1.0, "fL", False
    if low in ("millions/cumm", "10^6cells/ul", "10^6/ul", "m/ul"):
        return 1.0, "10^6/uL", low not in ("10^6/ul",)
    if low in ("10^3cells/ul", "10^3/ul", "k/ul", "x10^3/ul", "10^9/l"):
        return 1.0, "10^3/uL", low not in ("10^3/ul",)
    if low in ("uiu/ml", "miu/l"):
        return 1.0, "mIU/L", low == "uiu/ml"
    if low in ("ug/dl",):
        return 1.0, "ug/dL", False
    if low in ("ng/ml",):
        return 1.0, "ng/mL", False
    if low in ("pg/ml",):
        return 1.0, "pg/mL", False
    if low in ("mg/dl",):
        return 1.0, "mg/dL", False
    if low in ("meq/l", "mmol/l") and ("potassium" in cname or "sodium" in cname):
        return 1.0, "mEq/L", low == "mmol/l"

    # Cross-unit clinical factor conversions
    if low in ("/ul", "cells/ul", "/mm3") and (
        "wbc" in cname or "leukocyte" in cname or "leucocyte" in cname or "platelet" in cname
    ):
        if value is None or value >= 500.0:
            return 0.001, "10^3/uL", True
        return 1.0, "/uL", False

    if "glucose" in cname and low == "mmol/l":
        return 18.0182, "mg/dL", True
    if any(k in cname for k in ("cholesterol", "ldl", "hdl")) and low == "mmol/l":
        return 38.67, "mg/dL", True
    if "triglyceride" in cname and low == "mmol/l":
        return 88.57, "mg/dL", True
    if "creatinine" in cname and "urinary" not in cname and low in ("umol/l", "µmol/l"):
        return 1.0 / 88.4, "mg/dL", True
    if ("vitamin d" in cname or "cholecalciferol" in cname) and low == "nmol/l":
        return 1.0 / 2.496, "ng/mL", True
    if ("vitamin b12" in cname or "b-12" in cname or "b - 12" in cname) and low == "pmol/l":
        return 1.355, "pg/mL", True
    if ("hemoglobin" in cname or "haemoglobin" in cname) and "a1c" not in cname and low == "g/l":
        return 0.1, "g/dL", True

    return 1.0, norm or raw, False


def harmonize_unit_and_value(
    canonical_name: str,
    value: float | None,
    unit: str,
) -> tuple[float | None, str, bool]:
    """Harmonize cross-lab units and scale numeric values consistently."""
    factor, target_unit, converted = _unit_scale_factor(canonical_name, value, unit)
    if value is None:
        return None, target_unit, converted
    scaled = round(value * factor, 4)
    return scaled, target_unit, converted


class ReportSnapshot(BaseModel):
    """Single uploaded/analyzed report entry fed into longitudinal trend calculation."""

    report_id: str = ""
    label: str = ""
    report_date: str | None = None
    order_index: int = 0
    lab_report: LabReport


class BiomarkerTrendPoint(BaseModel):
    """One chronological measurement for a tracked biomarker."""

    report_id: str
    report_label: str
    report_date: str | None = None
    sort_key: str
    raw_name: str
    value: float | None = None
    value_text: str | None = None
    display_value: str
    unit: str = ""
    original_value: str = ""
    original_unit: str = ""
    unit_harmonized: bool = False
    ref_low: float | None = None
    ref_high: float | None = None
    flag: SeverityFlag = SeverityFlag.UNKNOWN


class BiomarkerTrendSeries(BaseModel):
    """Chronological trajectory across 2+ reports for one biomarker."""

    canonical_name: str
    unit: str = ""
    match_method: str = ""
    match_reason: str | None = None
    points: list[BiomarkerTrendPoint] = Field(default_factory=list)
    latest_value: str = "N/A"
    latest_flag: SeverityFlag = SeverityFlag.UNKNOWN
    previous_value: str | None = None
    previous_flag: SeverityFlag | None = None
    absolute_delta: float | None = None
    percent_delta: float | None = None
    status_transition: str = ""
    trajectory: Literal["improved", "worsened", "stable", "changed", "single_point"] = "single_point"


class LongitudinalSummary(BaseModel):
    """Multi-report comparison summary aligned via semantic entity resolution and harmonized units."""

    report_count: int = 0
    tracked_markers_count: int = 0
    multi_point_markers_count: int = 0
    series: list[BiomarkerTrendSeries] = Field(default_factory=list)
    highlights: list[str] = Field(default_factory=list)


def _is_abnormal(flag: SeverityFlag) -> bool:
    return flag in (
        SeverityFlag.CRITICAL_LOW,
        SeverityFlag.LOW,
        SeverityFlag.HIGH,
        SeverityFlag.CRITICAL_HIGH,
    )


def _classify_trajectory(
    prev: BiomarkerTrendPoint,
    curr: BiomarkerTrendPoint,
    pct_delta: float | None,
) -> Literal["improved", "worsened", "stable", "changed", "single_point"]:
    p_flag, c_flag = prev.flag, curr.flag
    if _is_abnormal(p_flag) and c_flag == SeverityFlag.NORMAL:
        return "improved"
    if p_flag == SeverityFlag.NORMAL and _is_abnormal(c_flag):
        return "worsened"
    if (
        p_flag in (SeverityFlag.CRITICAL_LOW, SeverityFlag.CRITICAL_HIGH)
        and c_flag in (SeverityFlag.LOW, SeverityFlag.HIGH)
    ):
        return "improved"
    if (
        p_flag in (SeverityFlag.LOW, SeverityFlag.HIGH)
        and c_flag in (SeverityFlag.CRITICAL_LOW, SeverityFlag.CRITICAL_HIGH)
    ):
        return "worsened"

    if prev.value is not None and curr.value is not None:
        if pct_delta is not None and abs(pct_delta) <= 5.0 and p_flag == c_flag:
            return "stable"
        if p_flag == SeverityFlag.LOW and c_flag == SeverityFlag.LOW:
            return "improved" if curr.value > prev.value else "worsened"
        if p_flag == SeverityFlag.HIGH and c_flag == SeverityFlag.HIGH:
            return "improved" if curr.value < prev.value else "worsened"
        if p_flag == SeverityFlag.NORMAL and c_flag == SeverityFlag.NORMAL:
            return "stable" if (pct_delta is None or abs(pct_delta) <= 10.0) else "changed"

    if prev.display_value != curr.display_value:
        return "changed"
    return "stable"


def _build_trend_point(
    res,
    report_id: str,
    label: str,
    r_date: str | None,
    sort_key: str,
) -> tuple[BiomarkerTrendPoint, str]:
    """Harmonize a LabResult into a BiomarkerTrendPoint + unit dimension tag."""
    name_hint = f"{res.raw_name} {res.canonical_name}".strip()
    factor, harm_unit, converted = _unit_scale_factor(name_hint, res.value, res.unit)
    harm_val = round(res.value * factor, 4) if res.value is not None else None
    harm_low = round(res.ref_low * factor, 4) if res.ref_low is not None else None
    harm_high = round(res.ref_high * factor, 4) if res.ref_high is not None else None
    disp = f"{harm_val:g}" if harm_val is not None else (res.value_text or "N/A")
    dim_tag = unit_dimension_tag(harm_unit, harm_val is not None)

    point = BiomarkerTrendPoint(
        report_id=report_id,
        report_label=label,
        report_date=r_date,
        sort_key=sort_key,
        raw_name=res.raw_name,
        value=harm_val,
        value_text=res.value_text,
        display_value=disp,
        unit=harm_unit,
        original_value=res.display_value,
        original_unit=res.unit,
        unit_harmonized=converted,
        ref_low=harm_low,
        ref_high=harm_high,
        flag=res.flag,
    )
    return point, dim_tag


def compute_longitudinal_trends(
    snapshots: list[ReportSnapshot],
    embedder: TextEmbedding | None = None,
    llm_client: LLMClient | None = None,
) -> LongitudinalSummary:
    """Align biomarkers across reports using 2-stage semantic entity resolution + unit harmonization."""
    if not snapshots:
        return LongitudinalSummary()

    ordered_snaps = sorted(
        enumerate(snapshots),
        key=lambda item: (
            0 if item[1].report_date else 1,
            item[1].report_date or f"9999-{item[1].order_index or item[0]:04d}",
            item[1].order_index or item[0],
        ),
    )

    matcher = SemanticEntityMatcher(embedder=embedder, llm_client=llm_client)
    buckets: list[dict] = []

    for idx, (_, snap) in enumerate(ordered_snaps):
        report_id = snap.report_id or f"report_{idx + 1}"
        label = snap.label or snap.lab_report.source_file
        r_date = snap.report_date or snap.lab_report.report_date
        sort_key = r_date or f"Upload #{idx + 1}"

        # Deduplicate rows within the same report by normalized raw label + unit dimension
        incoming_items: list[dict] = []
        seen_local: set[tuple[str, str]] = set()
        for res in snap.lab_report.results:
            point, dim_tag = _build_trend_point(res, report_id, label, r_date, sort_key)
            local_key = (normalize_label_for_exact(res.raw_name), dim_tag)
            if local_key in seen_local:
                continue
            seen_local.add(local_key)
            incoming_items.append(
                {
                    "raw_name": res.raw_name,
                    "canonical_name": res.canonical_name,
                    "display_name": clean_display_label(res.raw_name),
                    "unit": point.unit,
                    "ref_range_raw": res.ref_range_raw,
                    "dim_tag": dim_tag,
                    "is_numeric": point.value is not None,
                    "point": point,
                }
            )

        if not buckets:
            for item in incoming_items:
                buckets.append(
                    {
                        "display_name": item["display_name"],
                        "raw_name": item["raw_name"],
                        "unit": item["unit"],
                        "ref_range_raw": item["ref_range_raw"],
                        "dim_tag": item["dim_tag"],
                        "match_method": "single_point",
                        "match_reason": None,
                        "points": [item["point"]],
                        "seen_reports": {report_id},
                    }
                )
            continue

        eligible_indices = [
            b_idx for b_idx, b in enumerate(buckets) if report_id not in b["seen_reports"]
        ]
        existing_descriptors = [
            {
                "raw_name": buckets[b_idx]["raw_name"],
                "display_name": buckets[b_idx]["display_name"],
                "unit": buckets[b_idx]["unit"],
                "ref_range_raw": buckets[b_idx]["ref_range_raw"],
                "dim_tag": buckets[b_idx]["dim_tag"],
            }
            for b_idx in eligible_indices
        ]

        decisions = matcher.match_entries(existing_descriptors, incoming_items)

        for inc_idx, item in enumerate(incoming_items):
            decision = decisions.get(inc_idx)
            if decision is not None:
                bucket = buckets[eligible_indices[decision.target_idx]]
                bucket["seen_reports"].add(report_id)
                bucket["points"].append(item["point"])
                bucket["match_method"] = decision.method
                bucket["match_reason"] = decision.reason
                if decision.canonical_label and decision.method != "exact":
                    bucket["display_name"] = decision.canonical_label
            else:
                buckets.append(
                    {
                        "display_name": item["display_name"],
                        "raw_name": item["raw_name"],
                        "unit": item["unit"],
                        "ref_range_raw": item["ref_range_raw"],
                        "dim_tag": item["dim_tag"],
                        "match_method": "single_point",
                        "match_reason": None,
                        "points": [item["point"]],
                        "seen_reports": {report_id},
                    }
                )

    series_list: list[BiomarkerTrendSeries] = []
    highlights: list[str] = []

    for bucket in sorted(buckets, key=lambda b: b["display_name"].lower()):
        points = bucket["points"]
        latest = points[-1]
        unit = latest.unit
        canon = bucket["display_name"]
        distinct_reports = len(bucket["seen_reports"])

        if distinct_reports >= 2 and len(points) >= 2:
            prev = points[-2]
            abs_delta: float | None = None
            pct_delta: float | None = None
            if prev.value is not None and latest.value is not None:
                abs_delta = round(latest.value - prev.value, 4)
                if prev.value != 0:
                    pct_delta = round(((latest.value - prev.value) / abs(prev.value)) * 100.0, 1)
            transition = f"{prev.flag.value} -> {latest.flag.value}"
            traj = _classify_trajectory(prev, latest, pct_delta)

            if traj == "improved":
                pct_str = f" ({pct_delta:+.1f}%)" if pct_delta is not None else ""
                highlights.append(
                    f"Improved: {canon} moved from {prev.display_value} to {latest.display_value} {unit}{pct_str} [{transition}]."
                )
            elif traj == "worsened":
                pct_str = f" ({pct_delta:+.1f}%)" if pct_delta is not None else ""
                highlights.append(
                    f"Watch: {canon} shifted from {prev.display_value} to {latest.display_value} {unit}{pct_str} [{transition}]."
                )
        else:
            prev = None
            abs_delta = None
            pct_delta = None
            transition = latest.flag.value
            traj = "single_point"

        series_list.append(
            BiomarkerTrendSeries(
                canonical_name=canon,
                unit=unit,
                match_method=bucket["match_method"],
                match_reason=bucket["match_reason"],
                points=points,
                latest_value=latest.display_value,
                latest_flag=latest.flag,
                previous_value=prev.display_value if prev else None,
                previous_flag=prev.flag if prev else None,
                absolute_delta=abs_delta,
                percent_delta=pct_delta,
                status_transition=transition,
                trajectory=traj,
            )
        )

    order_rank = {"worsened": 0, "improved": 1, "changed": 2, "stable": 3, "single_point": 4}
    series_list.sort(
        key=lambda s: (
            0 if len({p.report_id for p in s.points}) >= 2 else 1,
            order_rank.get(s.trajectory, 4),
            s.canonical_name,
        )
    )

    multi_count = sum(1 for s in series_list if len({p.report_id for p in s.points}) >= 2)
    return LongitudinalSummary(
        report_count=len(snapshots),
        tracked_markers_count=len(series_list),
        multi_point_markers_count=multi_count,
        series=series_list,
        highlights=highlights[:8],
    )
