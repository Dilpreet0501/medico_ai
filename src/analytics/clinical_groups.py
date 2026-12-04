"""Neutral, non-diagnostic physiological biomarker grouping to help patients organize doctor questions.

Strictly avoids naming diseases, diagnosing conditions, or suggesting medications/supplements.
"""

from dataclasses import dataclass
from pydantic import BaseModel, Field

from src.extraction.schemas import LabReport, LabResult, SeverityFlag


class RelatedMarkerGroup(BaseModel):
    """Non-diagnostic group of physiologically related out-of-range markers for doctor review."""

    group_id: str
    group_title: str
    markers: list[str] = Field(default_factory=list)
    abnormal_markers: list[str] = Field(default_factory=list)
    why_reviewed_together: str
    suggested_doctor_question: str


@dataclass(frozen=True)
class _GroupSpec:
    group_id: str
    title: str
    keywords: tuple[str, ...]
    why_reviewed_together: str
    suggested_question: str


_PHYSIOLOGICAL_GROUPS: tuple[_GroupSpec, ...] = (
    _GroupSpec(
        group_id="rbc_iron",
        title="Red Blood Cell & Iron Group",
        keywords=(
            "hemoglobin",
            "haemoglobin",
            "rbc",
            "hematocrit",
            "haematocrit",
            "pcv",
            "mcv",
            "mch",
            "mchc",
            "rdw",
            "ferritin",
            "iron",
            "tibc",
            "uibc",
            "saturation",
        ),
        why_reviewed_together=(
            "These measurements look at related parts of red blood cells and how your body carries "
            "and stores iron, so clinicians typically interpret them together alongside your history."
        ),
        suggested_question=(
            "Several of my red blood cell and iron-related markers were outside their reference "
            "ranges together—what might explain these combined findings in my case, and are any "
            "follow-up tests needed?"
        ),
    ),
    _GroupSpec(
        group_id="wbc_platelet",
        title="White Blood Cell & Platelet Group",
        keywords=(
            "wbc",
            "leucocyte",
            "leukocyte",
            "neutrophil",
            "lymphocyte",
            "monocyte",
            "eosinophil",
            "basophil",
            "platelet",
            "mpv",
            "pdw",
            "plcr",
            "plateletcrit",
            "esr",
        ),
        why_reviewed_together=(
            "White blood cells, differential counts, and platelets are part of a complete blood count "
            "that doctors evaluate together alongside recent infections, allergies, or routine variations."
        ),
        suggested_question=(
            "Since multiple blood count markers fell outside the reference interval together, should "
            "we interpret them alongside any recent symptoms or repeat testing?"
        ),
    ),
    _GroupSpec(
        group_id="vitamins_micronutrients",
        title="Vitamin & Micronutrient Group",
        keywords=("vitamin d", "cholecalciferol", "25-oh", "vitamin b12", "b-12", "folate"),
        why_reviewed_together=(
            "Vitamin levels reflect dietary intake, sunlight exposure, and absorption, and clinicians "
            "often review them together with blood counts and bone or energy-related history."
        ),
        suggested_question=(
            "Multiple vitamin markers fell outside their reference ranges—what follow-up testing or "
            "general dietary/lifestyle steps do you recommend discussing?"
        ),
    ),
    _GroupSpec(
        group_id="glycemic_lipids",
        title="Blood Sugar & Lipid Panel Group",
        keywords=(
            "glucose",
            "hba1c",
            "a1c",
            "eag",
            "cholesterol",
            "ldl",
            "hdl",
            "triglyceride",
            "vldl",
            "non hdl",
            "ratio",
        ),
        why_reviewed_together=(
            "Blood sugar and cholesterol markers are commonly reviewed together during routine metabolic "
            "checkups alongside nutrition, activity, fasting timing, and family history."
        ),
        suggested_question=(
            "Several blood sugar or cholesterol markers were outside the reference range—how do you "
            "interpret these numbers together given my fasting status and routine habits?"
        ),
    ),
    _GroupSpec(
        group_id="thyroid",
        title="Thyroid Hormone Group",
        keywords=("tsh", "thyroid", "thyroxine", "t4", "t3", "tri iodo"),
        why_reviewed_together=(
            "TSH, T4, and T3 work in a feedback loop, so healthcare providers read their directions "
            "side by side before drawing any conclusion."
        ),
        suggested_question=(
            "Multiple thyroid-related markers were out of range—how should my TSH and thyroid hormone "
            "levels be interpreted together?"
        ),
    ),
    _GroupSpec(
        group_id="renal_electrolytes",
        title="Kidney Function & Electrolytes Group",
        keywords=("creatinine", "urea", "bun", "egfr", "uric acid", "potassium", "sodium"),
        why_reviewed_together=(
            "Kidney filtration markers, urea/uric acid, and electrolytes can vary with hydration, "
            "medications, and kidney clearance, so clinicians evaluate them together."
        ),
        suggested_question=(
            "Several kidney-function or electrolyte markers were outside the reference range—could "
            "hydration, medications, or repeat testing help clarify these values?"
        ),
    ),
    _GroupSpec(
        group_id="liver_protein",
        title="Liver Enzyme & Protein Group",
        keywords=("alt", "ast", "sgpt", "sgot", "bilirubin", "alkaline phosphatase", "ggt", "protein", "albumin", "globulin", "a:g"),
        why_reviewed_together=(
            "Liver enzymes, bilirubin, and serum proteins provide complementary context, so doctors "
            "review patterns across the full panel rather than relying on one number alone."
        ),
        suggested_question=(
            "Multiple liver enzyme or protein markers were out of range—what next steps or repeat "
            "checks do you advise?"
        ),
    ),
)

_ABNORMAL_FLAGS = {
    SeverityFlag.CRITICAL_LOW,
    SeverityFlag.LOW,
    SeverityFlag.HIGH,
    SeverityFlag.CRITICAL_HIGH,
}


def _matches_group(res: LabResult, spec: _GroupSpec) -> bool:
    haystack = f"{res.canonical_name} {res.raw_name}".lower()
    if spec.group_id == "rbc_iron" and "bilirubin" in haystack:
        return False
    if spec.group_id == "renal_electrolytes" and "urinary albumin" in haystack:
        return False
    return any(kw in haystack for kw in spec.keywords)


def build_related_marker_groups(report: LabReport) -> list[RelatedMarkerGroup]:
    """Group co-occurring abnormal biomarkers under neutral physiological system headings."""
    groups: list[RelatedMarkerGroup] = []
    for spec in _PHYSIOLOGICAL_GROUPS:
        matching_all = [r for r in report.results if _matches_group(r, spec)]
        matching_abn = [r for r in matching_all if r.flag in _ABNORMAL_FLAGS]
        if len(matching_abn) < 2:
            continue

        all_labels = [
            f"{r.canonical_name} ({r.display_value} {r.unit}, {r.flag.value})".replace(" ,", ",")
            for r in matching_all
        ]
        abn_labels = [
            f"{r.canonical_name}: {r.display_value} {r.unit} [{r.flag.value}]".strip()
            for r in matching_abn
        ]
        groups.append(
            RelatedMarkerGroup(
                group_id=spec.group_id,
                group_title=spec.title,
                markers=all_labels,
                abnormal_markers=abn_labels,
                why_reviewed_together=spec.why_reviewed_together,
                suggested_doctor_question=spec.suggested_question,
            )
        )
    return groups
