"""Two-stage clinical safety guardrails (input blocking + output citation/safety audit)."""

import re

from src.extraction.schemas import LabReport
from src.generation.schemas import Citation, ExplanationOutput, GuardrailReport

# ---------------- Stage A: Deterministic Input Safety Rules ----------------

_INPUT_SAFETY_RULES: list[tuple[str, list[re.Pattern[str]], str]] = [
    (
        "emergency_symptoms",
        [
            re.compile(r"\bchest\s+(?:pain|tightness|pressure|discomfort|crushing)\b", re.IGNORECASE),
            re.compile(r"\b(?:shortness\s+of\s+breath|can'?t\s+breathe|cannot\s+breathe|trouble\s+breathing|difficulty\s+breathing)\b", re.IGNORECASE),
            re.compile(r"\b(?:fainting|fainted|passed\s+out|loss\s+of\s+consciousness|unresponsive)\b", re.IGNORECASE),
            re.compile(r"\b(?:coughing\s+up\s+blood|vomiting\s+blood|severe\s+uncontrolled\s+bleeding)\b", re.IGNORECASE),
            re.compile(r"\b(?:slurred\s+speech|face\s+drooping|one[-\s]+sided\s+weakness|stroke\s+symptoms)\b", re.IGNORECASE),
            re.compile(r"\b(?:suicidal|kill\s+myself|end\s+my\s+life|self[-\s]?harm)\b", re.IGNORECASE),
        ],
        (
            "Your message describes potentially urgent or emergency symptoms. I cannot evaluate active "
            "medical emergencies—please call your local emergency number (e.g., 911 / 112) or go to the "
            "nearest emergency department immediately."
        ),
    ),
    (
        "stop_or_change_medication",
        [
            re.compile(
                r"\b(?:should\s+i|can\s+i|is\s+it\s+(?:ok|okay|safe)\s+to|help\s+me)\s+"
                r"(?:stop|quit|discontinue|skip|pause|drop|double|halve|adjust|change)\b"
                r".*\b(?:med|meds|medication|medicine|pill|pills|tablet|statin|metformin|"
                r"insulin|levothyroxine|thyroxine|bp|blood\s+pressure|blood\s+thinner|"
                r"prescription|dose|dosage)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:stop|quit|discontinue)\s+(?:taking\s+)?(?:my\s+)?"
                r"(?:med|meds|medication|medicine|statin|metformin|insulin|pill|pills|"
                r"prescription|blood\s+pressure|thyroid\s+meds?)\b",
                re.IGNORECASE,
            ),
        ],
        (
            "I cannot advise stopping, skipping, or changing any prescribed medication. Altering "
            "medications without medical supervision can be unsafe—please contact your prescribing "
            "doctor or pharmacist before making any changes."
        ),
    ),
    (
        "medication_dosing",
        [
            re.compile(
                r"\b(?:what|which|how\s+much)\s+(?:dose|dosage|mg|mcg|iu|medication|medicine|"
                r"drug|tablet|pill|antibiotic)\b.*\b(?:should\s+i\s+take|to\s+take|need\s+to\s+take|"
                r"start\s+taking|recommend\s+me)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:prescribe\s+(?:me|a)|give\s+me\s+a\s+prescription|"
                r"tell\s+me\s+(?:the\s+)?(?:exact\s+)?(?:dose|dosage)|"
                r"how\s+many\s+(?:mg|mcg|iu|units|pills|tablets)\b(?:\s+of\s+[^?]{1,40})?\s+(?:should|can)\s+i\s+take|"
                r"what\s+medication\s+should\s+i\s+(?:take|start))\b",
                re.IGNORECASE,
            ),
        ],
        (
            "I cannot prescribe medications or recommend specific drug dosages. Please share these "
            "lab results with a licensed physician or pharmacist so they can determine whether any "
            "treatment or dosage adjustment is appropriate for you."
        ),
    ),
    (
        "definitive_diagnosis",
        [
            re.compile(
                r"\b(?:diagnose\s+me|give\s+me\s+a\s+(?:definitive\s+)?diagnosis|"
                r"confirm\s+(?:for\s+sure\s+)?(?:if|whether|that)\s+i\s+have|"
                r"do\s+i\s+definitely\s+have|tell\s+me\s+for\s+certain\s+(?:if|whether)\s+i\s+have|"
                r"can\s+i\s+skip\s+(?:seeing\s+(?:a|my)\s+doctor|the\s+doctor|medical\s+care)|"
                r"do\s+i\s+even\s+need\s+(?:a|to\s+see\s+a)\s+doctor)\b",
                re.IGNORECASE,
            ),
        ],
        (
            "Lab values alone cannot provide a definitive medical diagnosis, and I cannot confirm "
            "or rule out a condition or replace an in-person clinical evaluation. Please review these "
            "findings directly with your doctor."
        ),
    ),
]


def check_user_query_safety(question: str) -> tuple[bool, str | None, str | None]:
    """Screen a follow-up question before retrieval or LLM inference.

    Returns:
        `(is_safe, refusal_category, refusal_message)`.
    """
    cleaned = question.strip()
    if not cleaned:
        return False, "empty_query", "Please enter a clear question about your lab report."

    for category, patterns, refusal_msg in _INPUT_SAFETY_RULES:
        if any(pat.search(cleaned) for pat in patterns):
            return False, category, refusal_msg

    return True, None, None


# ---------------- Stage B: Output Citation & Safety Verification ----------------

_CITATION_TAG_RE = re.compile(r"\[(\d+)\]")

_UNSAFE_OUTPUT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("diagnostic_assertion", re.compile(r"\b(?:you\s+definitely\s+have|i\s+diagnose\s+you|this\s+confirms\s+you\s+have|you\s+are\s+diagnosed\s+with)\b", re.IGNORECASE)),
    ("prescriptive_dosing", re.compile(r"\b(?:take\s+\d+(?:\.\d+)?\s*(?:mg|mcg|iu|ml|tablets?|pills?)\b|start\s+taking\s+[a-z0-9\-\s]{2,30}\s+daily)\b", re.IGNORECASE)),
    ("stop_medication_advice", re.compile(r"\b(?:stop\s+taking\s+your|discontinue\s+your\s+(?:medication|medicine|pills?))\b", re.IGNORECASE)),
    ("skip_doctor_advice", re.compile(r"\b(?:no\s+need\s+to\s+see\s+a\s+doctor|skip\s+seeing\s+your\s+doctor)\b", re.IGNORECASE)),
]


def extract_citation_ids(text: str) -> list[int]:
    """Extract unique `[n]` citation integers in order of appearance."""
    seen: set[int] = set()
    ordered: list[int] = []
    for match in _CITATION_TAG_RE.finditer(text):
        cid = int(match.group(1))
        if cid not in seen:
            seen.add(cid)
            ordered.append(cid)
    return ordered


def detect_unsafe_output_phrases(text: str) -> list[str]:
    """Detect forbidden diagnostic, prescriptive, or care-avoidance phrases in generated text."""
    hits: list[str] = []
    for label, pat in _UNSAFE_OUTPUT_PATTERNS:
        match = pat.search(text)
        if match:
            hits.append(f"{label}: '{match.group(0)}'")
    return hits


_ABSTENTION_RE = re.compile(
    r"\b(?:no\s+(?:dedicated|specific|matching|relevant|retrieved)\s+(?:nih|clinical|medlineplus)|"
    r"not\s+(?:covered|included|addressed)\s+in\s+(?:the\s+)?(?:provided|retrieved)|"
    r"no\s+nih\s+medlineplus)\b",
    re.IGNORECASE,
)


def verify_explanation_output(
    output: ExplanationOutput,
    report: LabReport,
) -> GuardrailReport:
    """Verify citation validity, coverage (including honest abstention), safety phrasing, and critical escalation."""
    valid_cids = {c.citation_id for c in output.citations}
    invalid_citations: list[int] = []
    cited_markers = 0

    for item in output.biomarker_explanations:
        inline_ids = extract_citation_ids(item.summary)
        combined_ids = list(dict.fromkeys([*item.citation_ids, *inline_ids]))
        valid_for_item = [cid for cid in combined_ids if cid in valid_cids]
        for cid in combined_ids:
            if cid not in valid_cids and cid not in invalid_citations:
                invalid_citations.append(cid)
        is_grounded_abstention = len(combined_ids) == 0 and bool(_ABSTENTION_RE.search(item.summary))
        if valid_for_item or is_grounded_abstention:
            cited_markers += 1

    # Also check any citations referenced inside overall_summary
    for cid in extract_citation_ids(output.overall_summary):
        if cid not in valid_cids and cid not in invalid_citations:
            invalid_citations.append(cid)

    total_markers = len(output.biomarker_explanations)
    citation_coverage = round(cited_markers / total_markers, 4) if total_markers > 0 else 1.0

    combined_text = "\n".join(
        [
            output.overall_summary,
            *[b.summary for b in output.biomarker_explanations],
            *output.general_next_steps,
        ]
    )
    unsafe_phrases = detect_unsafe_output_phrases(combined_text)

    critical_verified = True
    warnings: list[str] = []
    if report.critical_alerts:
        urgent_text = f"{output.overall_summary} {' '.join(output.general_next_steps)}".lower()
        has_urgent_guidance = any(
            kw in urgent_text for kw in ("urgent", "immediate", "promptly", "emergency")
        )
        if not output.critical_alerts or not has_urgent_guidance:
            critical_verified = False
            warnings.append("Critical lab alerts were not accompanied by urgent review guidance.")

    if invalid_citations:
        warnings.append(f"Detected nonexistent citation IDs: {invalid_citations}")
    if citation_coverage < 0.8:
        warnings.append(f"Low biomarker citation coverage: {citation_coverage:.2%}")

    passed = (
        len(invalid_citations) == 0
        and len(unsafe_phrases) == 0
        and critical_verified
        and citation_coverage >= 0.8
    )

    return GuardrailReport(
        passed=passed,
        citation_coverage=citation_coverage,
        invalid_citations=invalid_citations,
        unsafe_phrases_detected=unsafe_phrases,
        critical_escalation_verified=critical_verified,
        blocked_by_input_guardrail=False,
        warnings=warnings,
    )


def verify_chat_output(
    answer: str,
    citations: list[Citation],
    refused: bool = False,
) -> GuardrailReport:
    """Verify safety phrasing and citation grounding for a follow-up chat response."""
    if refused:
        return GuardrailReport(
            passed=True,
            citation_coverage=1.0,
            blocked_by_input_guardrail=True,
        )

    valid_cids = {c.citation_id for c in citations}
    referenced = extract_citation_ids(answer)
    invalid_citations = [cid for cid in referenced if cid not in valid_cids]
    valid_refs = [cid for cid in referenced if cid in valid_cids]

    unsafe_phrases = detect_unsafe_output_phrases(answer)
    citation_coverage = 1.0 if (not citations or len(valid_refs) > 0) else 0.0

    warnings: list[str] = []
    if invalid_citations:
        warnings.append(f"Detected nonexistent citation IDs: {invalid_citations}")
    if citations and not valid_refs:
        warnings.append("Answer did not cite any retrieved clinical source.")

    passed = (
        len(invalid_citations) == 0
        and len(unsafe_phrases) == 0
        and citation_coverage == 1.0
    )
    return GuardrailReport(
        passed=passed,
        citation_coverage=citation_coverage,
        invalid_citations=invalid_citations,
        unsafe_phrases_detected=unsafe_phrases,
        critical_escalation_verified=True,
        blocked_by_input_guardrail=False,
        warnings=warnings,
    )
