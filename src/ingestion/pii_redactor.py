"""Local PII/PHI redaction before any text leaves the local environment.

Designed specifically for clinical lab reports so patient identifiers are masked
without corrupting biomarker names (e.g., 'Vitamin B12', 'Free T4', 'HbA1c') or
numeric lab values and reference ranges.
"""

import re

from src.extraction.schemas import RedactionResult


# Separator stop lookahead: stops label value matching before a pipe, semicolon,
# end-of-line, or 2+ spaces followed by another header label.
_NEXT_FIELD = (
    r"(?=\s*(?:\||;|$|\n|\s+(?:Sex/Age|Case\s+ID|Dis\.?\s*At|Pt\.?\s*ID|Bill\.?\s*Loc|Ref\.?\s*By)\s*:|\s{2,}(?:"
    r"Patient|Name|Nombre|DOB|Date\s+of\s+Birth|Birth\s+Date|Fecha\s+Nac|MRN|Patient\s+ID|"
    r"Accession|Lab\s+ID|Specimen|Account|Ordering|Referring|Physician|"
    r"Doctor|Provider|Referred|Ref\.?\s*By|M[eé]dico|Address|Direcci[oó]n|Domicilio|Dir\.?|Phone|Tel|Mobile|Email|Correo|Age|Sex|Gender|Edad|"
    r"Collection|Report\s+Date|Sample\s+Date|Case\s+ID|Pt\.?\s*ID|Dis\.?\s*At|Bill\.?\s*Loc"
    r")\b))"
)

_LABEL_RULES: list[tuple[str, re.Pattern[str], str]] = [
    (
        "PATIENT_NAME",
        re.compile(
            r"(?i)(?<!Test\s)(?<!Parameter\s)(?<!Investigation\s)"
            r"\b((?:Patient\s+Name|Patient|Name)\s*:\s*)([^\n|;]+?)" + _NEXT_FIELD
        ),
        "[PATIENT_NAME]",
    ),
    (
        "PHYSICIAN_NAME",
        re.compile(
            r"(?i)\b((?:Ordering\s+Physician|Referring\s+Physician|Ordering\s+Doctor|"
            r"Physician|Referred\s+By|Ref\.?\s*By|Doctor|Provider)\s*:\s*)([^\n|;]+?)" + _NEXT_FIELD
        ),
        "[PHYSICIAN_NAME]",
    ),
    (
        "DOB",
        re.compile(
            r"(?i)\b((?:Date\s+of\s+Birth|Birth\s+Date|DOB)\s*:\s*)([^\n|;]+?)"
            + _NEXT_FIELD
        ),
        "[DOB]",
    ),
    (
        "PATIENT_ID",
        re.compile(
            r"(?i)\b((?:Patient\s+ID|Pt\.?\s*ID|Case\s+ID|MRN|Medical\s+Record\s*(?:No\.?|Number|#)|"
            r"Accession\s*(?:No\.?|Number|#)|Lab\s+ID|Specimen\s+ID|"
            r"Account\s*(?:No\.?|Number|#))\s*[:#]\s*)([A-Za-z0-9\-_/]+)"
        ),
        "[PATIENT_ID]",
    ),
    (
        "ADDRESS",
        re.compile(
            r"(?i)\b((?:Patient\s+Address|Direcci[oó]n|Domicilio|Address|Dir\.?)\s*:\s*)([^\n|;]+?)" + _NEXT_FIELD
        ),
        "[ADDRESS]",
    ),
]

_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")

_SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

# Covers US formats like (555) 123-4567, 555-123-4567, +1-555-123-4567
# and Indian formats like +91-98765-43210, +91 9876543210.
_PHONE_PATTERN = re.compile(
    r"(?<!\d)(?:"
    r"\+91[\-\s]?\d{5}[\-\s]?\d{5}"
    r"|(?:\+1[\-\s]?)?\(\d{3}\)[\-\s]?\d{3}[\-\s]?\d{4}"
    r"|(?:\+1[\-\s]?)?\d{3}[\-]\d{3}[\-]\d{4}"
    r"|(?:Phone|Tel|Mobile|Contact)\s*:\s*[+\d\s\-()]{7,20}"
    r")(?!\d)",
    re.IGNORECASE,
)

# Standalone doctor name mentions such as "Dr. Evelyn Reed" or "DR. RAJESH VERMA"
_DR_NAME_PATTERN = re.compile(
    r"\b(?:Dr\.?\s+[A-Z][a-z]+(?:\s+[A-Z]\.?)?(?:\s+[A-Z][a-z]+){1,2}"
    r"|DR\.?\s+[A-Z]{2,}(?:\s+[A-Z]\.?)?(?:\s+[A-Z]{2,}){1,2})\b"
)


def redact_pii(text: str) -> RedactionResult:
    """Redact patient and physician PHI/PII locally from extracted report text.

    Args:
        text: Raw document text extracted from a PDF.

    Returns:
        RedactionResult with masked text and per-entity replacement counts.
    """
    if not text:
        return RedactionResult(redacted_text="", entity_counts={}, total_redacted=0)

    redacted = text
    counts: dict[str, int] = {}

    def _bump(entity: str, n: int) -> None:
        if n > 0:
            counts[entity] = counts.get(entity, 0) + n

    # 1. Label-anchored fields (Name, Physician, DOB, IDs, Address)
    for entity, pattern, placeholder in _LABEL_RULES:
        def _replace_labeled(match: re.Match[str], ph: str = placeholder) -> str:
            label = match.group(1)
            val = match.group(2).strip()
            if not val or val == ph:
                return match.group(0)
            return f"{label}{ph}"

        redacted, n = pattern.subn(_replace_labeled, redacted)
        # Only count replacements that actually changed text into placeholder
        if n > 0:
            _bump(entity, n)

    # 2. Pattern-based entities (Email, SSN, Phone, standalone Dr. Name)
    redacted, n = _EMAIL_PATTERN.subn("[EMAIL]", redacted)
    _bump("EMAIL", n)

    redacted, n = _SSN_PATTERN.subn("[GOV_ID]", redacted)
    _bump("GOV_ID", n)

    def _replace_phone(match: re.Match[str]) -> str:
        matched = match.group(0)
        label_match = re.match(r"(?i)^((?:Phone|Tel|Mobile|Contact)\s*:\s*)", matched)
        if label_match:
            return f"{label_match.group(1)}[PHONE]"
        return "[PHONE]"

    redacted, n = _PHONE_PATTERN.subn(_replace_phone, redacted)
    _bump("PHONE", n)

    redacted, n = _DR_NAME_PATTERN.subn("[PHYSICIAN_NAME]", redacted)
    _bump("PHYSICIAN_NAME", n)

    total = sum(counts.values())
    return RedactionResult(
        redacted_text=redacted,
        entity_counts=counts,
        total_redacted=total,
    )
