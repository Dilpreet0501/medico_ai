"""Pydantic data contracts for document ingestion, extraction, and evaluation."""

from enum import Enum
from typing import Literal
from pydantic import BaseModel, Field


class SeverityFlag(str, Enum):
    """Deterministic clinical status flags computed by the rule engine."""

    CRITICAL_LOW = "CRITICAL_LOW"
    LOW = "LOW"
    NORMAL = "NORMAL"
    HIGH = "HIGH"
    CRITICAL_HIGH = "CRITICAL_HIGH"
    UNKNOWN = "UNKNOWN"


class RedactionResult(BaseModel):
    """Output from local PII/PHI redaction prior to any external LLM call."""

    redacted_text: str
    entity_counts: dict[str, int] = Field(default_factory=dict)
    total_redacted: int = 0


class ParsedDocument(BaseModel):
    """Raw text, tables, and optional rasterized page images from an uploaded lab report."""

    source_file: str
    page_count: int
    raw_text: str
    tables: list[list[list[str]]] = Field(default_factory=list)
    parser_used: str = "pdfplumber"
    input_type: Literal["digital_pdf", "scanned_pdf", "image"] = "digital_pdf"
    image_b64_pages: list[str] = Field(default_factory=list)
    ocr_used: bool = False
    needs_vision: bool = False


class LabResult(BaseModel):
    """Single extracted and clinically validated biomarker entry (numeric or qualitative)."""

    raw_name: str
    canonical_name: str
    value: float | None = None
    value_text: str | None = None
    unit: str = ""
    ref_range_raw: str | None = None
    ref_low: float | None = None
    ref_high: float | None = None
    ref_operator: str | None = None
    flag: SeverityFlag = SeverityFlag.UNKNOWN
    is_critical: bool = False

    @property
    def display_value(self) -> str:
        """Human-readable representation for numeric or qualitative results."""
        if self.value is not None:
            return f"{self.value:g}"
        return self.value_text or "N/A"


class CrossCheckItem(BaseModel):
    """Comparison record for one biomarker between RuleBasedExtractor and LLMExtractor."""

    canonical_name: str
    status: Literal[
        "agreed",
        "llm_recovered",
        "range_updated",
        "value_disagreement",
        "rule_preserved",
    ]
    rule_value: str | None = None
    llm_value: str | None = None
    rule_ref_range: str | None = None
    llm_ref_range: str | None = None
    final_value: str = ""
    final_flag: SeverityFlag = SeverityFlag.UNKNOWN


class CrossCheckAudit(BaseModel):
    """Summary of hybrid Rule + LLM cross-checking for Human-in-the-Loop review."""

    ran_crosscheck: bool = False
    rule_count: int = 0
    llm_count: int = 0
    final_count: int = 0
    agreed_count: int = 0
    llm_recovered_count: int = 0
    range_updated_count: int = 0
    disagreement_count: int = 0
    rule_preserved_count: int = 0
    agreement_rate: float = 1.0
    items: list[CrossCheckItem] = Field(default_factory=list)


class LabReport(BaseModel):
    """Structured lab report payload combining extraction and rule validation."""

    source_file: str
    results: list[LabResult] = Field(default_factory=list)
    critical_alerts: list[str] = Field(default_factory=list)
    abnormal_count: int = 0
    extractor_used: str = "rule_based"
    input_type: str = "digital_pdf"
    report_date: str | None = None
    crosscheck_audit: CrossCheckAudit | None = None
