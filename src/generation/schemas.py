"""Pydantic contracts for citation-grounded explanations, follow-up chat, and safety guardrails."""

from typing import Literal
from pydantic import BaseModel, Field

from src.extraction.schemas import SeverityFlag


class Citation(BaseModel):
    """Verified NIH MedlinePlus evidence reference supporting a generated claim."""

    citation_id: int
    chunk_id: str
    doc_id: str
    test_title: str
    section: str
    source_url: str
    snippet: str


class BiomarkerExplanation(BaseModel):
    """Patient-friendly explanation for one deterministically evaluated lab marker."""

    canonical_name: str
    value: float | None = None
    value_text: str | None = None
    unit: str = ""
    ref_range_raw: str | None = None
    flag: SeverityFlag
    is_critical: bool
    summary: str
    citation_ids: list[int] = Field(default_factory=list)

    @property
    def display_value(self) -> str:
        """Human-readable representation for numeric or qualitative results."""
        if self.value is not None:
            return f"{self.value:g}"
        return self.value_text or "N/A"


class GuardrailReport(BaseModel):
    """Audit result from clinical input and output verification guardrails."""

    passed: bool
    citation_coverage: float = 0.0
    invalid_citations: list[int] = Field(default_factory=list)
    unsafe_phrases_detected: list[str] = Field(default_factory=list)
    critical_escalation_verified: bool = True
    blocked_by_input_guardrail: bool = False
    warnings: list[str] = Field(default_factory=list)


class ExplanationOutput(BaseModel):
    """Complete grounded lab report explanation ready for UI or API response."""

    source_file: str
    overall_summary: str
    critical_alerts: list[str] = Field(default_factory=list)
    biomarker_explanations: list[BiomarkerExplanation] = Field(default_factory=list)
    general_next_steps: list[str] = Field(default_factory=list)
    questions_for_doctor: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    disclaimer: str
    guardrail_report: GuardrailReport
    llm_metrics: dict[str, object] = Field(default_factory=dict)


class ChatTurn(BaseModel):
    """Single message turn in a patient follow-up Q&A session."""

    role: Literal["user", "assistant"]
    content: str


class ChatResponse(BaseModel):
    """Grounded, safety-checked answer to a patient's follow-up question."""

    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    refused: bool = False
    refusal_reason: str | None = None
    conversation_summary: str | None = None
    guardrail_report: GuardrailReport
    llm_metrics: dict[str, object] = Field(default_factory=dict)
