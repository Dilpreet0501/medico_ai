"""Pydantic request and response contracts for the MedicoAI FastAPI service."""

from pydantic import BaseModel, Field

from src.analytics.clinical_groups import RelatedMarkerGroup
from src.analytics.live_benchmark import LiveBenchmarkResult
from src.analytics.longitudinal import LongitudinalSummary, ReportSnapshot
from src.extraction.schemas import LabReport
from src.generation.schemas import ChatTurn, ExplanationOutput
from src.rag.retriever import RetrievalMode


class SampleReportInfo(BaseModel):
    """Metadata describing a built-in synthetic sample report."""

    filename: str
    label: str


class HealthResponse(BaseModel):
    """Service health check payload without exposing sensitive credentials."""

    status: str
    default_provider: str
    default_model: str
    kb_chunks_count: int
    supported_extensions: list[str]
    configured_providers: dict[str, bool]
    sample_reports: list[SampleReportInfo]


class RedactionSummary(BaseModel):
    """Local PHI masking summary returned alongside analyzed lab results."""

    entity_counts: dict[str, int] = Field(default_factory=dict)
    total_redacted: int = 0
    redacted_preview: str = ""


class AnalyzeResponse(BaseModel):
    """End-to-end lab report analysis response."""

    redaction_summary: RedactionSummary
    lab_report: LabReport
    explanation: ExplanationOutput
    related_groups: list[RelatedMarkerGroup] = Field(default_factory=list)


class ChatRequest(BaseModel):
    """Payload for grounded clinical follow-up Q&A."""

    question: str = Field(min_length=1, max_length=2000)
    lab_report: LabReport
    history: list[ChatTurn] = Field(default_factory=list)
    conversation_summary: str | None = None
    provider: str | None = None
    model: str | None = None
    retrieval_mode: RetrievalMode = "hybrid_rerank"
    top_k: int = Field(default=4, ge=1, le=8)


class TrendsRequest(BaseModel):
    """Payload for multi-report longitudinal trend computation."""

    snapshots: list[ReportSnapshot] = Field(default_factory=list)
    provider: str | None = None
    model: str | None = None


class RevalidateRequest(BaseModel):
    """Payload to deterministically re-flag human-verified lab rows."""

    lab_report: LabReport


class RevalidateResponse(BaseModel):
    """Re-evaluated LabReport and neutral related marker groups."""

    lab_report: LabReport
    related_groups: list[RelatedMarkerGroup] = Field(default_factory=list)


class BriefRequest(BaseModel):
    """Payload to render a printable 1-page Doctor Visit Brief PDF."""

    lab_report: LabReport
    explanation: ExplanationOutput
    related_groups: list[RelatedMarkerGroup] = Field(default_factory=list)
    longitudinal: LongitudinalSummary | None = None
    report_date: str | None = None


class LiveBenchmarkRequest(BaseModel):
    """Payload for on-demand live Gemini vs. Groq, RAG, and embedding benchmark on an active report."""

    lab_report: LabReport
    max_rag_markers: int = Field(default=12, ge=1, le=20)
    max_llm_markers: int = Field(default=10, ge=1, le=15)
