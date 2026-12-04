"""FastAPI backend service for MedicoAI lab report analysis and follow-up chat."""

from contextlib import asynccontextmanager
import inspect
import json
from pathlib import Path
import tempfile

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    RateLimitError,
)

from api.schemas import (
    AnalyzeResponse,
    BriefRequest,
    ChatRequest,
    HealthResponse,
    LiveBenchmarkRequest,
    RedactionSummary,
    RevalidateRequest,
    RevalidateResponse,
    SampleReportInfo,
    TrendsRequest,
)
from src.analytics.clinical_groups import build_related_marker_groups
from src.analytics.live_benchmark import LiveBenchmarkResult, run_live_report_benchmark
from src.analytics.longitudinal import LongitudinalSummary, compute_longitudinal_trends
from src.analytics.pdf_brief import generate_doctor_visit_brief_pdf
from src.config import settings
from src.extraction.rule_engine import enrich_report
from src.generation.explainer import ReportExplainer
from src.generation.schemas import ChatResponse
from src.ingestion.pdf_parser import SUPPORTED_EXTENSIONS, SUPPORTED_IMAGE_EXTENSIONS
from src.llm_client import LLMClient
from src.pipeline import ExtractionStrategy, run_full_pipeline
from src.rag.retriever import HybridRetriever, RetrievalMode

MAX_UPLOAD_BYTES = 15 * 1024 * 1024

_SAMPLE_LABELS: dict[str, str] = {
    "report_01.pdf": "Healthy Baseline Panel",
    "report_02.pdf": "Iron Deficiency & Vitamins",
    "report_03.pdf": "Critical Anemia & Platelets",
    "report_04.pdf": "Prediabetes & Dyslipidemia",
    "report_05.pdf": "Hypothyroid & Mild Liver Elevation",
    "report_06.pdf": "Critical Renal & Electrolytes",
    "report_07.pdf": "Uncontrolled Diabetes & Fatty Liver",
    "report_08.pdf": "Hyperthyroidism Panel",
    "report_09.pdf": "Elevated WBC & Low Vitamin D",
    "report_10.pdf": "Critical Hyperglycemia & Hyponatremia",
    "report_11.pdf": "Healthy Baseline (/uL Borderless)",
    "report_12.pdf": "Critical Thrombocytopenia & Hypokalemia",
    "report_13.pdf": "Dyslipidemia & Early Diabetes",
    "report_14.pdf": "Mild Hypothyroid & Nutrient Deficiency",
    "report_15.pdf": "Critical Leukocytosis & Renal Impairment",
}


def _resolve_provider_and_model(
    provider: str | None,
    model: str | None,
) -> tuple[str, str]:
    """Resolve effective `(provider, model)` pair from request overrides or settings."""
    resolved_provider = (provider or settings.llm_provider).strip().lower()
    if model and model.strip():
        return resolved_provider, model.strip()

    if resolved_provider == "gemini":
        return resolved_provider, settings.llm_model or "gemini-3.1-flash-lite"
    if resolved_provider == "groq":
        return resolved_provider, "openai/gpt-oss-120b"
    if resolved_provider == "dummy":
        return resolved_provider, "dummy"
    return resolved_provider, settings.llm_model


def _sample_report_catalog() -> list[SampleReportInfo]:
    """List built-in synthetic PDF sample reports in sorted order."""
    if not settings.sample_reports_dir.exists():
        return []
    items: list[SampleReportInfo] = []
    for path in sorted(settings.sample_reports_dir.glob("*.pdf")):
        items.append(
            SampleReportInfo(
                filename=path.name,
                label=_SAMPLE_LABELS.get(path.name, path.stem.replace("_", " ").title()),
            )
        )
    return items


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage single shared HybridRetriever instance to prevent Windows Qdrant file locks."""
    retriever = HybridRetriever()
    app.state.retriever = retriever
    try:
        yield
    finally:
        retriever.close()


_app_kwargs: dict[str, object] = {
    "title": "MedicoAI API",
    "description": (
        "Multimodal medical lab report extraction, deterministic validation, "
        "NIH MedlinePlus RAG, and safety-guarded explanation API."
    ),
    "version": "1.0.0",
    "lifespan": lifespan,
}
if "telemetry" in inspect.signature(FastAPI.__init__).parameters:
    _app_kwargs["telemetry"] = {"tracing": False, "metrics": False, "logs": False}

app = FastAPI(**_app_kwargs)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://localhost:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Return service status, KB size, configured provider booleans, and sample catalog."""
    retriever: HybridRetriever = request.app.state.retriever
    return HealthResponse(
        status="ok",
        default_provider=settings.llm_provider,
        default_model=settings.llm_model,
        kb_chunks_count=len(retriever.chunks),
        supported_extensions=sorted(SUPPORTED_EXTENSIONS),
        configured_providers={
            "gemini": bool(settings.gemini_api_key),
            "groq": bool(settings.groq_api_key),
            "openai": bool(settings.openai_api_key),
            "dummy": True,
        },
        sample_reports=_sample_report_catalog(),
    )


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_report(
    request: Request,
    file: UploadFile | None = File(default=None),
    sample_name: str | None = Form(default=None),
    provider: str | None = Form(default=None),
    model: str | None = Form(default=None),
    extraction_strategy: ExtractionStrategy = Form(default="auto"),
    retrieval_mode: RetrievalMode = Form(default="hybrid_rerank"),
    top_k_per_marker: int = Form(default=3, ge=1, le=5),
) -> AnalyzeResponse:
    """Run local PHI redaction, extraction, rule validation, NIH RAG, and grounded explanation."""
    has_file = file is not None and bool(file.filename and file.filename.strip())
    clean_sample = sample_name.strip() if sample_name and sample_name.strip() else None

    if not has_file and not clean_sample:
        raise HTTPException(
            status_code=400,
            detail="Provide either an uploaded file or a sample_name.",
        )

    resolved_provider, resolved_model = _resolve_provider_and_model(provider, model)
    try:
        client = LLMClient(provider=resolved_provider, model=resolved_model)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    retriever: HybridRetriever = request.app.state.retriever

    if has_file and file is not None:
        safe_name = Path(file.filename or "").name
        suffix = Path(safe_name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{suffix}'. Supported types: {sorted(SUPPORTED_EXTENSIONS)}",
            )

        content = await file.read()
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            )
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        if (
            resolved_provider != "dummy"
            and (extraction_strategy == "vision" or suffix in SUPPORTED_IMAGE_EXTENSIONS)
            and not client.supports_vision()
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Provider '{resolved_provider}' does not support image/vision extraction. "
                    "Switch to 'gemini' (or another vision-capable provider) for photos and scanned reports."
                ),
            )

        with tempfile.TemporaryDirectory(prefix="medico_upload_") as tmp_dir:
            target_path = Path(tmp_dir) / safe_name
            target_path.write_bytes(content)
            return await run_in_threadpool(
                _execute_analysis,
                target_path=target_path,
                extraction_strategy=extraction_strategy,
                retrieval_mode=retrieval_mode,
                top_k_per_marker=top_k_per_marker,
                retriever=retriever,
                client=client,
            )

    # Built-in synthetic sample path
    assert clean_sample is not None
    if (
        ".." in clean_sample
        or "/" in clean_sample
        or "\\" in clean_sample
        or Path(clean_sample).name != clean_sample
    ):
        raise HTTPException(status_code=400, detail="Invalid sample_name.")

    sample_dir = settings.sample_reports_dir.resolve()
    target_path = (sample_dir / clean_sample).resolve()
    if target_path.parent != sample_dir:
        raise HTTPException(status_code=400, detail="Invalid sample_name.")
    if not target_path.exists():
        raise HTTPException(status_code=404, detail=f"Sample report '{clean_sample}' not found.")

    suffix = target_path.suffix.lower()
    if (
        resolved_provider != "dummy"
        and (extraction_strategy == "vision" or suffix in SUPPORTED_IMAGE_EXTENSIONS)
        and not client.supports_vision()
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Provider '{resolved_provider}' does not support image/vision extraction. "
                "Switch to 'gemini' (or another vision-capable provider) for photos and scanned reports."
            ),
        )

    return await run_in_threadpool(
        _execute_analysis,
        target_path=target_path,
        extraction_strategy=extraction_strategy,
        retrieval_mode=retrieval_mode,
        top_k_per_marker=top_k_per_marker,
        retriever=retriever,
        client=client,
    )


def _execute_analysis(
    target_path: Path,
    extraction_strategy: ExtractionStrategy,
    retrieval_mode: RetrievalMode,
    top_k_per_marker: int,
    retriever: HybridRetriever,
    client: LLMClient,
) -> AnalyzeResponse:
    """Run the end-to-end pipeline and translate errors into clean HTTP responses."""
    try:
        redaction, lab_report, explanation = run_full_pipeline(
            file_path=target_path,
            extraction_strategy=extraction_strategy,
            retrieval_mode=retrieval_mode,
            top_k_per_marker=top_k_per_marker,
            retriever=retriever,
            llm_client=client,
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except APITimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail=(
                "Upstream LLM provider timed out. Please retry or switch to "
                "Groq (for digital PDFs) / Offline Baseline Mode."
            ),
        ) from exc
    except (APIConnectionError, RateLimitError, APIStatusError, APIError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Upstream LLM provider temporarily unavailable: {exc}",
        ) from exc

    return AnalyzeResponse(
        redaction_summary=RedactionSummary(
            entity_counts=redaction.entity_counts,
            total_redacted=redaction.total_redacted,
            redacted_preview=redaction.redacted_text[:500],
        ),
        lab_report=lab_report,
        explanation=explanation,
        related_groups=build_related_marker_groups(lab_report),
    )


@app.post("/trends", response_model=LongitudinalSummary)
def longitudinal_trends(request: Request, payload: TrendsRequest) -> LongitudinalSummary:
    """Align biomarkers across multiple reports via embeddings + LLM verification and compute deltas."""
    retriever: HybridRetriever = request.app.state.retriever
    embedder = retriever._get_embedder()

    client: LLMClient | None = None
    if payload.provider:
        resolved_provider, resolved_model = _resolve_provider_and_model(
            payload.provider, payload.model
        )
        if resolved_provider != "dummy":
            try:
                client = LLMClient(
                    provider=resolved_provider,
                    model=resolved_model,
                    timeout=20.0,
                    max_retries=1,
                )
                client._resolve_client_config()
            except Exception:
                client = None

    return compute_longitudinal_trends(
        payload.snapshots,
        embedder=embedder,
        llm_client=client,
    )


@app.post("/revalidate", response_model=RevalidateResponse)
def revalidate_report(payload: RevalidateRequest) -> RevalidateResponse:
    """Re-run deterministic clinical rule flagging after Human-in-the-Loop row edits."""
    revalidated = enrich_report(payload.lab_report)
    return RevalidateResponse(
        lab_report=revalidated,
        related_groups=build_related_marker_groups(revalidated),
    )


@app.post("/brief")
def download_doctor_brief(payload: BriefRequest) -> Response:
    """Generate a printable 1-page Doctor Visit Brief PDF."""
    pdf_bytes = generate_doctor_visit_brief_pdf(
        lab_report=payload.lab_report,
        explanation=payload.explanation,
        related_groups=payload.related_groups,
        longitudinal=payload.longitudinal,
        report_date=payload.report_date,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": 'attachment; filename="medico_doctor_visit_brief.pdf"'
        },
    )


@app.get("/benchmarks")
def list_benchmarks() -> dict[str, object]:
    """Load saved evaluation & ablation JSONs for the Admin DS Insights panel."""
    if not settings.eval_results_dir.exists():
        return {}
    out: dict[str, object] = {}
    for path in sorted(settings.eval_results_dir.glob("*.json")):
        try:
            out[path.stem] = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
    return out


@app.post("/benchmark/live", response_model=LiveBenchmarkResult)
async def live_benchmark(
    request: Request,
    payload: LiveBenchmarkRequest,
) -> LiveBenchmarkResult:
    """Run on-demand Gemini vs. Groq, 4-mode RAG, and 3-strategy embedding comparison on active report."""
    retriever: HybridRetriever = request.app.state.retriever
    return await run_in_threadpool(
        run_live_report_benchmark,
        report=payload.lab_report,
        retriever=retriever,
        max_rag_markers=payload.max_rag_markers,
        max_llm_markers=payload.max_llm_markers,
    )


@app.post("/chat", response_model=ChatResponse)
def chat_followup(request: Request, payload: ChatRequest) -> ChatResponse:
    """Answer a follow-up patient question using report values, NIH RAG, and safety guardrails."""
    resolved_provider, resolved_model = _resolve_provider_and_model(
        payload.provider, payload.model
    )
    try:
        client = LLMClient(provider=resolved_provider, model=resolved_model)
        explainer = ReportExplainer(llm_client=client)
        return explainer.answer_followup(
            question=payload.question,
            report=payload.lab_report,
            retriever=request.app.state.retriever,
            history=payload.history,
            conversation_summary=payload.conversation_summary,
            retrieval_mode=payload.retrieval_mode,
            top_k=payload.top_k,
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except APITimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail=(
                "Upstream LLM provider timed out. Please retry or switch to "
                "Groq (for digital PDFs) / Offline Baseline Mode."
            ),
        ) from exc
    except (APIConnectionError, RateLimitError, APIStatusError, APIError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Upstream LLM provider temporarily unavailable: {exc}",
        ) from exc
