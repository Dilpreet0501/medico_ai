"""End-to-end orchestration: multimodal ingestion -> PII redaction -> extraction -> RAG -> explainer."""

from pathlib import Path
from typing import Literal

from src.analytics.longitudinal import extract_report_date
from src.extraction.extractor import LLMExtractor, RuleBasedExtractor, VisionLLMExtractor
from src.extraction.schemas import LabReport, RedactionResult
from src.generation.explainer import ReportExplainer
from src.generation.schemas import ExplanationOutput
from src.ingestion.pdf_parser import _render_pdf_pages_to_images, parse_document
from src.ingestion.pii_redactor import redact_pii
from src.llm_client import LLMClient
from src.rag.retriever import HybridRetriever, RetrievalMode

ExtractionStrategy = Literal["auto", "rule_based", "ocr_llm", "vision"]


def run_phase1_pipeline(
    file_path: Path | str | None = None,
    use_llm: bool = False,
    llm_client: LLMClient | None = None,
    extraction_strategy: ExtractionStrategy = "auto",
    enable_ocr: bool = True,
    pdf_path: Path | str | None = None,
) -> tuple[RedactionResult, LabReport]:
    """Run ingestion (digital PDF / scanned PDF / image), local PHI masking, extraction, and rules."""
    target = file_path or pdf_path
    if target is None:
        raise ValueError("Provide a valid `file_path` (or `pdf_path`).")

    parsed_doc = parse_document(target, enable_ocr=enable_ocr)
    redaction_result = redact_pii(parsed_doc.raw_text)
    detected_date = extract_report_date(parsed_doc.raw_text)

    def _with_date(report: LabReport) -> LabReport:
        if report.report_date or not detected_date:
            return report
        return report.model_copy(update={"report_date": detected_date})

    if extraction_strategy == "vision":
        client = llm_client or LLMClient()
        if not parsed_doc.image_b64_pages and Path(target).suffix.lower() == ".pdf":
            _, _, b64_pages = _render_pdf_pages_to_images(Path(target))
            parsed_doc = parsed_doc.model_copy(update={"image_b64_pages": b64_pages})
        lab_report = VisionLLMExtractor(client=client).extract(
            parsed_doc, redaction_result.redacted_text
        )
        return redaction_result, _with_date(lab_report)

    if extraction_strategy == "ocr_llm":
        client = llm_client or LLMClient()
        lab_report = LLMExtractor(client=client).extract(
            parsed_doc, redaction_result.redacted_text
        )
        return redaction_result, _with_date(lab_report)

    if extraction_strategy == "rule_based":
        lab_report = RuleBasedExtractor().extract(
            parsed_doc, redaction_result.redacted_text
        )
        return redaction_result, _with_date(lab_report)

    if extraction_strategy != "auto":
        raise ValueError(f"Unknown extraction_strategy: '{extraction_strategy}'")

    # Automatic strategy selection based on detected document type
    if parsed_doc.input_type == "digital_pdf":
        rule_report = RuleBasedExtractor().extract(
            parsed_doc, redaction_result.redacted_text
        )
        if use_llm:
            client = llm_client or LLMClient()
            if (
                client.provider != "dummy"
                and redaction_result.redacted_text.strip()
                and rule_report.results
            ):
                return redaction_result, _with_date(
                    LLMExtractor(client=client).recheck_and_merge(
                        parsed_doc, redaction_result.redacted_text, rule_report
                    )
                )
            return redaction_result, _with_date(
                LLMExtractor(client=client).extract(
                    parsed_doc, redaction_result.redacted_text
                )
            )

        # Always cross-check non-empty rule extractions when a live LLM client is provided
        if (
            llm_client is not None
            and llm_client.provider != "dummy"
            and redaction_result.redacted_text.strip()
        ):
            if rule_report.results:
                try:
                    lab_report = LLMExtractor(client=llm_client).recheck_and_merge(
                        parsed_doc, redaction_result.redacted_text, rule_report
                    )
                except Exception:
                    lab_report = rule_report.model_copy(
                        update={"extractor_used": "rule_based (llm_crosscheck_fallback)"}
                    )
                return redaction_result, _with_date(lab_report)
            return redaction_result, _with_date(
                LLMExtractor(client=llm_client).extract(
                    parsed_doc, redaction_result.redacted_text
                )
            )

        # Offline / default path: keep fast rule results when present; fall back if empty
        if not rule_report.results:
            client = llm_client or LLMClient()
            if client.provider != "dummy" and redaction_result.redacted_text.strip():
                return redaction_result, _with_date(
                    LLMExtractor(client=client).extract(
                        parsed_doc, redaction_result.redacted_text
                    )
                )
        return redaction_result, _with_date(rule_report)

    # Scanned PDF or image input
    client = llm_client or LLMClient()
    if client.supports_vision() and parsed_doc.image_b64_pages:
        lab_report = VisionLLMExtractor(client=client).extract(
            parsed_doc, redaction_result.redacted_text
        )
    elif client.provider != "dummy" and redaction_result.redacted_text.strip():
        lab_report = LLMExtractor(client=client).extract(
            parsed_doc, redaction_result.redacted_text
        )
    else:
        lab_report = RuleBasedExtractor().extract(
            parsed_doc, redaction_result.redacted_text
        )
    return redaction_result, _with_date(lab_report)


def run_full_pipeline(
    file_path: Path | str | None = None,
    use_llm_extraction: bool = False,
    extraction_strategy: ExtractionStrategy = "auto",
    retrieval_mode: RetrievalMode = "hybrid_rerank",
    top_k_per_marker: int = 3,
    retriever: HybridRetriever | None = None,
    explainer: ReportExplainer | None = None,
    llm_client: LLMClient | None = None,
    pdf_path: Path | str | None = None,
) -> tuple[RedactionResult, LabReport, ExplanationOutput]:
    """Run complete Phase 1 -> Phase 2 -> Phase 3 pipeline on an uploaded PDF or image report."""
    target = file_path or pdf_path
    if target is None:
        raise ValueError("Provide a valid `file_path` (or `pdf_path`).")

    active_explainer = explainer or ReportExplainer(llm_client=llm_client)
    effective_client = llm_client if llm_client is not None else active_explainer.llm_client

    redaction_result, lab_report = run_phase1_pipeline(
        file_path=target,
        use_llm=use_llm_extraction,
        llm_client=effective_client,
        extraction_strategy=extraction_strategy,
    )

    if retriever is not None:
        evidence = retriever.retrieve_for_lab_report(
            lab_report, mode=retrieval_mode, top_k=top_k_per_marker
        )
    else:
        with HybridRetriever() as local_retriever:
            evidence = local_retriever.retrieve_for_lab_report(
                lab_report, mode=retrieval_mode, top_k=top_k_per_marker
            )

    explanation = active_explainer.explain_report(lab_report, evidence)
    return redaction_result, lab_report, explanation
