"""Citation-grounded lab report explainer and follow-up clinical Q&A assistant."""

from concurrent.futures import ThreadPoolExecutor
import json
import re
import time

from src.extraction.schemas import LabReport, LabResult, SeverityFlag
from src.generation.guardrails import (
    check_user_query_safety,
    extract_citation_ids,
    verify_chat_output,
    verify_explanation_output,
)
from src.generation.prompts import (
    CHAT_SYSTEM_PROMPT,
    EXPLAINER_SYSTEM_PROMPT,
    MEDICAL_DISCLAIMER,
    MEMORY_SUMMARY_SYSTEM_PROMPT,
    PROMPT_VERSION,
    build_citation_registry,
    format_report_for_prompt,
)
from src.generation.schemas import (
    BiomarkerExplanation,
    ChatResponse,
    ChatTurn,
    Citation,
    ExplanationOutput,
    GuardrailReport,
)
from src.llm_client import LLMClient
from src.rag.retriever import HybridRetriever, RetrievalMode
from src.rag.schemas import RetrievedChunk


def _select_best_sentences(text: str, flag: SeverityFlag, max_sentences: int = 2) -> str:
    """Select concise clinically relevant sentences from an NIH MedlinePlus chunk."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if len(s.strip()) > 20]
    if not sentences:
        return text[:260].strip()

    if flag in (SeverityFlag.CRITICAL_HIGH, SeverityFlag.HIGH):
        keywords = ("high", "higher", "elevated", "increase", "excess", "may mean", "sign of")
    elif flag in (SeverityFlag.CRITICAL_LOW, SeverityFlag.LOW):
        keywords = ("low", "lower", "deficiency", "decrease", "lack", "may mean", "sign of")
    else:
        keywords = ("measures", "checks", "protein", "essential", "normal", "helps")

    prioritized = [s for s in sentences if any(kw in s.lower() for kw in keywords)]
    chosen = (prioritized + [s for s in sentences if s not in prioritized])[:max_sentences]
    return " ".join(chosen)


def _rank_chunks_for_marker(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Prefer 'What do the results mean?' sections before general background."""
    return sorted(
        chunks,
        key=lambda h: (0 if "result" in h.chunk.section.lower() or "mean" in h.chunk.section.lower() else 1, h.rank),
    )


def _severity_sort_key(res: LabResult) -> tuple[int, str]:
    order = {
        SeverityFlag.CRITICAL_HIGH: 0,
        SeverityFlag.CRITICAL_LOW: 0,
        SeverityFlag.HIGH: 1,
        SeverityFlag.LOW: 1,
        SeverityFlag.NORMAL: 2,
        SeverityFlag.UNKNOWN: 3,
    }
    return order.get(res.flag, 3), res.canonical_name


def _build_tailored_doctor_questions(report: LabReport) -> list[str]:
    """Generate practical doctor-visit questions grounded in the patient's abnormal markers."""
    questions: list[str] = []
    abnormal = [r for r in sorted(report.results, key=_severity_sort_key) if r.flag not in (SeverityFlag.NORMAL, SeverityFlag.UNKNOWN)]

    if report.critical_alerts:
        crit_names = ", ".join(r.canonical_name for r in abnormal if r.is_critical)
        questions.append(
            f"Since {crit_names} fell in a critical range, should I seek urgent evaluation or repeat testing immediately?"
        )

    for res in abnormal[:3]:
        direction = "elevated" if res.flag in (SeverityFlag.HIGH, SeverityFlag.CRITICAL_HIGH) else "low"
        questions.append(
            f"What are the most likely reasons my {res.canonical_name} is {direction} ({res.display_value} {res.unit}), and do you recommend any follow-up tests?"
        )

    if abnormal:
        questions.append(
            "Could any of my current medications, supplements, or hydration/diet habits be affecting these abnormal values?"
        )
    else:
        questions.extend(
            [
                "All extracted markers fell within their reference ranges—when should I schedule my next routine lab checkup?",
                "Are there any additional preventive screenings you recommend based on my age and medical history?",
            ]
        )

    return questions


_BATCH_EXPLAINER_SYSTEM_PROMPT = """You are a careful, patient-friendly clinical lab report explainer explaining a subset of biomarkers from a larger panel.
You will receive:
1. A patient's deterministically parsed lab report slice (already evaluated for Low / Normal / High / Critical flags).
2. Numbered excerpts [n] from verified NIH MedlinePlus clinical guides (use the EXACT citation numbers provided).

Strict rules you MUST follow:
- Use ONLY the provided lab report values and numbered NIH MedlinePlus excerpts. Do NOT invent medical facts.
- Only cite an excerpt [n] if that excerpt actually discusses that biomarker. Never cite a number outside the provided list.
- If no NIH excerpt covers a specific biomarker, report only its exact value and deterministic flag, state clearly that "no dedicated NIH MedlinePlus guide was retrieved for this marker", set `citation_ids` to `[]`, and advise reviewing it with a healthcare provider.
- NEVER diagnose a medical condition or recommend starting/stopping/changing medications or dosages.
- Keep each explanation to 1-2 clear plain-English sentences with inline [n] citations.
- Return ONLY valid JSON matching this schema:
{
  "biomarker_explanations": [
    {
      "canonical_name": "string (exact canonical_name from lab report)",
      "summary": "string",
      "citation_ids": [1]
    }
  ]
}"""


def _format_batch_evidence_prompt(
    batch_results: list[LabResult],
    marker_hits_map: dict[str, list[RetrievedChunk]],
    chunk_to_cid: dict[str, int],
) -> str:
    """Format only the unique NIH excerpts needed for a biomarker batch while keeping global `[cid]` numbers."""
    by_cid: dict[int, RetrievedChunk] = {}
    for res in batch_results:
        for hit in marker_hits_map.get(res.canonical_name, []):
            cid = chunk_to_cid.get(hit.chunk.chunk_id)
            if cid is not None and cid not in by_cid:
                by_cid[cid] = hit

    blocks = [
        f"[{cid}] {by_cid[cid].chunk.test_title} — Section: {by_cid[cid].chunk.section}\n"
        f"URL: {by_cid[cid].chunk.source_url}\n"
        f"Text: {by_cid[cid].chunk.text}"
        for cid in sorted(by_cid)
    ]
    return "\n\n".join(blocks)


class ReportExplainer:
    """Generates citation-grounded explanations and handles safety-guarded follow-up Q&A."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        window_turns: int = 4,
        summary_trigger_turns: int = 6,
        max_markers_per_llm_batch: int = 22,
    ) -> None:
        self.llm_client = llm_client or LLMClient()
        self.window_turns = window_turns
        self.summary_trigger_turns = summary_trigger_turns
        self.max_markers_per_llm_batch = max_markers_per_llm_batch

    def _summarize_older_history(
        self,
        older_turns: list[ChatTurn],
        existing_summary: str | None = None,
    ) -> tuple[str, dict[str, object]]:
        """Summarize turns outside the recent sliding window to preserve early user context."""
        if self.llm_client.provider == "dummy":
            bullets: list[str] = []
            seen: set[str] = set()
            if existing_summary:
                for line in existing_summary.splitlines():
                    cleaned = line.strip()
                    if cleaned and cleaned not in seen:
                        seen.add(cleaned)
                        bullets.append(cleaned)
            # Prioritize user turns so stated context (diet, pregnancy, symptoms) is retained
            for turn in older_turns:
                if turn.role == "user":
                    bullet = f"- Patient context: {turn.content.strip()}"
                    if bullet not in seen:
                        seen.add(bullet)
                        bullets.append(bullet)
            summary_text = "\n".join(bullets)
            if len(summary_text) > 600:
                summary_text = summary_text[:597].rstrip() + "..."
            return summary_text, {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
                "latency_ms": 0.0,
            }

        turns_to_fold = older_turns[-2:] if existing_summary else older_turns
        turn_lines = "\n".join(
            f"{t.role.upper()}: {t.content.strip()}" for t in turns_to_fold
        )
        summary_prompt = (
            (f"EXISTING SUMMARY:\n{existing_summary.strip()}\n\n" if existing_summary else "")
            + f"NEW OLDER TURNS TO FOLD IN:\n{turn_lines}"
        )
        resp = self.llm_client.generate_with_metrics(
            system_prompt=MEMORY_SUMMARY_SYSTEM_PROMPT,
            user_prompt=summary_prompt,
            json_mode=False,
            temperature=0.0,
        )
        return resp.text.strip(), {
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "total_tokens": resp.total_tokens,
            "cost_usd": resp.cost_usd,
            "latency_ms": resp.latency_ms,
        }

    def explain_report(
        self,
        report: LabReport,
        evidence_by_marker: dict[str, list[RetrievedChunk]],
    ) -> ExplanationOutput:
        """Synthesize a plain-English, NIH-cited report breakdown with safety verification."""
        ordered_results = sorted(report.results, key=_severity_sort_key)

        # Build prioritized evidence pool (up to 2 chunks for abnormal/critical, 1 for normal)
        pooled_hits: list[RetrievedChunk] = []
        marker_hits_map: dict[str, list[RetrievedChunk]] = {}
        for res in ordered_results:
            ranked_hits = _rank_chunks_for_marker(evidence_by_marker.get(res.canonical_name, []))
            cap = 2 if res.flag not in (SeverityFlag.NORMAL, SeverityFlag.UNKNOWN) else 1
            chosen = ranked_hits[:cap]
            marker_hits_map[res.canonical_name] = chosen
            pooled_hits.extend(chosen)

        evidence_prompt_text, citations, chunk_to_cid = build_citation_registry(pooled_hits)

        if self.llm_client.provider == "dummy":
            output = self._explain_extractive_dummy(
                report=report,
                ordered_results=ordered_results,
                marker_hits_map=marker_hits_map,
                citations=citations,
                chunk_to_cid=chunk_to_cid,
            )
        else:
            output = self._explain_with_llm(
                report=report,
                ordered_results=ordered_results,
                marker_hits_map=marker_hits_map,
                evidence_prompt_text=evidence_prompt_text,
                citations=citations,
                chunk_to_cid=chunk_to_cid,
            )

        output.guardrail_report = verify_explanation_output(output, report)
        return output

    def _explain_extractive_dummy(
        self,
        report: LabReport,
        ordered_results: list[LabResult],
        marker_hits_map: dict[str, list[RetrievedChunk]],
        citations: list[Citation],
        chunk_to_cid: dict[str, int],
    ) -> ExplanationOutput:
        """Offline NIH-grounded extractive explanation used when LLM_PROVIDER=dummy."""
        t0 = time.perf_counter()
        biomarker_explanations: list[BiomarkerExplanation] = []

        for res in ordered_results:
            hits = marker_hits_map.get(res.canonical_name, [])
            cids = [chunk_to_cid[h.chunk.chunk_id] for h in hits if h.chunk.chunk_id in chunk_to_cid]
            ref_label = res.ref_range_raw or "not listed"
            status_label = res.flag.value.replace("_", " ")

            if hits:
                excerpt = _select_best_sentences(hits[0].chunk.text, res.flag, max_sentences=2)
                cite_tags = " ".join(f"[{cid}]" for cid in cids[:2])
                summary = (
                    f"Your {res.canonical_name} measured {res.display_value} {res.unit} "
                    f"(reference: {ref_label}), classified as {status_label}. "
                    f"Per {hits[0].chunk.test_title} guidance: {excerpt} {cite_tags}"
                ).strip()
            else:
                summary = (
                    f"Your {res.canonical_name} measured {res.display_value} {res.unit} "
                    f"(reference: {ref_label}), classified as {status_label}."
                )

            biomarker_explanations.append(
                BiomarkerExplanation(
                    canonical_name=res.canonical_name,
                    value=res.value,
                    value_text=res.value_text,
                    unit=res.unit,
                    ref_range_raw=res.ref_range_raw,
                    flag=res.flag,
                    is_critical=res.is_critical,
                    summary=summary,
                    citation_ids=cids,
                )
            )

        total = len(ordered_results)
        abnormal = [r for r in ordered_results if r.flag not in (SeverityFlag.NORMAL, SeverityFlag.UNKNOWN)]
        critical = [r for r in ordered_results if r.is_critical]

        if critical:
            crit_list = ", ".join(f"{r.canonical_name} ({r.display_value} {r.unit})" for r in critical)
            overall_summary = (
                f"URGENT REVIEW RECOMMENDED: Out of {total} extracted biomarkers, {len(critical)} "
                f"result(s) fall in a critical threshold ({crit_list}) and require immediate medical "
                f"evaluation by a clinician. Overall, {len(abnormal)} marker(s) were outside standard "
                f"reference intervals."
            )
            next_steps = [
                "Seek immediate or same-day medical attention for the critical lab alert(s) flagged above.",
                "Bring a copy of this full lab report and a list of all current medications/supplements.",
            ]
        elif abnormal:
            abn_list = ", ".join(r.canonical_name for r in abnormal[:4])
            overall_summary = (
                f"Out of {total} extracted biomarkers, {len(abnormal)} marker(s) ({abn_list}) fell "
                f"outside the standard reference interval while {total - len(abnormal)} were within normal limits. "
                f"Review these findings with your healthcare provider to interpret them alongside your symptoms and history."
            )
            next_steps = [
                "Schedule a follow-up visit with your healthcare provider to review the out-of-range markers.",
                "Ask whether repeat testing or lifestyle adjustments are appropriate before making any changes.",
            ]
        else:
            overall_summary = (
                f"All {total} extracted biomarkers fell within their standard reference intervals. "
                f"Share this report at your next routine checkup for longitudinal tracking."
            )
            next_steps = [
                "Keep a copy of this report for future comparison at routine wellness visits.",
                "Follow up with a clinician if you are experiencing any new or ongoing symptoms.",
            ]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return ExplanationOutput(
            source_file=report.source_file,
            overall_summary=overall_summary,
            critical_alerts=list(report.critical_alerts),
            biomarker_explanations=biomarker_explanations,
            general_next_steps=next_steps,
            questions_for_doctor=_build_tailored_doctor_questions(report),
            citations=citations,
            disclaimer=MEDICAL_DISCLAIMER,
            guardrail_report=GuardrailReport(passed=True),
            llm_metrics={
                "provider": "dummy_extractive",
                "model": "extractive-nih-grounding",
                "prompt_version": PROMPT_VERSION,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
                "latency_ms": latency_ms,
            },
        )

    def _explain_with_llm(
        self,
        report: LabReport,
        ordered_results: list[LabResult],
        marker_hits_map: dict[str, list[RetrievedChunk]],
        evidence_prompt_text: str,
        citations: list[Citation],
        chunk_to_cid: dict[str, int],
    ) -> ExplanationOutput:
        """Generate structured explanation via configured LLM, batching huge panels cleanly."""
        if len(ordered_results) <= self.max_markers_per_llm_batch:
            user_prompt = (
                f"PATIENT LAB REPORT (DETERMINISTIC):\n{format_report_for_prompt(report)}\n\n"
                f"VERIFIED NIH MEDLINEPLUS EVIDENCE:\n{evidence_prompt_text}"
            )
            llm_resp = self.llm_client.generate_with_metrics(
                system_prompt=EXPLAINER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                json_mode=True,
                temperature=0.1,
            )
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", llm_resp.text.strip())
            payload = json.loads(cleaned)
            llm_by_name = {
                str(item.get("canonical_name", "")).strip().lower(): item
                for item in payload.get("biomarker_explanations", [])
            }
            metrics_dict = {
                "provider": llm_resp.provider,
                "model": llm_resp.model,
                "prompt_version": PROMPT_VERSION,
                "prompt_tokens": llm_resp.prompt_tokens,
                "completion_tokens": llm_resp.completion_tokens,
                "total_tokens": llm_resp.total_tokens,
                "cost_usd": llm_resp.cost_usd,
                "latency_ms": llm_resp.latency_ms,
                "batches": 1,
            }
        else:
            t0 = time.perf_counter()
            step = self.max_markers_per_llm_batch
            batches = [
                ordered_results[i : i + step] for i in range(0, len(ordered_results), step)
            ]

            def _run_batch(idx_and_batch: tuple[int, list[LabResult]]):
                batch_idx, batch_rows = idx_and_batch
                slice_report = LabReport(
                    source_file=report.source_file,
                    results=batch_rows,
                    critical_alerts=report.critical_alerts if batch_idx == 0 else [],
                    abnormal_count=report.abnormal_count,
                    extractor_used=report.extractor_used,
                    input_type=report.input_type,
                )
                batch_evidence = _format_batch_evidence_prompt(
                    batch_rows, marker_hits_map, chunk_to_cid
                )
                if batch_idx == 0:
                    context_note = (
                        f"FULL PANEL SUMMARY COUNTS: {len(ordered_results)} total biomarkers extracted, "
                        f"{report.abnormal_count} out-of-range, {len(report.critical_alerts)} critical alert(s).\n\n"
                    )
                    sys_prompt = EXPLAINER_SYSTEM_PROMPT
                else:
                    context_note = ""
                    sys_prompt = _BATCH_EXPLAINER_SYSTEM_PROMPT

                u_prompt = (
                    f"{context_note}"
                    f"PATIENT LAB REPORT (DETERMINISTIC):\n{format_report_for_prompt(slice_report)}\n\n"
                    f"VERIFIED NIH MEDLINEPLUS EVIDENCE:\n{batch_evidence}"
                )
                try:
                    resp = self.llm_client.generate_with_metrics(
                        system_prompt=sys_prompt,
                        user_prompt=u_prompt,
                        json_mode=True,
                        temperature=0.1,
                    )
                    cleaned_txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", resp.text.strip())
                    return resp, json.loads(cleaned_txt)
                except Exception:
                    if batch_idx == 0:
                        raise
                    return None, {}

            indexed_batches = list(enumerate(batches))
            if self.llm_client.provider == "groq":
                batch_outputs = [_run_batch(item) for item in indexed_batches]
            else:
                with ThreadPoolExecutor(max_workers=min(2, len(indexed_batches))) as pool:
                    batch_outputs = list(pool.map(_run_batch, indexed_batches))

            payload = batch_outputs[0][1]
            llm_by_name: dict[str, dict] = {}
            prompt_toks = 0
            comp_toks = 0
            tot_toks = 0
            tot_cost = 0.0
            for resp, b_payload in batch_outputs:
                if resp is None:
                    continue
                prompt_toks += resp.prompt_tokens
                comp_toks += resp.completion_tokens
                tot_toks += resp.total_tokens
                tot_cost += resp.cost_usd
                for item in b_payload.get("biomarker_explanations", []):
                    key = str(item.get("canonical_name", "")).strip().lower()
                    if key:
                        llm_by_name[key] = item

            metrics_dict = {
                "provider": batch_outputs[0][0].provider,
                "model": batch_outputs[0][0].model,
                "prompt_version": PROMPT_VERSION,
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "total_tokens": tot_toks,
                "cost_usd": round(tot_cost, 8),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "batches": len(batches),
            }

        valid_cids = {c.citation_id for c in citations}

        biomarker_explanations: list[BiomarkerExplanation] = []
        for res in ordered_results:
            llm_item = llm_by_name.get(res.canonical_name.lower(), {})
            summary = str(llm_item.get("summary", "")).strip()
            if not summary:
                hits = marker_hits_map.get(res.canonical_name, [])
                fallback_cid = (
                    chunk_to_cid.get(hits[0].chunk.chunk_id) if hits else None
                )
                cite_suffix = f" [{fallback_cid}]" if fallback_cid else ""
                summary = (
                    f"{res.canonical_name} measured {res.display_value} {res.unit} "
                    f"(flag: {res.flag.value}).{cite_suffix}"
                )

            raw_cids = [int(x) for x in llm_item.get("citation_ids", []) if isinstance(x, int) or str(x).isdigit()]
            inline_cids = extract_citation_ids(summary)
            combined_cids = [cid for cid in dict.fromkeys([*raw_cids, *inline_cids]) if cid in valid_cids]

            biomarker_explanations.append(
                BiomarkerExplanation(
                    canonical_name=res.canonical_name,
                    value=res.value,
                    value_text=res.value_text,
                    unit=res.unit,
                    ref_range_raw=res.ref_range_raw,
                    flag=res.flag,
                    is_critical=res.is_critical,
                    summary=summary,
                    citation_ids=combined_cids,
                )
            )

        questions = [str(q).strip() for q in payload.get("questions_for_doctor", []) if str(q).strip()]
        if not questions:
            questions = _build_tailored_doctor_questions(report)

        next_steps = [str(s).strip() for s in payload.get("general_next_steps", []) if str(s).strip()]
        overall_summary = str(payload.get("overall_summary", "")).strip()

        return ExplanationOutput(
            source_file=report.source_file,
            overall_summary=overall_summary,
            critical_alerts=list(report.critical_alerts),
            biomarker_explanations=biomarker_explanations,
            general_next_steps=next_steps,
            questions_for_doctor=questions,
            citations=citations,
            disclaimer=MEDICAL_DISCLAIMER,
            guardrail_report=GuardrailReport(passed=True),
            llm_metrics=metrics_dict,
        )

    def answer_followup(
        self,
        question: str,
        report: LabReport,
        retriever: HybridRetriever,
        history: list[ChatTurn] | None = None,
        conversation_summary: str | None = None,
        retrieval_mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 4,
    ) -> ChatResponse:
        """Answer a follow-up question grounded in the user's LabReport + NIH MedlinePlus."""
        is_safe, refusal_reason, refusal_msg = check_user_query_safety(question)
        if not is_safe:
            guardrail = verify_chat_output(refusal_msg or "", citations=[], refused=True)
            return ChatResponse(
                question=question,
                answer=refusal_msg or "",
                citations=[],
                refused=True,
                refusal_reason=refusal_reason,
                conversation_summary=conversation_summary,
                guardrail_report=guardrail,
                llm_metrics={"provider": "guardrail_short_circuit", "cost_usd": 0.0, "latency_ms": 0.0},
            )

        all_history = history or []
        summary_metrics: dict[str, object] | None = None
        if len(all_history) > self.summary_trigger_turns:
            older_turns = all_history[: -self.window_turns]
            recent_turns = all_history[-self.window_turns :]
            active_summary, summary_metrics = self._summarize_older_history(
                older_turns, existing_summary=conversation_summary
            )
            memory_mode = "hybrid_summary_plus_window"
        else:
            recent_turns = all_history[-self.window_turns :]
            active_summary = conversation_summary
            memory_mode = "hybrid_summary_plus_window" if active_summary else "sliding_window"

        q_lower = question.lower()
        matched_results = [
            r
            for r in report.results
            if r.canonical_name.lower() in q_lower or r.raw_name.lower() in q_lower
        ]
        if not matched_results:
            matched_results = [
                r for r in sorted(report.results, key=_severity_sort_key)
                if r.flag not in (SeverityFlag.NORMAL, SeverityFlag.UNKNOWN)
            ][:2] or report.results[:2]

        marker_context = " ".join(r.canonical_name for r in matched_results)
        enriched_query = f"{question} {marker_context}".strip()
        hits = retriever.search(enriched_query, mode=retrieval_mode, top_k=top_k)
        evidence_text, citations, chunk_to_cid = build_citation_registry(hits)

        if self.llm_client.provider == "dummy":
            t0 = time.perf_counter()
            marker_snippets = [
                f"{r.canonical_name}: {r.display_value} {r.unit} ({r.flag.value.replace('_', ' ')})"
                for r in matched_results[:3]
            ]
            lead = f"Based on your lab report ({'; '.join(marker_snippets)}), " if marker_snippets else ""
            if hits:
                top_hit = hits[0]
                cid = chunk_to_cid[top_hit.chunk.chunk_id]
                excerpt = _select_best_sentences(
                    top_hit.chunk.text,
                    matched_results[0].flag if matched_results else SeverityFlag.NORMAL,
                    max_sentences=2,
                )
                extra_cite = ""
                if len(hits) > 1:
                    cid2 = chunk_to_cid[hits[1].chunk.chunk_id]
                    extra_cite = f" Additional context from {hits[1].chunk.test_title} [{cid2}] can help frame your discussion."
                answer = (
                    f"{lead}NIH MedlinePlus ({top_hit.chunk.test_title}) notes: {excerpt} [{cid}].{extra_cite} "
                    "Please discuss these findings with your healthcare provider for personalized medical guidance."
                )
            else:
                answer = (
                    f"{lead}no matching clinical guide excerpt was found in the local knowledge base. "
                    "Please review this question directly with your healthcare provider."
                )
            llm_metrics: dict[str, object] = {
                "provider": "dummy_extractive",
                "model": "extractive-nih-grounding",
                "prompt_version": PROMPT_VERSION,
                "memory_mode": memory_mode,
                "cost_usd": 0.0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        else:
            history_lines = "\n".join(
                f"{turn.role.upper()}: {turn.content}" for turn in recent_turns
            )
            user_prompt = (
                f"PATIENT LAB REPORT:\n{format_report_for_prompt(report)}\n\n"
                + (f"EARLIER CONVERSATION SUMMARY:\n{active_summary}\n\n" if active_summary else "")
                + (f"RECENT CHAT HISTORY:\n{history_lines}\n\n" if history_lines else "")
                + f"VERIFIED NIH MEDLINEPLUS EVIDENCE:\n{evidence_text}\n\n"
                + f"PATIENT QUESTION: {question}"
            )
            llm_resp = self.llm_client.generate_with_metrics(
                system_prompt=CHAT_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                json_mode=False,
                temperature=0.1,
            )
            answer = llm_resp.text.strip()
            s_prompt = int(summary_metrics["prompt_tokens"]) if summary_metrics else 0
            s_comp = int(summary_metrics["completion_tokens"]) if summary_metrics else 0
            s_tot = int(summary_metrics["total_tokens"]) if summary_metrics else 0
            s_cost = float(summary_metrics["cost_usd"]) if summary_metrics else 0.0
            s_lat = float(summary_metrics["latency_ms"]) if summary_metrics else 0.0
            llm_metrics = {
                "provider": llm_resp.provider,
                "model": llm_resp.model,
                "prompt_version": PROMPT_VERSION,
                "memory_mode": memory_mode,
                "prompt_tokens": llm_resp.prompt_tokens + s_prompt,
                "completion_tokens": llm_resp.completion_tokens + s_comp,
                "total_tokens": llm_resp.total_tokens + s_tot,
                "cost_usd": round(llm_resp.cost_usd + s_cost, 8),
                "latency_ms": round(llm_resp.latency_ms + s_lat, 2),
            }

        guardrail = verify_chat_output(answer, citations=citations, refused=False)
        return ChatResponse(
            question=question,
            answer=answer,
            citations=citations,
            refused=False,
            refusal_reason=None,
            conversation_summary=active_summary,
            guardrail_report=guardrail,
            llm_metrics=llm_metrics,
        )
