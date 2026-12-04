"""Versioned grounding prompts, medical disclaimers, and citation registry builders."""

from src.extraction.schemas import LabReport
from src.generation.schemas import Citation
from src.rag.schemas import RetrievedChunk

PROMPT_VERSION = "v1.0"

MEDICAL_DISCLAIMER = (
    "Medical Disclaimer: This summary is generated for educational and informational "
    "purposes only. It is not a medical diagnosis, prescription, or substitute for "
    "professional medical advice. Always review your lab results with a qualified "
    "healthcare provider."
)

EXPLAINER_SYSTEM_PROMPT = """You are a careful, patient-friendly clinical lab report explainer.
You will receive:
1. A patient's deterministically parsed lab report JSON (already evaluated for Low / Normal / High / Critical flags).
2. Numbered excerpts [1], [2], ... from verified NIH MedlinePlus clinical guides.

Strict rules you MUST follow:
- Use ONLY the provided lab report values and the numbered NIH MedlinePlus excerpts. Do NOT invent medical facts.
- Only cite an excerpt [n] if that excerpt actually discusses that biomarker. Never cite a number outside the provided list.
- If the provided NIH MedlinePlus excerpts do not cover a specific biomarker (for example, Urine pH, Specific Gravity, or Leukocyte Esterase), do NOT invent outside medical explanations or attach an unrelated citation—report only the exact value and deterministic flag from the LabReport, state clearly that "no dedicated NIH MedlinePlus guide was retrieved for this marker", set `citation_ids` to `[]`, and advise reviewing it with a healthcare provider.
- NEVER diagnose a medical condition ("you definitely have..."), prescribe medications or dosages, or advise stopping/changing any prescribed medication.
- If `critical_alerts` is non-empty, begin `overall_summary` with a clear urgent warning advising immediate medical review and reflect that urgency in `general_next_steps`.
- Keep explanations empathetic, concise, and in plain everyday English.
- Return ONLY valid JSON matching this schema:
{
  "overall_summary": "string (2-4 sentences)",
  "biomarker_explanations": [
    {
      "canonical_name": "string (exact canonical_name from lab report)",
      "summary": "string (2-3 plain-English sentences with inline [n] citations)",
      "citation_ids": [1]
    }
  ],
  "general_next_steps": ["string", "..."],
  "questions_for_doctor": ["string", "..."]
}"""

CHAT_SYSTEM_PROMPT = """You are a careful, patient-friendly clinical lab assistant answering a follow-up question.
You are given the patient's structured lab report summary and numbered NIH MedlinePlus excerpts [1], [2], ...

Strict rules you MUST follow:
- Ground every medical claim in the provided NIH MedlinePlus excerpts and cite them inline as [1], [2], etc.
- Reference the patient's exact lab numbers and deterministic flags accurately without doing new arithmetic on ranges.
- NEVER diagnose a condition, recommend starting or stopping medications, or suggest drug dosages.
- If the provided excerpts do not answer part of the question, clearly say so and suggest asking their doctor.
- Keep the response concise (3-6 sentences) and reassuring."""

MEMORY_SUMMARY_SYSTEM_PROMPT = """Summarize earlier patient conversation turns into 2-4 concise bullet points.
Capture ONLY patient-stated personal context (such as diet e.g. vegetarian/vegan, pregnancy, symptoms, lifestyle habits, medications mentioned) and previously discussed lab topics.
STRICT RULE: Do NOT copy, recalculate, or invent numeric lab values—the authoritative lab report is already pinned separately."""


def format_report_for_prompt(report: LabReport) -> str:
    """Serialize deterministic LabReport results into a clean readable prompt block."""
    lines = [f"Source File: {report.source_file}"]
    if report.critical_alerts:
        lines.append("CRITICAL ALERTS:")
        for alert in report.critical_alerts:
            lines.append(f"  - {alert}")
    lines.append("BIOMARKER RESULTS:")
    for r in report.results:
        ref = r.ref_range_raw or "N/A"
        lines.append(
            f"  - {r.canonical_name}: {r.display_value} {r.unit} "
            f"(Ref: {ref}) -> Flag: {r.flag.value}"
        )
    return "\n".join(lines)


def build_citation_registry(
    evidence_chunks: list[RetrievedChunk],
) -> tuple[str, list[Citation], dict[str, int]]:
    """Deduplicate retrieved chunks into numbered `[1]..[N]` citations for prompt grounding."""
    citations: list[Citation] = []
    chunk_to_cid: dict[str, int] = {}
    prompt_blocks: list[str] = []

    for hit in evidence_chunks:
        chunk = hit.chunk
        if chunk.chunk_id in chunk_to_cid:
            continue
        cid = len(citations) + 1
        chunk_to_cid[chunk.chunk_id] = cid
        snippet = chunk.text[:320].strip() + ("..." if len(chunk.text) > 320 else "")
        citations.append(
            Citation(
                citation_id=cid,
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                test_title=chunk.test_title,
                section=chunk.section,
                source_url=chunk.source_url,
                snippet=snippet,
            )
        )
        prompt_blocks.append(
            f"[{cid}] {chunk.test_title} — Section: {chunk.section}\n"
            f"URL: {chunk.source_url}\n"
            f"Text: {chunk.text}"
        )

    return "\n\n".join(prompt_blocks), citations, chunk_to_cid
