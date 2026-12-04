"""Structured biomarker extraction (rule-based table/text parser + optional LLM extractor)."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import re
from typing import Protocol

from src.extraction.rule_engine import (
    TEST_ALIASES,
    canonicalize_test_name,
    enrich_report,
    parse_reference_range,
)
from src.extraction.schemas import (
    CrossCheckAudit,
    CrossCheckItem,
    LabReport,
    LabResult,
    ParsedDocument,
)
from src.llm_client import LLMClient

_KNOWN_CANONICAL_NAMES = set(TEST_ALIASES.values())


class BaseExtractor(Protocol):
    """Protocol for structured lab report extractors."""

    def extract(self, doc: ParsedDocument, redacted_text: str) -> LabReport: ...


# Column header keywords used to map columns across varying lab report templates
_HEADER_KEYWORDS: dict[str, tuple[str, ...]] = {
    "test": ("test", "parameter", "investigation", "analyte", "biomarker"),
    "value": ("result", "observed value", "value", "observed"),
    "unit": ("unit", "units", "uom"),
    "range": ("reference", "normal range", "ref range", "interval", "biological"),
    "flag": ("flag", "status", "remark", "alert"),
}

_NUMBER_RE = re.compile(r"^-?\d[\d,]*(?:\.\d+)?$")
_RANGE_CELL_RE = re.compile(
    r"(?:<=|>=|<|>|≤|≥)\s*-?\d[\d,]*(?:\.\d+)?|"
    r"-?\d[\d,]*(?:\.\d+)?\s*(?:-|–|—|to)\s*-?\d[\d,]*(?:\.\d+)?",
    re.IGNORECASE,
)


def _detect_column_map(header_row: list[str]) -> dict[str, int]:
    """Identify column indices from a table header row regardless of column order."""
    col_map: dict[str, int] = {}
    for idx, cell in enumerate(header_row):
        low = cell.lower().strip()
        for role, keywords in _HEADER_KEYWORDS.items():
            if role not in col_map and any(kw in low for kw in keywords):
                col_map[role] = idx
                break
    return col_map


def _parse_numeric(val_str: str) -> float | None:
    """Parse a numeric biomarker measurement, stripping stray leading/trailing flag markers."""
    cleaned = val_str.strip().replace(",", "")
    # Handle both leading ("L 24.1", "HH 435", "A 8.5") and trailing ("14.2 H", "6.4*") flags.
    # Keep standalone 'A' (Abnormal) case-sensitive so lowercase prose like 'a 5' does not parse.
    match = re.match(
        r"^(?:(?:(?i:LL|HH|L|H|\*+)\s+)|(?:A\s+))?(-?\d+(?:\.\d+)?)(?:\s*(?i:LL|HH|L|H|\*+))?$",
        cleaned,
    )
    if not match:
        return None
    return float(match.group(1))


class RuleBasedExtractor:
    """Extracts lab results from bordered PDF tables and aligned borderless lines."""

    def extract(self, doc: ParsedDocument, redacted_text: str) -> LabReport:
        results: list[LabResult] = []
        seen_keys: set[tuple[str, float]] = set()

        # 1. Primary path: bordered tables extracted by pdfplumber
        for table in doc.tables:
            for row_result in self._extract_from_table(table):
                dedup_key = (row_result.canonical_name, row_result.display_value)
                if dedup_key not in seen_keys:
                    seen_keys.add(dedup_key)
                    results.append(row_result)

        # 2. Secondary path: aligned text rows (handles borderless Template C reports)
        if not results:
            for text_result in self._extract_from_aligned_text(redacted_text):
                dedup_key = (text_result.canonical_name, text_result.display_value)
                if dedup_key not in seen_keys:
                    seen_keys.add(dedup_key)
                    results.append(text_result)

        raw_report = LabReport(
            source_file=doc.source_file,
            results=results,
            extractor_used="rule_based",
            input_type=doc.input_type,
        )
        return enrich_report(raw_report)

    def _extract_from_table(self, table: list[list[str]]) -> list[LabResult]:
        if len(table) < 2:
            return []

        col_map: dict[str, int] = {}
        start_idx = 0
        for i, row in enumerate(table[:3]):
            candidate = _detect_column_map(row)
            if "test" in candidate and "value" in candidate:
                col_map = candidate
                start_idx = i + 1
                break

        if not col_map:
            return []

        extracted: list[LabResult] = []
        for row in table[start_idx:]:
            if len(row) <= max(col_map.values()):
                continue
            raw_name = row[col_map["test"]].strip()
            val_text = row[col_map["value"]].strip()
            if not raw_name or not val_text:
                continue

            value = _parse_numeric(val_text)
            if value is None:
                # Skip panel subheader rows (e.g., "COMPLETE BLOOD COUNT")
                continue

            unit = row[col_map["unit"]].strip() if "unit" in col_map else ""
            ref_range = row[col_map["range"]].strip() if "range" in col_map else None
            canonical = canonicalize_test_name(raw_name)

            extracted.append(
                LabResult(
                    raw_name=raw_name,
                    canonical_name=canonical,
                    value=value,
                    unit=unit,
                    ref_range_raw=ref_range or None,
                )
            )
        return extracted

    def _extract_from_aligned_text(self, text: str) -> list[LabResult]:
        """Parse multi-column text lines separated by 2+ spaces (borderless layouts)."""
        extracted: list[LabResult] = []
        col_map: dict[str, int] = {}

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue

            # Split columns separated by 2 or more spaces (preserved by layout=True)
            parts = [p.strip() for p in re.split(r"\s{2,}", line) if p.strip()]
            if len(parts) < 2:
                continue

            # Detect header line and update column ordering dynamically
            header_candidate = _detect_column_map(parts)
            if "test" in header_candidate and "value" in header_candidate:
                col_map = header_candidate
                continue

            # If we have a detected header map matching row width
            if col_map and len(parts) >= 3 and max(col_map.values()) < len(parts):
                raw_name = parts[col_map["test"]]
                value = _parse_numeric(parts[col_map["value"]])
                if value is not None:
                    unit = parts[col_map["unit"]] if "unit" in col_map else ""
                    ref_range = parts[col_map["range"]] if "range" in col_map else None
                    extracted.append(
                        LabResult(
                            raw_name=raw_name,
                            canonical_name=canonicalize_test_name(raw_name),
                            value=value,
                            unit=unit,
                            ref_range_raw=ref_range or None,
                        )
                    )
                    continue

            # Heuristic fallback for lines where column count shifted slightly
            parsed = self._parse_unmapped_columns(parts)
            if parsed is not None:
                extracted.append(parsed)

        return extracted

    def _parse_unmapped_columns(self, parts: list[str]) -> LabResult | None:
        """Infer test_name, numeric value, range, and unit from split row columns."""
        if len(parts) < 3:
            return None

        raw_name = parts[0]
        # Avoid false positives on metadata lines
        if ":" in raw_name or _NUMBER_RE.match(raw_name):
            return None

        value_idx: int | None = None
        value: float | None = None
        for idx in range(1, len(parts)):
            val = _parse_numeric(parts[idx])
            if val is not None:
                value_idx = idx
                value = val
                break

        if value is None or value_idx is None:
            return None

        ref_range: str | None = None
        unit = ""
        for idx, cell in enumerate(parts):
            if idx <= value_idx:
                continue
            if ref_range is None and _RANGE_CELL_RE.search(cell):
                ref_range = cell
            elif not unit and cell.upper() not in (
                "HIGH",
                "LOW",
                "NORMAL",
                "CRITICAL",
                "H",
                "L",
                "HH",
                "LL",
                "A",
                "*",
            ):
                unit = cell

        return LabResult(
            raw_name=raw_name,
            canonical_name=canonicalize_test_name(raw_name),
            value=value,
            unit=unit,
            ref_range_raw=ref_range,
        )


_LLM_EXTRACTION_SYSTEM_PROMPT = """You are a clinical data extraction engine.
Given redacted laboratory report text, extract every lab test result (numeric OR qualitative such as Negative/Positive) into strict JSON.
Do NOT invent values or perform clinical diagnosis.

Extraction rules:
- Completely ignore patient identifiers, headers/footers, Arabic metadata, branch names, phone numbers, and general footnote comments.
- If a test has a numeric value, set `"value": <float>` and `"value_text": null`.
- If a test has a qualitative result (e.g., "Negative", "Non-Reactive", "Positive 1/20"), set `"value": null` and `"value_text": "<exact string>"`.
- If a reference range has multiple risk tiers (e.g., Desirable / Optimal / Borderline High / High Risk), put the normal/desirable/optimal threshold in `"ref_range_raw"` (e.g., `"< 200"`, `">= 60"`, `"< 100"`).
- If a CBC differential table has both Percentage (%) and Absolute Count columns for the same cell type (e.g., Neutrophils, Lymphocytes), emit distinct rows such as `"Neutrophils (%)"` and `"Neutrophils (Absolute)"` with their respective units and ranges.

Return ONLY a JSON object with schema:
{
  "results": [
    {
      "raw_name": "string (exact test name from report)",
      "canonical_name": "string",
      "value": 0.0,
      "value_text": "string or null",
      "unit": "string",
      "ref_range_raw": "string or null"
    }
  ]
}"""

_VISION_EXTRACTION_SYSTEM_PROMPT = _LLM_EXTRACTION_SYSTEM_PROMPT.replace(
    "Given redacted laboratory report text,",
    "Given scanned/photographed laboratory report page image(s) (which may contain bilingual Arabic/English headers or logos),",
)

_LLM_CROSSCHECK_SYSTEM_PROMPT = """You are a clinical data extraction and verification engine.
Given BOTH locally redacted laboratory report text AND a JSON draft of biomarkers extracted by a local rule parser, cross-check and complete the extraction into strict JSON.
Do NOT invent values or perform clinical diagnosis.

Verification & completion rules:
- Check every draft marker against the redacted report text: fix missing or multi-line reference ranges (e.g., `Adult: 30 - 100 Normal Level`), correct shifted units/values, and drop any false positives from footnote or interpretation paragraphs.
- Add EVERY lab test result from ANY page of the report that the rule parser missed (including leading-flag entries such as `L 24.1`, qualitative results like Positive/Negative, multi-line test rows, or separate vitamin/hormone pages).
- Completely ignore patient identifiers, headers/footers, Arabic metadata, branch names, phone numbers, and general footnote comments.
- If a test has a numeric value, set `"value": <float>` and `"value_text": null` (strip leading/trailing flags like `L`, `H`, `LL`, `HH`, `*`).
- If a test has a qualitative result (e.g., "Negative", "Non-Reactive", "Positive 1/20"), set `"value": null` and `"value_text": "<exact string>"`.
- If a reference range has multiple risk tiers (e.g., Desirable / Optimal / Borderline High / High Risk, or Adult vs Pediatric), put the primary adult normal/desirable/optimal interval in `"ref_range_raw"` (e.g., `"30 - 100 Normal Level"`, `"< 200"`, `">= 60"`).
- If a CBC differential table has both Percentage (%) and Absolute Count columns for the same cell type (e.g., Neutrophils, Lymphocytes), emit distinct rows such as `"Neutrophils (%)"` and `"Neutrophils (Absolute)"` with their respective units and ranges.

Return ONLY the complete, verified JSON object with schema:
{
  "results": [
    {
      "raw_name": "string (exact test name from report)",
      "canonical_name": "string",
      "value": 0.0,
      "value_text": "string or null",
      "unit": "string",
      "ref_range_raw": "string or null"
    }
  ]
}"""


def _parse_llm_results_json(raw_json: str) -> list[LabResult]:
    """Parse LLM JSON payload safely, supporting both numeric and qualitative lab entries."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_json.strip())
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise
        payload = json.loads(match.group(0))

    parsed_results: list[LabResult] = []
    for item in payload.get("results", []):
        if not isinstance(item, dict):
            continue
        raw_name = str(item.get("raw_name") or item.get("canonical_name") or "").strip()
        if not raw_name:
            continue
        canonical_name = str(item.get("canonical_name") or raw_name).strip()
        unit = str(item.get("unit") or "").strip()
        ref_raw = item.get("ref_range_raw")
        ref_range_raw = str(ref_raw).strip() if ref_raw not in (None, "") else None

        raw_val = item.get("value")
        raw_vtext = item.get("value_text")
        value: float | None = None
        value_text: str | None = (
            str(raw_vtext).strip() if raw_vtext not in (None, "") else None
        )

        if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
            value = float(raw_val)
        elif isinstance(raw_val, str) and raw_val.strip():
            num_attempt = _parse_numeric(raw_val)
            if num_attempt is not None:
                value = num_attempt
            elif value_text is None:
                value_text = raw_val.strip()

        if value is None and value_text is None:
            continue

        parsed_results.append(
            LabResult(
                raw_name=raw_name,
                canonical_name=canonical_name,
                value=value,
                value_text=value_text,
                unit=unit,
                ref_range_raw=ref_range_raw,
            )
        )
    return parsed_results


def merge_rule_and_llm_results(
    rule_report: LabReport, llm_results: list[LabResult]
) -> list[LabResult]:
    """Merge verified LLM extractions with rule-based rows, preserving valid missed markers."""
    rule_by_canonical: dict[str, LabResult] = {}
    rule_by_raw: dict[str, LabResult] = {}
    for r in rule_report.results:
        c_key = canonicalize_test_name(r.canonical_name or r.raw_name).lower().strip()
        raw_key = r.raw_name.lower().strip()
        rule_by_canonical.setdefault(c_key, r)
        rule_by_raw.setdefault(raw_key, r)

    merged: list[LabResult] = []
    seen_canonical: set[str] = set()
    seen_raw: set[str] = set()
    seen_dedup: set[tuple[str, str]] = set()

    for item in llm_results:
        canon = canonicalize_test_name(item.canonical_name or item.raw_name)
        c_key = canon.lower().strip()
        raw_key = item.raw_name.lower().strip()
        matched_rule = rule_by_canonical.get(c_key) or rule_by_raw.get(raw_key)

        unit = item.unit.strip()
        ref_range_raw = item.ref_range_raw.strip() if item.ref_range_raw else None
        if matched_rule is not None:
            if not unit:
                unit = matched_rule.unit
            if not ref_range_raw:
                ref_range_raw = matched_rule.ref_range_raw

        merged_item = item.model_copy(
            update={
                "canonical_name": canon,
                "unit": unit,
                "ref_range_raw": ref_range_raw,
            }
        )
        dedup_key = (c_key, merged_item.display_value.lower().strip())
        if dedup_key not in seen_dedup:
            seen_dedup.add(dedup_key)
            merged.append(merged_item)
        seen_canonical.add(c_key)
        seen_raw.add(raw_key)

    # Safety net: preserve genuine clinical rule rows if the LLM silently omitted them
    for rule_item in rule_report.results:
        c_name = canonicalize_test_name(rule_item.canonical_name or rule_item.raw_name)
        c_key = c_name.lower().strip()
        raw_key = rule_item.raw_name.lower().strip()
        if c_key in seen_canonical or raw_key in seen_raw:
            continue

        is_known = c_name in _KNOWN_CANONICAL_NAMES
        has_unit_and_range = bool(rule_item.unit.strip()) and (
            parse_reference_range(rule_item.ref_range_raw) != (None, None, None)
        )
        if not (is_known or has_unit_and_range):
            continue

        dedup_key = (c_key, rule_item.display_value.lower().strip())
        if dedup_key not in seen_dedup:
            seen_dedup.add(dedup_key)
            merged.append(rule_item.model_copy(update={"canonical_name": c_name}))

    return merged


_BOILERPLATE_SUBSTRINGS = (
    "processed at:",
    "computer generated",
    "consultant pathologist",
    "registered office",
    "if test results are alarming",
    "all lab results are subject",
    "sample quality",
    "collected :",
    "received :",
    "reported :",
)
_UNIT_VALUE_SIGNAL_RE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:mg/dl|g/dl|gm/dl|ng/ml|pg/ml|uiu/ml|miu/l|u/l|iu/l|meq/l|mmol/l|%|fl|pg|/ul|/µl|/hpf|mm/hr)\b",
    re.IGNORECASE,
)


def _compact_report_text_for_llm(
    redacted_text: str, threshold_chars: int = 10_000
) -> str:
    """Strip repetitive multi-page footers and long textbook prose while keeping all lab rows intact."""
    if len(redacted_text) <= threshold_chars:
        return redacted_text

    lines = redacted_text.splitlines()
    freq = Counter(line.strip() for line in lines if line.strip())
    kept: list[str] = []
    in_prose_section = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        low = stripped.lower()

        if freq[stripped] >= 3 and (
            any(tok in low for tok in _BOILERPLATE_SUBSTRINGS)
            or re.search(r"\bpage\s+\d+\s+of\s+\d+\b", low)
        ):
            in_prose_section = False
            continue

        if low.startswith(("clinical significance", "interpretation", "introduction :")):
            in_prose_section = True
            continue

        has_lab_signal = bool(_UNIT_VALUE_SIGNAL_RE.search(stripped))
        if len(stripped) > 160 and not has_lab_signal:
            continue
        if in_prose_section and len(stripped) > 90 and not has_lab_signal:
            continue

        if has_lab_signal or len(stripped) < 70:
            in_prose_section = False

        kept.append(stripped)

    return "\n".join(kept)


def _split_text_chunks(text: str, max_chars: int = 9_500) -> list[str]:
    """Split compacted report text on newline boundaries so huge multi-page PDFs stay fast and reliable."""
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    current: list[str] = []
    cur_len = 0
    for line in text.splitlines():
        line_len = len(line) + 1
        if current and cur_len + line_len > max_chars:
            chunks.append("\n".join(current))
            current = [line]
            cur_len = line_len
        else:
            current.append(line)
            cur_len += line_len
    if current:
        chunks.append("\n".join(current))
    return chunks


class LLMExtractor:
    """Extracts structured LabReport JSON from redacted text via an LLM, then applies deterministic rules."""

    def __init__(self, client: LLMClient | None = None) -> None:
        self.client = client or LLMClient()

    def _run_chunk_tasks(self, worker, items: list) -> list[list[LabResult]]:
        """Execute chunked LLM calls in parallel for Gemini/OpenAI or sequentially for Groq."""
        if len(items) <= 1:
            return [worker(items[0])] if items else []
        if self.client.provider == "groq":
            return [worker(item) for item in items]
        with ThreadPoolExecutor(max_workers=min(2, len(items))) as pool:
            return list(pool.map(worker, items))

    def extract(self, doc: ParsedDocument, redacted_text: str) -> LabReport:
        compacted = _compact_report_text_for_llm(redacted_text)
        chunks = _split_text_chunks(compacted, max_chars=9_500)

        def _extract_chunk(chunk_text: str) -> list[LabResult]:
            raw_json = self.client.generate(
                system_prompt=_LLM_EXTRACTION_SYSTEM_PROMPT,
                user_prompt=f"Extract all lab test rows from this redacted report:\n\n{chunk_text}",
                json_mode=True,
                temperature=0.0,
            )
            return _parse_llm_results_json(raw_json)

        per_chunk = self._run_chunk_tasks(_extract_chunk, chunks)
        parsed_results: list[LabResult] = []
        seen_dedup: set[tuple[str, str]] = set()
        for chunk_rows in per_chunk:
            for item in chunk_rows:
                canon = canonicalize_test_name(item.canonical_name or item.raw_name)
                dedup_key = (canon.lower().strip(), item.display_value.lower().strip())
                if dedup_key not in seen_dedup:
                    seen_dedup.add(dedup_key)
                    parsed_results.append(item)

        report = LabReport(
            source_file=doc.source_file,
            results=parsed_results,
            extractor_used=f"llm:{self.client.provider}/{self.client.model}",
            input_type=doc.input_type,
        )
        return enrich_report(report)

    def recheck_and_merge(
        self, doc: ParsedDocument, redacted_text: str, rule_report: LabReport
    ) -> LabReport:
        """Cross-check rule-extracted draft biomarkers with the LLM and recover missed rows."""
        compacted = _compact_report_text_for_llm(redacted_text)
        chunks = _split_text_chunks(compacted, max_chars=9_500)

        all_draft_rows = [
            {
                "raw_name": r.raw_name,
                "canonical_name": r.canonical_name,
                "value": r.value,
                "value_text": r.value_text,
                "unit": r.unit,
                "ref_range_raw": r.ref_range_raw,
            }
            for r in rule_report.results
        ]

        def _recheck_chunk(chunk_text: str) -> list[LabResult]:
            if len(chunks) > 1:
                low_chunk = chunk_text.lower()
                draft_rows = [
                    row
                    for row in all_draft_rows
                    if row["raw_name"].lower() in low_chunk
                    or row["canonical_name"].lower() in low_chunk
                ]
            else:
                draft_rows = all_draft_rows

            user_prompt = (
                "Rule-based draft extraction (verify, fix multi-line ranges/units, drop false positives, and add any missed lab rows):\n"
                f"{json.dumps({'results': draft_rows}, indent=2)}\n\n"
                f"Complete redacted lab report text:\n{chunk_text}"
            )
            raw_json = self.client.generate(
                system_prompt=_LLM_CROSSCHECK_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                json_mode=True,
                temperature=0.0,
            )
            return _parse_llm_results_json(raw_json)

        per_chunk = self._run_chunk_tasks(_recheck_chunk, chunks)
        parsed_results = [row for chunk_rows in per_chunk for row in chunk_rows]
        merged_results = merge_rule_and_llm_results(rule_report, parsed_results)

        report = LabReport(
            source_file=doc.source_file,
            results=merged_results,
            extractor_used=f"hybrid_rule_llm:{self.client.provider}/{self.client.model}",
            input_type=doc.input_type,
        )
        enriched = enrich_report(report)
        audit = build_crosscheck_audit(rule_report, parsed_results, enriched)
        return enriched.model_copy(update={"crosscheck_audit": audit})


def build_crosscheck_audit(
    rule_report: LabReport, llm_results: list[LabResult], final_report: LabReport
) -> CrossCheckAudit:
    """Build Human-in-the-Loop comparison audit between RuleBasedExtractor and LLMExtractor."""
    rule_by_key: dict[str, LabResult] = {}
    for r in rule_report.results:
        c_key = canonicalize_test_name(r.canonical_name or r.raw_name).lower().strip()
        raw_key = r.raw_name.lower().strip()
        rule_by_key.setdefault(c_key, r)
        rule_by_key.setdefault(raw_key, r)

    llm_by_key: dict[str, LabResult] = {}
    for l in llm_results:
        c_key = canonicalize_test_name(l.canonical_name or l.raw_name).lower().strip()
        raw_key = l.raw_name.lower().strip()
        llm_by_key.setdefault(c_key, l)
        llm_by_key.setdefault(raw_key, l)

    items: list[CrossCheckItem] = []
    agreed = llm_recovered = range_updated = disagreement = rule_preserved = 0

    for res in final_report.results:
        c_key = res.canonical_name.lower().strip()
        raw_key = res.raw_name.lower().strip()
        r_match = rule_by_key.get(c_key) or rule_by_key.get(raw_key)
        l_match = llm_by_key.get(c_key) or llm_by_key.get(raw_key)

        if r_match is None and l_match is not None:
            status = "llm_recovered"
            llm_recovered += 1
        elif r_match is not None and l_match is None:
            status = "rule_preserved"
            rule_preserved += 1
        elif r_match is not None and l_match is not None:
            if r_match.value is not None and l_match.value is not None:
                tol = max(1e-2, abs(l_match.value) * 1e-3)
                val_same = abs(r_match.value - l_match.value) <= tol
            else:
                val_same = (
                    r_match.display_value.lower().strip()
                    == l_match.display_value.lower().strip()
                )
            if not val_same:
                status = "value_disagreement"
                disagreement += 1
            elif (r_match.ref_range_raw or "").strip() != (l_match.ref_range_raw or "").strip():
                status = "range_updated"
                range_updated += 1
            else:
                status = "agreed"
                agreed += 1
        else:
            status = "agreed"
            agreed += 1

        items.append(
            CrossCheckItem(
                canonical_name=res.canonical_name,
                status=status,
                rule_value=r_match.display_value if r_match else None,
                llm_value=l_match.display_value if l_match else None,
                rule_ref_range=r_match.ref_range_raw if r_match else None,
                llm_ref_range=l_match.ref_range_raw if l_match else None,
                final_value=f"{res.display_value} {res.unit}".strip(),
                final_flag=res.flag,
            )
        )

    agreement_rate = round((agreed + range_updated) / len(items), 4) if items else 1.0
    return CrossCheckAudit(
        ran_crosscheck=True,
        rule_count=len(rule_report.results),
        llm_count=len(llm_results),
        final_count=len(final_report.results),
        agreed_count=agreed,
        llm_recovered_count=llm_recovered,
        range_updated_count=range_updated,
        disagreement_count=disagreement,
        rule_preserved_count=rule_preserved,
        agreement_rate=agreement_rate,
        items=items,
    )


class VisionLLMExtractor:
    """Extracts structured LabReport JSON directly from page images via a multimodal Vision LLM."""

    def __init__(self, client: LLMClient | None = None) -> None:
        self.client = client or LLMClient()

    def extract(self, doc: ParsedDocument, redacted_text: str = "") -> LabReport:
        if not doc.image_b64_pages:
            raise ValueError(
                f"No rasterized page images available on '{doc.source_file}' for Vision extraction."
            )

        hint = (
            f"\n\nOptional local OCR hint (already PII-masked):\n{redacted_text}"
            if redacted_text.strip()
            else ""
        )
        raw_json = self.client.generate_vision(
            system_prompt=_VISION_EXTRACTION_SYSTEM_PROMPT,
            user_prompt=(
                f"Extract every lab test row from this {doc.page_count}-page laboratory report.{hint}"
            ),
            image_b64_list=doc.image_b64_pages,
            mime_type="image/jpeg",
            json_mode=True,
            temperature=0.0,
        )
        parsed_results = _parse_llm_results_json(raw_json)

        report = LabReport(
            source_file=doc.source_file,
            results=parsed_results,
            extractor_used=f"vision:{self.client.provider}/{self.client.model}",
            input_type=doc.input_type,
        )
        return enrich_report(report)
