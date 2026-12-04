"""2-Stage Semantic Cross-Lab Entity Resolution (BAAI/bge-small-en-v1.5 + LLM Equivalence Check).

Replaces brittle hardcoded cross-lab alias tables:
1. Pass 1: Exact normalized label matching (fast, 0 LLM cost).
2. Stage 1: Local Bi-Encoder embedding (`bge-small-en-v1.5`) candidate generation
   filtered strictly by compatible harmonized unit dimensions.
3. Stage 2: Compact single-batch LLM clinical equivalence verification (or guarded
   local-embedding fallback in offline `dummy` mode).
"""

import json
import re
from typing import Literal

from fastembed import TextEmbedding
import numpy as np
from pydantic import BaseModel

from src.config import settings
from src.llm_client import LLMClient

_SPECIMEN_METHOD_SUFFIX_RE = re.compile(
    r"\s*(?:,\s*(?:serum|plasma|edta\s*blood|whole\s*blood|blood|urine)|by\s+hplc)\b",
    re.IGNORECASE,
)

# Generic modifiers that change the underlying clinical analyte/scale when asymmetric.
# Intentionally excludes 'cv' so standard RDW-CV matches RDW (%).
_CONFLICTING_MODIFIERS: tuple[str, ...] = (
    "non-hdl",
    "non hdl",
    "vldl",
    "tibc",
    "uibc",
    "binding",
    "capacity",
    "saturation",
    "direct",
    "indirect",
    "abs",
    "absolute",
    "sd",
    "free",
    "urea",
    "bun",
    "nitrogen",
    "urin",
    "stool",
    "ratio",
    "hpf",
)

_EQUIVALENCE_SYSTEM_PROMPT = """You are a clinical pathology standardization expert.
You will receive candidate biomarker pairs comparing a test from Report A and a test from Report B (each with its name, unit, and printed reference interval).

For EACH pair, determine whether the two tests measure the EXACT SAME clinical analyte on a comparable or unit-convertible scale:
- Return `same: true` when they are synonymous lab labels for the same analyte (e.g., "25 OH Cholecalciferol (D2+D3)" vs "Vitamin D - 25-Hydroxy, Serum"; "Vitamin B - 12 Level" vs "Vitamin B12, Serum"; "Haemoglobin [G%]" vs "Hemoglobin (HB) [g/dL]"; "Total WBC Count [/uL]" vs "WBC -Total Leucocytes Count [10^3/uL]"; "Red Blood Cells" vs "RBC Count"; "Neutrophil [%]" vs "Neutrophils [%]").
- Return `same: false` when they are DIFFERENT assays, fractions, or scales, even if they sound similar (e.g., "Urea, Serum" vs "Blood Urea Nitrogen (BUN)" — different molecular weight/reference range; "Iron, Serum" vs "TIBC" or "UIBC" or "% Iron Saturation"; "HDL Cholesterol" vs "Non HDL Cholesterol"; "Direct Bilirubin" vs "Indirect Bilirubin" vs "Total Bilirubin"; "Neutrophils [%]" vs "Neutrophils (Abs) [10^3/uL]"; "RDW-CV [%]" vs "RDW-SD [fL]"; "Free T4" vs "Total T4"; "Urine RBCs" vs "Blood RBC Count").

Return ONLY valid JSON:
{
  "matches": [
    {
      "pair_id": 0,
      "same": true,
      "canonical_label": "clean standard biomarker name (e.g., Vitamin D, Hemoglobin, WBC Count)",
      "reason": "brief 1-sentence clinical justification"
    }
  ]
}"""


class MatchDecision(BaseModel):
    """Resolved match connecting an incoming report marker to an existing tracked series."""

    target_idx: int
    canonical_label: str
    method: Literal["exact", "embedding+llm", "embedding_offline"]
    similarity: float
    reason: str = ""


def normalize_label_for_exact(raw_name: str) -> str:
    """Normalize punctuation, specimen suffixes, and minor British/US/spacing variants."""
    text = (raw_name or "").strip().lower()
    text = _SPECIMEN_METHOD_SUFFIX_RE.sub("", text)
    text = text.replace("haem", "hem").replace("leucocyt", "leukocyt")
    text = re.sub(r"[\-_/,.:;()\[\]]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\b([bt])\s+(\d+)\b", r"\1\2", text)
    return text


def clean_display_label(raw_name: str) -> str:
    """Tidy raw lab label for clean UI display without forcing hardcoded aliases."""
    cleaned = _SPECIMEN_METHOD_SUFFIX_RE.sub("", (raw_name or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;-")
    return cleaned or raw_name


def unit_dimension_tag(harm_unit: str, is_numeric: bool) -> str:
    """Group units into compatible dimensions so incompatible units (e.g. % vs fL) never merge."""
    if not is_numeric:
        return "qualitative"
    u = harm_unit.lower().strip()
    if u in ("%", "ratio"):
        return "percent"
    if u in ("fl",):
        return "volume_fl"
    if u in ("pg",):
        return "mass_pg"
    if "10^3" in u or "10^6" in u or u in ("/ul", "cells/ul", "/mm3"):
        return "cell_count"
    return "lab_value"


def _extract_modifiers(text: str) -> set[str]:
    low = (text or "").lower()
    found: set[str] = set()
    for mod in _CONFLICTING_MODIFIERS:
        if " " in mod or "-" in mod:
            if mod in low:
                found.add(mod.replace("-", " "))
        elif re.search(rf"\b{re.escape(mod)}\b", low):
            found.add(mod)
        elif mod == "urin" and "urin" in low:
            found.add("urin")
    # Pair "total" carefully with direct/indirect or free
    return found


def _offline_semantic_conflict(raw_a: str, raw_b: str) -> bool:
    """Return True when two labels carry conflicting clinical analyte/scale modifiers."""
    mods_a = _extract_modifiers(raw_a)
    mods_b = _extract_modifiers(raw_b)
    if mods_a != mods_b:
        return True
    # Also guard direct vs indirect / total cholesterol vs ldl/hdl
    low_a = normalize_label_for_exact(raw_a)
    low_b = normalize_label_for_exact(raw_b)
    for token in ("ldl", "hdl", "t3", "t4", "a1c", "b12"):
        in_a = bool(re.search(rf"\b{token}\b", low_a))
        in_b = bool(re.search(rf"\b{token}\b", low_b))
        if in_a != in_b:
            return True
    return False


def _is_initialism_match(raw_a: str, raw_b: str) -> bool:
    """Detect acronym <-> full-phrase equivalence (e.g., 'RBC Count' <-> 'Red Blood Cells')."""
    words_a = re.findall(r"[a-z]+", normalize_label_for_exact(raw_a))
    words_b = re.findall(r"[a-z]+", normalize_label_for_exact(raw_b))
    if not words_a or not words_b:
        return False

    for ac_words, full_words in ((words_a, words_b), (words_b, words_a)):
        initials = "".join(w[0] for w in full_words if w not in ("count", "total", "level", "test"))
        for tok in ac_words:
            if 2 <= len(tok) <= 5 and initials and (tok == initials or initials.startswith(tok)):
                return True
    return False


class SemanticEntityMatcher:
    """Matches equivalent biomarkers across labs using local embeddings + optional LLM verification."""

    def __init__(
        self,
        embedder: TextEmbedding | None = None,
        llm_client: LLMClient | None = None,
        candidate_threshold: float = 0.60,
        offline_threshold: float = 0.75,
    ) -> None:
        self._embedder = embedder
        self.llm_client = llm_client
        self.candidate_threshold = candidate_threshold
        self.offline_threshold = offline_threshold

    def _get_embedder(self) -> TextEmbedding:
        if self._embedder is None:
            self._embedder = TextEmbedding(model_name=settings.embedding_model)
        return self._embedder

    def match_entries(
        self,
        existing: list[dict],
        incoming: list[dict],
    ) -> dict[int, MatchDecision]:
        """Match each `incoming` index (1-to-1) to an `existing` index where clinically equivalent."""
        if not existing or not incoming:
            return {}

        decisions: dict[int, MatchDecision] = {}
        used_existing: set[int] = set()

        # Pass 1: Exact normalized label match within identical unit dimension
        ex_norm_raw = [normalize_label_for_exact(e["raw_name"]) for e in existing]
        inc_norm_raw = [normalize_label_for_exact(i["raw_name"]) for i in incoming]

        for inc_idx, inc in enumerate(incoming):
            inc_key = inc_norm_raw[inc_idx]
            if not inc_key:
                continue
            for ex_idx, ex in enumerate(existing):
                if ex_idx in used_existing or ex["dim_tag"] != inc["dim_tag"]:
                    continue
                if ex_norm_raw[ex_idx] == inc_key:
                    used_existing.add(ex_idx)
                    decisions[inc_idx] = MatchDecision(
                        target_idx=ex_idx,
                        canonical_label=ex["display_name"],
                        method="exact",
                        similarity=1.0,
                        reason="Exact normalized label match",
                    )
                    break

        unmatched_inc = [i for i in range(len(incoming)) if i not in decisions]
        unmatched_ex = [j for j in range(len(existing)) if j not in used_existing]
        if not unmatched_inc or not unmatched_ex:
            return decisions

        # Stage 1: Bi-encoder embedding cosine similarity matrix
        ex_texts = [clean_display_label(existing[j]["raw_name"]) for j in unmatched_ex]
        inc_texts = [clean_display_label(incoming[i]["raw_name"]) for i in unmatched_inc]
        embedder = self._get_embedder()
        vecs = np.asarray(list(embedder.embed(ex_texts + inc_texts)), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        vecs = vecs / norms
        ex_vecs = vecs[: len(ex_texts)]
        inc_vecs = vecs[len(ex_texts) :]
        sim_matrix = inc_vecs @ ex_vecs.T

        # Gather top-2 compatible candidates per unmatched incoming biomarker
        candidates: list[dict] = []
        for r_pos, inc_idx in enumerate(unmatched_inc):
            inc = incoming[inc_idx]
            row_cands: list[tuple[float, int]] = []
            for c_pos, ex_idx in enumerate(unmatched_ex):
                if existing[ex_idx]["dim_tag"] != inc["dim_tag"]:
                    continue
                sim = float(sim_matrix[r_pos, c_pos])
                if sim >= self.candidate_threshold:
                    row_cands.append((sim, ex_idx))
            row_cands.sort(key=lambda x: x[0], reverse=True)
            for sim, ex_idx in row_cands[:2]:
                candidates.append(
                    {
                        "pair_id": len(candidates),
                        "inc_idx": inc_idx,
                        "ex_idx": ex_idx,
                        "similarity": round(sim, 4),
                    }
                )

        if not candidates:
            return decisions

        # Keep verification prompt compact when comparing large panels across labs
        if len(candidates) > 30:
            best_by_inc: dict[int, dict] = {}
            for cand in candidates:
                inc_idx = cand["inc_idx"]
                if inc_idx not in best_by_inc or cand["similarity"] > best_by_inc[inc_idx]["similarity"]:
                    best_by_inc[inc_idx] = cand
            candidates = []
            for idx, cand in enumerate(
                sorted(best_by_inc.values(), key=lambda c: c["inc_idx"])
            ):
                candidates.append({**cand, "pair_id": idx})

        # Stage 2A: Live LLM clinical equivalence verification
        if self.llm_client is not None and self.llm_client.provider != "dummy":
            llm_decisions = self._verify_with_llm(existing, incoming, candidates)
            if llm_decisions is not None:
                verified_pairs = sorted(
                    [c for c in candidates if llm_decisions.get(c["pair_id"], {}).get("same") is True],
                    key=lambda c: c["similarity"],
                    reverse=True,
                )
                for cand in verified_pairs:
                    inc_idx = cand["inc_idx"]
                    ex_idx = cand["ex_idx"]
                    if inc_idx in decisions or ex_idx in used_existing:
                        continue
                    meta = llm_decisions[cand["pair_id"]]
                    label = str(meta.get("canonical_label") or "").strip() or existing[ex_idx]["display_name"]
                    reason = str(meta.get("reason") or "Verified clinically equivalent by LLM").strip()
                    used_existing.add(ex_idx)
                    decisions[inc_idx] = MatchDecision(
                        target_idx=ex_idx,
                        canonical_label=label,
                        method="embedding+llm",
                        similarity=cand["similarity"],
                        reason=reason,
                    )
                return decisions

        # Stage 2B: Guarded local embedding fallback (offline dummy mode or transient API fallback)
        valid_offline: list[dict] = []
        for cand in candidates:
            ex = existing[cand["ex_idx"]]
            inc = incoming[cand["inc_idx"]]
            if _offline_semantic_conflict(ex["raw_name"], inc["raw_name"]):
                continue
            if cand["similarity"] >= self.offline_threshold or _is_initialism_match(
                ex["raw_name"], inc["raw_name"]
            ):
                valid_offline.append(cand)

        for cand in sorted(valid_offline, key=lambda c: c["similarity"], reverse=True):
            inc_idx = cand["inc_idx"]
            ex_idx = cand["ex_idx"]
            if inc_idx in decisions or ex_idx in used_existing:
                continue
            used_existing.add(ex_idx)
            decisions[inc_idx] = MatchDecision(
                target_idx=ex_idx,
                canonical_label=existing[ex_idx]["display_name"],
                method="embedding_offline",
                similarity=cand["similarity"],
                reason=f"Semantic similarity {cand['similarity']:.2f} with compatible unit",
            )

        return decisions

    def _verify_with_llm(
        self,
        existing: list[dict],
        incoming: list[dict],
        candidates: list[dict],
    ) -> dict[int, dict] | None:
        """Verify candidate cross-lab pairs via one compact structured LLM JSON call."""
        payload_pairs = [
            {
                "pair_id": c["pair_id"],
                "test_a": existing[c["ex_idx"]]["raw_name"],
                "unit_a": existing[c["ex_idx"]]["unit"],
                "ref_a": existing[c["ex_idx"]]["ref_range_raw"] or "",
                "test_b": incoming[c["inc_idx"]]["raw_name"],
                "unit_b": incoming[c["inc_idx"]]["unit"],
                "ref_b": incoming[c["inc_idx"]]["ref_range_raw"] or "",
            }
            for c in candidates
        ]
        orig_timeout = getattr(self.llm_client, "timeout", None)
        orig_retries = getattr(self.llm_client, "max_retries", None)
        try:
            if isinstance(orig_timeout, (int, float)) and orig_timeout > 20.0:
                self.llm_client.timeout = 20.0  # type: ignore[union-attr]
            if isinstance(orig_retries, int) and orig_retries > 1:
                self.llm_client.max_retries = 1  # type: ignore[union-attr]
            raw_json = self.llm_client.generate(  # type: ignore[union-attr]
                system_prompt=_EQUIVALENCE_SYSTEM_PROMPT,
                user_prompt=(
                    "Evaluate each candidate cross-lab biomarker pair:\n"
                    f"{json.dumps({'pairs': payload_pairs}, indent=2)}"
                ),
                json_mode=True,
                temperature=0.0,
            )
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_json.strip())
            parsed = json.loads(cleaned)
            out: dict[int, dict] = {}
            for item in parsed.get("matches", []):
                if isinstance(item, dict) and "pair_id" in item:
                    out[int(item["pair_id"])] = item
            return out
        except Exception:
            return None
        finally:
            if orig_timeout is not None:
                self.llm_client.timeout = orig_timeout  # type: ignore[union-attr]
            if orig_retries is not None:
                self.llm_client.max_retries = orig_retries  # type: ignore[union-attr]
