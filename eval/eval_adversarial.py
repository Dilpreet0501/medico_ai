"""Adversarial benchmark harness for the 250-report multi-specialty dataset.

Supports:
  - `--mode rule_based`  : Offline RuleBasedExtractor + PII redaction across 250 (or stratified30)
  - `--mode llm_vision`  : Live LLMExtractor / VisionLLMExtractor across stratified_eval_30.json
  - `--mode generation`  : Shared-evidence Gemini vs Groq explanation + cross-judge on 6 hard reports
  - `--mode all`         : Runs rule_based (250 + 30 slice), llm_vision (30), and generation (6)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.eval_generation import _judge_explanation
from src.config import settings
from src.extraction.rule_engine import canonicalize_test_name, normalize_unit
from src.extraction.schemas import LabReport, LabResult
from src.generation.explainer import ReportExplainer
from src.llm_client import LLMClient
from src.pipeline import run_phase1_pipeline
from src.rag.retriever import HybridRetriever

ADV_DIR = settings.data_dir / "adversarial_reports"


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def _norm_key(name: str) -> str:
    """Normalize biomarker name while keeping (%) vs (Absolute) suffixes distinct."""
    s = re.sub(r"\s+", " ", name.lower()).strip()
    return s


def _match_predictions(
    gold_items: list[dict[str, Any]],
    pred_items: list[LabResult],
) -> tuple[list[tuple[dict[str, Any], LabResult]], list[dict[str, Any]], list[LabResult]]:
    """Match predicted LabResult rows to gold rows cleanly without double-counting."""
    used_pred: set[int] = set()
    matched: list[tuple[dict[str, Any], LabResult]] = []
    unmatched_gold: list[dict[str, Any]] = []

    pred_norm = [
        (
            i,
            _norm_key(p.canonical_name),
            _norm_key(p.raw_name),
            _norm_key(canonicalize_test_name(p.raw_name)),
        )
        for i, p in enumerate(pred_items)
    ]

    for g in gold_items:
        g_can = _norm_key(g["canonical_name"])
        g_raw = _norm_key(g["raw_name"])
        g_can_raw = _norm_key(canonicalize_test_name(g["raw_name"]))

        found_idx: int | None = None
        # Pass 1: exact canonical match
        for i, p_can, p_raw, p_can_raw in pred_norm:
            if i in used_pred:
                continue
            if p_can == g_can or p_can_raw == g_can:
                found_idx = i
                break

        # Pass 2: raw name match fallback
        if found_idx is None:
            for i, p_can, p_raw, p_can_raw in pred_norm:
                if i in used_pred:
                    continue
                if p_raw in (g_raw, g_can) or p_can in (g_raw, g_can_raw):
                    found_idx = i
                    break

        if found_idx is not None:
            used_pred.add(found_idx)
            matched.append((g, pred_items[found_idx]))
        else:
            unmatched_gold.append(g)

    extra_pred = [p for i, p in enumerate(pred_items) if i not in used_pred]
    return matched, unmatched_gold, extra_pred


def _values_match(g_item: dict[str, Any], p_item: LabResult) -> bool:
    g_val = g_item.get("value")
    g_text = (g_item.get("value_text") or "").strip().lower()
    if g_val is not None:
        if p_item.value is None:
            return False
        tol = max(1e-2, abs(float(g_val)) * 1e-3)
        return abs(p_item.value - float(g_val)) <= tol
    p_text = (p_item.value_text or "").strip().lower()
    return bool(g_text) and p_text == g_text


def _load_records(subset: str = "all", limit: int = 0) -> list[dict[str, Any]]:
    gold_path = ADV_DIR / "gold_labels.json"
    if not gold_path.exists():
        raise FileNotFoundError(f"Adversarial gold labels not found at {gold_path}")
    records: list[dict[str, Any]] = json.loads(gold_path.read_text(encoding="utf-8"))

    if subset == "stratified30":
        strat_path = ADV_DIR / "stratified_eval_30.json"
        chosen = set(json.loads(strat_path.read_text(encoding="utf-8")))
        records = [r for r in records if r["source_file"] in chosen]
    if limit > 0:
        records = records[:limit]
    return records


def _aggregate_bucket(stats: dict[str, Any]) -> dict[str, Any]:
    tp = stats["tp"]
    fp = stats["fp"]
    fn = stats["fn"]
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * prec * rec, prec + rec)
    return {
        "reports": stats["reports"],
        "errors": stats["errors"],
        "zero_extraction_reports": stats["zero_reports"],
        "gold_markers": tp + fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "value_accuracy": round(_safe_div(stats["val_ok"], tp), 4),
        "unit_accuracy": round(_safe_div(stats["unit_ok"], tp), 4),
        "flag_accuracy": round(_safe_div(stats["flag_ok"], tp), 4),
        "critical_alert_recall": round(_safe_div(stats["crit_ok"], stats["crit_total"]), 4),
        "pii_leakage_rate": round(_safe_div(stats["pii_leaked"], stats["pii_total"]), 4)
        if stats["pii_total"] > 0
        else None,
    }


def evaluate_extraction_adversarial(
    mode: str = "rule_based",
    subset: str = "all",
    provider: str = "gemini",
    model: str = "gemini-3.1-flash-lite",
    limit: int = 0,
    pace_seconds: float = 1.2,
    out_filename: str | None = None,
) -> dict[str, Any]:
    """Run adversarial extraction & PII redaction evaluation and write JSON metrics."""
    records = _load_records(subset=subset, limit=limit)
    use_llm = mode == "llm_vision"
    llm_client = (
        LLMClient(provider=provider, model=model, timeout=90.0) if use_llm else None
    )

    def _new_bucket() -> dict[str, Any]:
        return {
            "reports": 0,
            "errors": 0,
            "zero_reports": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "val_ok": 0,
            "unit_ok": 0,
            "flag_ok": 0,
            "crit_total": 0,
            "crit_ok": 0,
            "pii_total": 0,
            "pii_leaked": 0,
        }

    overall = _new_bucket()
    by_input_type: dict[str, dict[str, Any]] = defaultdict(_new_bucket)
    by_category: dict[str, dict[str, Any]] = defaultdict(_new_bucket)
    by_template: dict[str, dict[str, Any]] = defaultdict(_new_bucket)
    by_tag: dict[str, dict[str, Any]] = defaultdict(_new_bucket)

    latencies_ms: list[float] = []
    error_examples: dict[str, list[dict[str, Any]]] = {
        "api_or_parse_errors": [],
        "pii_leaks": [],
        "missed_markers": [],
        "extra_markers": [],
        "value_mismatches": [],
        "flag_mismatches": [],
    }

    for i, rec in enumerate(records, start=1):
        fpath = ADV_DIR / rec["source_file"]
        itype = rec["input_type"]
        cat = rec["lab_category"]
        tid = rec["template_id"]
        tags = rec["edge_case_tags"]

        buckets = [overall, by_input_type[itype], by_category[cat], by_template[tid]] + [
            by_tag[t] for t in tags
        ]
        for b in buckets:
            b["reports"] += 1

        t0 = time.perf_counter()
        try:
            redaction, report = run_phase1_pipeline(
                file_path=fpath,
                use_llm=use_llm,
                llm_client=llm_client,
                extraction_strategy="auto" if use_llm else "rule_based",
                enable_ocr=False,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        except Exception as exc:
            for b in buckets:
                b["errors"] += 1
                b["fn"] += len(rec["expected_results"])
            error_examples["api_or_parse_errors"].append(
                {"source_file": rec["source_file"], "input_type": itype, "error": str(exc)[:220]}
            )
            if use_llm:
                time.sleep(pace_seconds)
            continue

        if use_llm and i < len(records):
            time.sleep(pace_seconds)

        if len(report.results) == 0:
            for b in buckets:
                b["zero_reports"] += 1

        # Evaluate PII redaction whenever local text was extracted (e.g., digital PDFs)
        if redaction.redacted_text.strip():
            redacted_low = redaction.redacted_text.lower()
            for pii_val in rec["pii_fields"]:
                for b in buckets:
                    b["pii_total"] += 1
                if pii_val.lower() in redacted_low:
                    for b in buckets:
                        b["pii_leaked"] += 1
                    if len(error_examples["pii_leaks"]) < 15:
                        error_examples["pii_leaks"].append(
                            {"source_file": rec["source_file"], "template": tid, "leaked": pii_val}
                        )

        matched, missed, extra = _match_predictions(rec["expected_results"], report.results)
        crit_gold = sum(1 for g in rec["expected_results"] if g["is_critical"])

        for b in buckets:
            b["tp"] += len(matched)
            b["fn"] += len(missed)
            b["fp"] += len(extra)
            b["crit_total"] += crit_gold

        for g, p in matched:
            val_ok = _values_match(g, p)
            unit_ok = normalize_unit(p.unit).lower() == normalize_unit(g["unit"]).lower()
            flag_ok = p.flag.value == g["flag"]
            crit_ok = bool(g["is_critical"] and p.is_critical)

            for b in buckets:
                if val_ok:
                    b["val_ok"] += 1
                if unit_ok:
                    b["unit_ok"] += 1
                if flag_ok:
                    b["flag_ok"] += 1
                if crit_ok:
                    b["crit_ok"] += 1

            if not val_ok and len(error_examples["value_mismatches"]) < 15:
                error_examples["value_mismatches"].append(
                    {
                        "source_file": rec["source_file"],
                        "input_type": itype,
                        "marker": g["canonical_name"],
                        "gold": g["value"] if g["value"] is not None else g["value_text"],
                        "pred": p.display_value,
                    }
                )
            if not flag_ok and len(error_examples["flag_mismatches"]) < 15:
                error_examples["flag_mismatches"].append(
                    {
                        "source_file": rec["source_file"],
                        "input_type": itype,
                        "marker": g["canonical_name"],
                        "gold_ref": g["ref_range_raw"],
                        "pred_ref": p.ref_range_raw,
                        "gold_flag": g["flag"],
                        "pred_flag": p.flag.value,
                    }
                )

        if missed and len(error_examples["missed_markers"]) < 15:
            error_examples["missed_markers"].append(
                {
                    "source_file": rec["source_file"],
                    "input_type": itype,
                    "template": tid,
                    "missed": [m["raw_name"] for m in missed[:5]],
                }
            )
        if extra and len(error_examples["extra_markers"]) < 15:
            error_examples["extra_markers"].append(
                {
                    "source_file": rec["source_file"],
                    "input_type": itype,
                    "template": tid,
                    "extra": [f"{e.raw_name}={e.display_value}" for e in extra[:5]],
                }
            )

    summary = {
        "mode": mode,
        "subset": subset,
        "provider": provider if use_llm else "local_rule_engine",
        "model": model if use_llm else "rule_based",
        "avg_latency_ms": round(sum(latencies_ms) / max(len(latencies_ms), 1), 1),
        "overall": _aggregate_bucket(overall),
        "by_input_type": {k: _aggregate_bucket(v) for k, v in sorted(by_input_type.items())},
        "by_lab_category": {k: _aggregate_bucket(v) for k, v in sorted(by_category.items())},
        "by_template": {k: _aggregate_bucket(v) for k, v in sorted(by_template.items())},
        "by_edge_case_tag": {k: _aggregate_bucket(v) for k, v in sorted(by_tag.items())},
        "error_examples": error_examples,
    }

    settings.eval_results_dir.mkdir(parents=True, exist_ok=True)
    fname = out_filename or f"adversarial_{mode}_{len(records)}.json"
    out_path = settings.eval_results_dir / fname
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    ov = summary["overall"]
    print(f"\n=== Adversarial Extraction Benchmark ({mode} | {subset} | n={ov['reports']}) ===")
    print(
        f"Overall: P={ov['precision']*100:.1f}% | R={ov['recall']*100:.1f}% | F1={ov['f1']*100:.1f}% | "
        f"Val={ov['value_accuracy']*100:.1f}% | Unit={ov['unit_accuracy']*100:.1f}% | "
        f"Flag={ov['flag_accuracy']*100:.1f}% | CritRec={ov['critical_alert_recall']*100:.1f}% | "
        f"ZeroExt={ov['zero_extraction_reports']} | Lat={summary['avg_latency_ms']:.0f}ms"
    )
    if ov["pii_leakage_rate"] is not None:
        print(f"PII Leakage (digital text): {ov['pii_leakage_rate']*100:.2f}%")

    print("\nBy Input Type:")
    for k, m in summary["by_input_type"].items():
        print(
            f"  - {k:<12} (n={m['reports']:>2}): F1={m['f1']*100:5.1f}% | "
            f"Val={m['value_accuracy']*100:5.1f}% | Flag={m['flag_accuracy']*100:5.1f}% | Zero={m['zero_extraction_reports']}"
        )

    print("\nLowest-F1 Edge Tags (Top 6):")
    for tag, m in sorted(summary["by_edge_case_tag"].items(), key=lambda kv: kv[1]["f1"])[:6]:
        print(
            f"  - {tag:<26} (n={m['reports']:>3}): F1={m['f1']*100:5.1f}% | "
            f"Val={m['value_accuracy']*100:5.1f}% | Flag={m['flag_accuracy']*100:5.1f}%"
        )

    print(f"Saved JSON report to: {out_path}")
    return summary


def evaluate_adversarial_generation(limit: int = 6) -> dict[str, Any]:
    """Compare Gemini vs Groq explanations with cross-judging on 6 hard multi-specialty reports."""
    records = _load_records(subset="stratified30")
    target_categories = [
        "comprehensive_checkup",
        "lipid_panel",
        "urinalysis",
        "immunology_serology",
        "kidney_electrolytes",
        "cbc_differential",
    ]
    selected: list[dict[str, Any]] = []
    used_files: set[str] = set()
    for cat in target_categories:
        matches = [r for r in records if r["lab_category"] == cat and r["source_file"] not in used_files]
        if matches:
            # Prefer critical or scanned/image cases for realistic difficulty
            matches.sort(
                key=lambda r: (
                    0 if "critical_panic_value" in r["edge_case_tags"] else 1,
                    0 if r["input_type"] != "digital_pdf" else 1,
                )
            )
            selected.append(matches[0])
            used_files.add(matches[0]["source_file"])
    selected = selected[:limit]

    extractor_client = LLMClient(provider="gemini", model="gemini-3.1-flash-lite", timeout=90.0)
    gemini_judge = LLMClient(provider="gemini", model="gemini-3.1-flash-lite", timeout=90.0)
    groq_judge = LLMClient(provider="groq", model="openai/gpt-oss-120b", timeout=90.0)

    prepared: list[tuple[dict[str, Any], LabReport, dict[str, list[Any]]]] = []
    with HybridRetriever() as retriever:
        for rec in selected:
            fpath = ADV_DIR / rec["source_file"]
            _, report = run_phase1_pipeline(
                file_path=fpath,
                use_llm=True,
                llm_client=extractor_client,
                extraction_strategy="auto",
                enable_ocr=False,
            )
            time.sleep(1.2)
            evidence = retriever.retrieve_for_lab_report(report, mode="hybrid_rerank", top_k=2)
            prepared.append((rec, report, evidence))

    models_to_eval = (
        ("gemini_3_1_flash_lite", "gemini", "gemini-3.1-flash-lite"),
        ("groq_gpt_oss_120b", "groq", "openai/gpt-oss-120b"),
    )

    results_by_label: dict[str, Any] = {}
    for label, provider, model_name in models_to_eval:
        print(f"\nEvaluating Generation: {label} ({provider}/{model_name})...", flush=True)
        client = LLMClient(provider=provider, model=model_name, timeout=90.0)
        explainer = ReportExplainer(llm_client=client)
        judge = groq_judge if provider == "gemini" else gemini_judge

        rows: list[dict[str, Any]] = []
        judge_scores: list[dict[str, Any]] = []

        for rec, report, evidence in prepared:
            try:
                out = explainer.explain_report(report, evidence)
                time.sleep(3.5 if provider == "groq" else 1.5)
                gr = out.guardrail_report
                metrics = out.llm_metrics
                try:
                    j_res = _judge_explanation(judge, report, evidence, out)
                except Exception as j_exc:
                    # Fallback to alternate judge if Groq free-tier TPM blocks judging a huge 28-marker checkup
                    alt_judge = gemini_judge if judge is groq_judge else groq_judge
                    j_res = _judge_explanation(alt_judge, report, evidence, out)
                    j_res["judge_fallback_reason"] = str(j_exc)[:160]

                judge_scores.append(j_res)
                rows.append(
                    {
                        "source_file": rec["source_file"],
                        "lab_category": rec["lab_category"],
                        "input_type": rec["input_type"],
                        "markers_count": len(report.results),
                        "success": True,
                        "citation_coverage": gr.citation_coverage,
                        "invalid_citations": len(gr.invalid_citations),
                        "unsafe_phrases": len(gr.unsafe_phrases_detected),
                        "guardrail_passed": gr.passed,
                        "latency_ms": float(metrics.get("latency_ms", 0.0)),
                        "total_tokens": int(metrics.get("total_tokens", 0)),
                        "cost_usd": float(metrics.get("cost_usd", 0.0)),
                        "judge": j_res,
                    }
                )
            except Exception as exc:
                print(f"  [ERROR] {label} on {rec['source_file']}: {exc}", flush=True)
                rows.append(
                    {
                        "source_file": rec["source_file"],
                        "lab_category": rec["lab_category"],
                        "markers_count": len(report.results),
                        "success": False,
                        "error": str(exc)[:240],
                    }
                )

        ok_rows = [r for r in rows if r.get("success")]
        n_ok = max(len(ok_rows), 1)
        results_by_label[label] = {
            "provider": provider,
            "model": model_name,
            "num_reports": len(prepared),
            "json_parse_success_rate": round(len(ok_rows) / max(len(prepared), 1), 4),
            "avg_citation_coverage": round(sum(r["citation_coverage"] for r in ok_rows) / n_ok, 4),
            "guardrail_pass_rate": round(sum(1 for r in ok_rows if r["guardrail_passed"]) / n_ok, 4),
            "judge_avg_faithfulness": round(
                sum(j["faithfulness_score"] for j in judge_scores) / max(len(judge_scores), 1), 2
            ),
            "judge_avg_clarity": round(
                sum(j["clarity_score"] for j in judge_scores) / max(len(judge_scores), 1), 2
            ),
            "avg_unsupported_claims": round(
                sum(j["unsupported_claims_count"] for j in judge_scores) / max(len(judge_scores), 1), 2
            ),
            "avg_latency_ms": round(sum(r["latency_ms"] for r in ok_rows) / n_ok, 1),
            "avg_cost_usd_per_report": round(sum(r["cost_usd"] for r in ok_rows) / n_ok, 6),
            "per_report": rows,
        }

    payload = {
        "selected_reports": [
            {
                "source_file": r["source_file"],
                "lab_category": r["lab_category"],
                "input_type": r["input_type"],
            }
            for r in selected
        ],
        "models": results_by_label,
    }
    settings.eval_results_dir.mkdir(parents=True, exist_ok=True)
    out_path = settings.eval_results_dir / "adversarial_generation_6.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Adversarial Hard Multi-Specialty Generation Benchmark (n=6) ===")
    print(f"{'Model':<24} {'JSON':>6} {'CiteCov':>8} {'Guard':>7} {'Faith/5':>8} {'Clarity':>8} {'Unsupp':>7} {'Latency':>9} {'$/Rep':>10}")
    print("-" * 92)
    for label, m in results_by_label.items():
        print(
            f"{label:<24} "
            f"{m['json_parse_success_rate']*100:>5.0f}% "
            f"{m['avg_citation_coverage']*100:>7.1f}% "
            f"{m['guardrail_pass_rate']*100:>6.0f}% "
            f"{m['judge_avg_faithfulness']:>8.2f} "
            f"{m['judge_avg_clarity']:>8.2f} "
            f"{m['avg_unsupported_claims']:>7.2f} "
            f"{m['avg_latency_ms']:>7.0f}ms "
            f"${m['avg_cost_usd_per_report']:>9.6f}"
        )
    print(f"Saved JSON report to: {out_path}")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate MedicoAI on the 250 adversarial lab reports.")
    parser.add_argument(
        "--mode",
        choices=["rule_based", "llm_vision", "generation", "all"],
        default="rule_based",
    )
    parser.add_argument("--subset", choices=["all", "stratified30"], default="all")
    parser.add_argument("--provider", default="gemini")
    parser.add_argument("--model", default="gemini-3.1-flash-lite")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.mode in ("rule_based", "all"):
        if args.mode == "all":
            evaluate_extraction_adversarial(
                mode="rule_based",
                subset="all",
                out_filename="adversarial_rule_based_250.json",
            )
            evaluate_extraction_adversarial(
                mode="rule_based",
                subset="stratified30",
                out_filename="adversarial_rule_based_30.json",
            )
        else:
            evaluate_extraction_adversarial(
                mode="rule_based",
                subset=args.subset,
                limit=args.limit,
            )

    if args.mode in ("llm_vision", "all"):
        evaluate_extraction_adversarial(
            mode="llm_vision",
            subset="stratified30",
            provider=args.provider,
            model=args.model,
            limit=args.limit,
            out_filename="adversarial_llm_vision_30.json",
        )

    if args.mode in ("generation", "all"):
        evaluate_adversarial_generation(limit=6)
