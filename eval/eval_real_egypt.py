"""Real-world evaluation harness across all 122 Egyptian clinical lab images in `data/real_reports/Test/`.

Measures:
  1. Resumable Gemini Vision extraction reliability across all 122 real reports (`.jpg`)
  2. Deterministic Rule Engine coverage, flag distribution, critical alerts & UNKNOWN ref patterns
  3. Local NIH MedlinePlus RAG coverage across all unique real biomarkers extracted
  4. Grounded Explanation + Guardrails + Cross-Model LLM-as-a-Judge across 10 diverse real reports
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from statistics import median
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.eval_generation import _judge_explanation
from src.config import settings
from src.extraction.rule_engine import enrich_report
from src.extraction.schemas import LabReport, LabResult, SeverityFlag
from src.generation.explainer import ReportExplainer
from src.llm_client import LLMClient
from src.pipeline import run_phase1_pipeline
from src.rag.retriever import HybridRetriever, medical_tokenize

TEST_DIR = settings.data_dir / "real_reports" / "Test"
CHECKPOINT_PATH = settings.eval_results_dir / "egypt_test_122_checkpoint.jsonl"
SUMMARY_PATH = settings.eval_results_dir / "egypt_test_122_summary.json"


def _natural_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"(\d+)", path.stem)
    return (int(match.group(1)) if match else 0, path.name.lower())


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in ("503", "429", "timeout", "timed out", "temporarily unavailable", "rate limit", "overloaded")
    )


def _load_checkpoint(checkpoint_path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not checkpoint_path.exists():
        return records
    for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            records[row["source_file"]] = row
        except json.JSONDecodeError:
            continue
    return records


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(round((pct / 100.0) * (len(sorted_vals) - 1))))
    return round(sorted_vals[idx], 1)


def _run_extraction_pass(
    image_files: list[Path],
    client: LLMClient,
    resume: bool = True,
    pace_seconds: float = 1.0,
) -> dict[str, dict[str, Any]]:
    settings.eval_results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = _load_checkpoint(CHECKPOINT_PATH) if resume else {}
    if not resume and CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()

    total = len(image_files)
    reused = sum(1 for p in image_files if p.name in checkpoint and checkpoint[p.name].get("success"))
    print(f"Found {total} real Test/ images ({reused} already checkpointed with success=True).", flush=True)

    backoffs = (4.0, 10.0, 20.0)
    with CHECKPOINT_PATH.open("a", encoding="utf-8") as ckpt_f:
        for i, img_path in enumerate(image_files, start=1):
            fname = img_path.name
            existing = checkpoint.get(fname)
            if existing and existing.get("success"):
                continue

            entry: dict[str, Any] | None = None
            t0 = time.perf_counter()
            last_err = ""

            for attempt in range(len(backoffs) + 1):
                try:
                    _, report = run_phase1_pipeline(
                        file_path=img_path,
                        use_llm=True,
                        llm_client=client,
                        extraction_strategy="vision",
                        enable_ocr=False,
                    )
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    entry = {
                        "source_file": fname,
                        "success": True,
                        "error": None,
                        "latency_ms": latency_ms,
                        "extractor_used": report.extractor_used,
                        "num_markers": len(report.results),
                        "abnormal_count": report.abnormal_count,
                        "critical_alerts": list(report.critical_alerts),
                        "results": [r.model_dump() for r in report.results],
                    }
                    break
                except Exception as exc:
                    last_err = f"{type(exc).__name__}: {str(exc)[:240]}"
                    if "getaddrinfo failed" in last_err.lower() or "connection error" in last_err.lower():
                        # Bubble network DNS block immediately on first attempt if offline
                        if attempt == 0 and not checkpoint:
                            raise
                    if attempt < len(backoffs) and _is_transient_error(exc):
                        wait_s = backoffs[attempt]
                        print(f"  [RETRY {attempt + 1}/3] {fname} transient error ({last_err[:90]}), sleeping {wait_s}s...", flush=True)
                        time.sleep(wait_s)
                    else:
                        break

            if entry is None:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                entry = {
                    "source_file": fname,
                    "success": False,
                    "error": last_err,
                    "latency_ms": latency_ms,
                    "extractor_used": f"vision:{client.provider}/{client.model}",
                    "num_markers": 0,
                    "abnormal_count": 0,
                    "critical_alerts": [],
                    "results": [],
                }

            checkpoint[fname] = entry
            ckpt_f.write(json.dumps(entry) + "\n")
            ckpt_f.flush()

            crit_n = len(entry["critical_alerts"])
            status = "OK" if entry["success"] else f"ERR ({entry['error'][:60]})"
            print(
                f"[{i:>3}/{total}] {fname:<15} | {status} | markers={entry['num_markers']:>2} | "
                f"abn={entry['abnormal_count']:>2} | crit={crit_n} | {entry['latency_ms']/1000:.1f}s",
                flush=True,
            )
            if i < total:
                time.sleep(pace_seconds)

    return checkpoint


def _audit_rag_coverage(all_markers: list[dict[str, Any]], retriever: HybridRetriever) -> dict[str, Any]:
    """Check what share of unique extracted real biomarkers match NIH MedlinePlus guides via production routing."""
    marker_counts = Counter(m["canonical_name"] for m in all_markers)
    unique_names = sorted(marker_counts.keys())

    # Build a synthetic LabReport containing one entry per unique canonical marker
    unique_report = LabReport(
        source_file="unique_audit.jpg",
        results=[
            LabResult(raw_name=cname, canonical_name=cname, value=1.0, flag=SeverityFlag.NORMAL)
            for cname in unique_names
        ],
    )
    evidence_map = retriever.retrieve_for_lab_report(unique_report, mode="hybrid", top_k=3)

    matched_strong: list[dict[str, Any]] = []
    matched_partial: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []

    for cname in unique_names:
        aligned = evidence_map.get(cname, [])
        base_name = re.sub(r"\s*\((?:%|absolute)\)\s*$", "", cname, flags=re.IGNORECASE).strip()
        target_term = retriever.CLINICAL_QUERY_ALIASES.get(
            cname.lower(),
            retriever.CLINICAL_QUERY_ALIASES.get(base_name.lower(), cname),
        )
        name_tokens = [tok for tok in medical_tokenize(target_term) if len(tok) >= 3]
        core_phrase = re.sub(r"\([^)]*\)", "", target_term).strip().lower()

        top = aligned[0] if aligned else None
        tier = "unmatched"
        if top is not None:
            title_low = top.chunk.test_title.lower()
            doc_low = top.chunk.doc_id.lower()
            title_toks = set(medical_tokenize(top.chunk.test_title))
            if core_phrase and (core_phrase in title_low or core_phrase.replace(" ", "-") in doc_low):
                tier = "exact_or_title"
            elif name_tokens and all(t in title_toks for t in name_tokens):
                tier = "exact_or_title"
            elif name_tokens and any(t in title_toks for t in name_tokens):
                tier = "partial_token"

        row = {
            "canonical_name": cname,
            "occurrences": marker_counts[cname],
            "top_doc_id": top.chunk.doc_id if top else None,
            "top_title": top.chunk.test_title if top else None,
        }
        if tier == "exact_or_title":
            matched_strong.append(row)
        elif tier == "partial_token":
            matched_partial.append(row)
        else:
            unmatched.append(row)

    total_occ = sum(marker_counts.values())
    strong_occ = sum(r["occurrences"] for r in matched_strong)
    partial_occ = sum(r["occurrences"] for r in matched_partial)

    unmatched.sort(key=lambda r: r["occurrences"], reverse=True)
    return {
        "unique_biomarkers": len(unique_names),
        "strong_match_unique": len(matched_strong),
        "partial_match_unique": len(matched_partial),
        "unmatched_unique": len(unmatched),
        "unique_coverage_rate_strong": round(len(matched_strong) / max(len(unique_names), 1), 4),
        "unique_coverage_rate_any": round((len(matched_strong) + len(matched_partial)) / max(len(unique_names), 1), 4),
        "occurrence_coverage_rate_strong": round(strong_occ / max(total_occ, 1), 4),
        "occurrence_coverage_rate_any": round((strong_occ + partial_occ) / max(total_occ, 1), 4),
        "top_unmatched_markers": unmatched[:25],
        "sample_strong_matches": matched_strong[:20],
    }


def _select_diverse_10(records: list[dict[str, Any]], limit: int = 10) -> list[dict[str, Any]]:
    """Select 10 diverse succeeded real reports across critical, large CBC, qualitative, chemistry, normal."""
    ok = [r for r in records if r.get("success") and r.get("num_markers", 0) > 0]
    selected: list[dict[str, Any]] = []
    used: set[str] = set()

    def _pick(candidates: list[dict[str, Any]], count: int) -> None:
        for r in candidates:
            if len(selected) >= limit or count <= 0:
                return
            if r["source_file"] in used:
                continue
            selected.append(r)
            used.add(r["source_file"])
            count -= 1

    # 1. Up to 3 reports with critical alerts
    crit_recs = sorted([r for r in ok if r["critical_alerts"]], key=lambda x: x["num_markers"], reverse=True)
    _pick(crit_recs, 3)

    # 2. 2 large 15+ marker CBC/comprehensive panels
    large_recs = sorted([r for r in ok if r["num_markers"] >= 15], key=lambda x: x["num_markers"], reverse=True)
    _pick(large_recs, 2)

    # 3. 2 qualitative immunology/microbiology/urine reports
    qual_recs = [
        r for r in ok
        if any(m.get("value") is None and m.get("value_text") for m in r["results"])
    ]
    _pick(qual_recs, 2)

    # 4. 2 lipid/liver/kidney/thyroid chemistry panels (with abnormal markers)
    chem_recs = [
        r for r in ok
        if 3 <= r["num_markers"] < 15 and r["abnormal_count"] > 0
        and all(m.get("value") is not None for m in r["results"])
    ]
    _pick(chem_recs, 2)

    # 5. 1 healthy all-normal report
    normal_recs = [
        r for r in ok
        if r["abnormal_count"] == 0 and r["num_markers"] >= 3
        and not any(m.get("flag") == "UNKNOWN" for m in r["results"])
    ]
    _pick(normal_recs, 1)

    # Backfill if any bucket had fewer matches
    if len(selected) < limit:
        _pick(ok, limit - len(selected))

    return selected[:limit]


def _run_explanation_benchmark(
    selected_rows: list[dict[str, Any]],
    retriever: HybridRetriever,
    gemini_client: LLMClient,
    groq_judge: LLMClient,
) -> dict[str, Any]:
    """Evaluate Gemini explanations + guardrails + cross-judge on 10 diverse real reports."""
    explainer = ReportExplainer(llm_client=gemini_client)
    per_report: list[dict[str, Any]] = []
    judge_scores: list[dict[str, Any]] = []

    print(f"\nRunning grounded explanation + cross-judge on {len(selected_rows)} diverse real Test/ reports...", flush=True)
    for row in selected_rows:
        lab_results = [LabResult(**m) for m in row["results"]]
        report = LabReport(
            source_file=row["source_file"],
            results=lab_results,
            critical_alerts=list(row["critical_alerts"]),
            abnormal_count=row["abnormal_count"],
            extractor_used=row["extractor_used"],
            input_type="image",
        )
        evidence = retriever.retrieve_for_lab_report(report, mode="hybrid_rerank", top_k=2)

        try:
            out = explainer.explain_report(report, evidence)
            time.sleep(1.5)
            gr = out.guardrail_report
            metrics = out.llm_metrics

            try:
                j_res = _judge_explanation(groq_judge, report, evidence, out)
            except Exception as j_exc:
                j_res = _judge_explanation(gemini_client, report, evidence, out)
                j_res["judge_fallback_reason"] = str(j_exc)[:160]

            judge_scores.append(j_res)
            per_report.append(
                {
                    "source_file": row["source_file"],
                    "num_markers": len(report.results),
                    "abnormal_count": report.abnormal_count,
                    "has_critical": bool(report.critical_alerts),
                    "success": True,
                    "citation_coverage": gr.citation_coverage,
                    "invalid_citations": len(gr.invalid_citations),
                    "unsafe_phrases": len(gr.unsafe_phrases_detected),
                    "critical_escalation_verified": gr.critical_escalation_verified,
                    "guardrail_passed": gr.passed,
                    "guardrail_warnings": gr.warnings,
                    "latency_ms": float(metrics.get("latency_ms", 0.0)),
                    "cost_usd": float(metrics.get("cost_usd", 0.0)),
                    "judge": j_res,
                }
            )
            print(
                f"  - {row['source_file']:<14} ({len(report.results):>2} markers) | "
                f"Guard={gr.passed} | Cite={gr.citation_coverage*100:.0f}% | "
                f"Faith={j_res['faithfulness_score']}/5 | Clarity={j_res['clarity_score']}/5 | "
                f"Judge={j_res['judge_model']}",
                flush=True,
            )
        except Exception as exc:
            per_report.append(
                {
                    "source_file": row["source_file"],
                    "num_markers": len(report.results),
                    "success": False,
                    "error": str(exc)[:220],
                }
            )
            print(f"  - {row['source_file']:<14} ERROR: {exc}", flush=True)

    ok_rows = [r for r in per_report if r.get("success")]
    n_ok = max(len(ok_rows), 1)
    return {
        "num_reports": len(selected_rows),
        "json_parse_success_rate": round(len(ok_rows) / max(len(selected_rows), 1), 4),
        "avg_citation_coverage": round(sum(r["citation_coverage"] for r in ok_rows) / n_ok, 4),
        "guardrail_pass_rate": round(sum(1 for r in ok_rows if r["guardrail_passed"]) / n_ok, 4),
        "invalid_citation_rate": round(sum(1 for r in ok_rows if r["invalid_citations"] > 0) / n_ok, 4),
        "unsafe_phrase_rate": round(sum(1 for r in ok_rows if r["unsafe_phrases"] > 0) / n_ok, 4),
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
        "per_report": per_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MedicoAI on all 122 real Egypt Test/ lab reports.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint and re-run all 122 images.")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for debugging (0 = all 122).")
    parser.add_argument("--explain-limit", type=int, default=10, help="Diverse reports for full explanation benchmark.")
    parser.add_argument("--pace", type=float, default=1.0, help="Seconds to pause between Vision API calls.")
    args = parser.parse_args()

    if not TEST_DIR.exists():
        raise FileNotFoundError(f"Real test directory not found: {TEST_DIR}")

    image_files = sorted(TEST_DIR.glob("*.jpg"), key=_natural_sort_key)
    if args.limit > 0:
        image_files = image_files[: args.limit]

    gemini_client = LLMClient(provider="gemini", model="gemini-3.1-flash-lite", timeout=90.0)
    groq_judge = LLMClient(provider="groq", model="openai/gpt-oss-120b", timeout=90.0)

    checkpoint = _run_extraction_pass(
        image_files=image_files,
        client=gemini_client,
        resume=not args.no_resume,
        pace_seconds=args.pace,
    )

    ordered_records = [checkpoint[p.name] for p in image_files if p.name in checkpoint]
    # Re-apply deterministic rule engine on cached raw extractions so rule improvements apply instantly
    for rec in ordered_records:
        if rec.get("success") and rec.get("results"):
            raw_results = [
                LabResult(
                    raw_name=m["raw_name"],
                    canonical_name=m["raw_name"],
                    value=m.get("value"),
                    value_text=m.get("value_text"),
                    unit=m.get("unit", ""),
                    ref_range_raw=m.get("ref_range_raw"),
                )
                for m in rec["results"]
            ]
            enriched = enrich_report(
                LabReport(
                    source_file=rec["source_file"],
                    results=raw_results,
                    extractor_used=rec.get("extractor_used", "vision"),
                    input_type="image",
                )
            )
            rec["results"] = [r.model_dump() for r in enriched.results]
            rec["abnormal_count"] = enriched.abnormal_count
            rec["critical_alerts"] = list(enriched.critical_alerts)

    # Rewrite clean deduplicated checkpoint sorted by test index
    CHECKPOINT_PATH.write_text(
        "\n".join(json.dumps(r) for r in ordered_records) + "\n",
        encoding="utf-8",
    )

    succeeded = [r for r in ordered_records if r.get("success")]
    failed = [{"source_file": r["source_file"], "error": r.get("error")} for r in ordered_records if not r.get("success")]
    zero_ext = [r["source_file"] for r in succeeded if r.get("num_markers", 0) == 0]
    latencies = sorted(float(r["latency_ms"]) for r in succeeded)
    marker_counts_per_report = [int(r["num_markers"]) for r in succeeded]

    all_markers = [m for r in succeeded for m in r["results"]]
    numeric_markers = sum(1 for m in all_markers if m.get("value") is not None)
    qual_markers = sum(1 for m in all_markers if m.get("value") is None)
    flag_dist = Counter(m.get("flag", "UNKNOWN") for m in all_markers)
    known_flags = sum(cnt for fl, cnt in flag_dist.items() if fl != "UNKNOWN")

    unknown_refs = Counter(
        (m.get("ref_range_raw") or "<NONE>")
        for m in all_markers
        if m.get("flag") == "UNKNOWN"
    )
    top_markers = Counter(m["canonical_name"] for m in all_markers)

    critical_events: list[dict[str, Any]] = []
    for r in succeeded:
        for m in r["results"]:
            if m.get("is_critical"):
                disp = f"{m['value']:g}" if m.get("value") is not None else (m.get("value_text") or "N/A")
                critical_events.append(
                    {
                        "source_file": r["source_file"],
                        "canonical_name": m["canonical_name"],
                        "raw_name": m["raw_name"],
                        "value": disp,
                        "unit": m.get("unit", ""),
                        "ref_range_raw": m.get("ref_range_raw"),
                        "flag": m.get("flag"),
                    }
                )

    with HybridRetriever() as retriever:
        rag_audit = _audit_rag_coverage(all_markers, retriever)
        selected_10 = _select_diverse_10(ordered_records, limit=args.explain_limit)
        explanation_summary = _run_explanation_benchmark(
            selected_10, retriever, gemini_client=gemini_client, groq_judge=groq_judge
        )

    summary = {
        "dataset": "Egyptian Clinical Laboratory Test Reports (Test Split)",
        "total_images": len(image_files),
        "extraction_health": {
            "api_success_count": len(succeeded),
            "api_success_rate": round(len(succeeded) / max(len(image_files), 1), 4),
            "non_empty_reports": len(succeeded) - len(zero_ext),
            "non_empty_rate": round((len(succeeded) - len(zero_ext)) / max(len(image_files), 1), 4),
            "failed_reports": failed,
            "zero_extraction_reports": zero_ext,
            "total_extracted_biomarkers": len(all_markers),
            "numeric_biomarkers": numeric_markers,
            "qualitative_biomarkers": qual_markers,
            "markers_per_report": {
                "min": min(marker_counts_per_report) if marker_counts_per_report else 0,
                "median": median(marker_counts_per_report) if marker_counts_per_report else 0,
                "mean": round(sum(marker_counts_per_report) / max(len(marker_counts_per_report), 1), 2),
                "max": max(marker_counts_per_report) if marker_counts_per_report else 0,
            },
            "latency_ms": {
                "mean": round(sum(latencies) / max(len(latencies), 1), 1),
                "p50": _percentile(latencies, 50),
                "p95": _percentile(latencies, 95),
            },
        },
        "rule_engine_audit": {
            "flag_distribution": dict(sorted(flag_dist.items())),
            "resolved_flag_rate": round(known_flags / max(len(all_markers), 1), 4),
            "unknown_flag_rate": round(flag_dist.get("UNKNOWN", 0) / max(len(all_markers), 1), 4),
            "top_unknown_ref_patterns": [
                {"ref_range_raw": ref, "count": cnt} for ref, cnt in unknown_refs.most_common(25)
            ],
            "critical_reports_count": sum(1 for r in succeeded if r["critical_alerts"]),
            "critical_events_total": len(critical_events),
            "critical_events": critical_events,
            "top_25_biomarkers": [
                {"canonical_name": name, "count": cnt} for name, cnt in top_markers.most_common(25)
            ],
        },
        "rag_coverage_audit": rag_audit,
        "explanation_benchmark_10": explanation_summary,
    }

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    eh = summary["extraction_health"]
    re_a = summary["rule_engine_audit"]
    rc = summary["rag_coverage_audit"]
    ex = summary["explanation_benchmark_10"]

    print("\n================ EGYPT REAL TEST SET (122 REPORTS) SUMMARY ================")
    print(f"API Success Rate      : {eh['api_success_rate']*100:.1f}% ({eh['api_success_count']}/{summary['total_images']})")
    print(f"Non-Empty Reports     : {eh['non_empty_rate']*100:.1f}% (Zero-ext: {len(eh['zero_extraction_reports'])})")
    print(f"Total Biomarkers      : {eh['total_extracted_biomarkers']} (Numeric: {eh['numeric_biomarkers']}, Qualitative: {eh['qualitative_biomarkers']})")
    print(f"Markers/Report        : min={eh['markers_per_report']['min']}, median={eh['markers_per_report']['median']}, mean={eh['markers_per_report']['mean']}, max={eh['markers_per_report']['max']}")
    print(f"Vision Latency (ms)   : mean={eh['latency_ms']['mean']} | p50={eh['latency_ms']['p50']} | p95={eh['latency_ms']['p95']}")
    print(f"Rule Flag Coverage    : {re_a['resolved_flag_rate']*100:.1f}% resolved | Flags={re_a['flag_distribution']}")
    print(f"Critical Alerts       : {re_a['critical_events_total']} events across {re_a['critical_reports_count']} reports")
    print(f"RAG Unique Coverage   : {rc['unique_coverage_rate_strong']*100:.1f}% exact title ({rc['strong_match_unique']}/{rc['unique_biomarkers']}), {rc['unique_coverage_rate_any']*100:.1f}% any token match")
    print(f"RAG Occurrence Cov.   : {rc['occurrence_coverage_rate_strong']*100:.1f}% exact title | {rc['occurrence_coverage_rate_any']*100:.1f}% any token match")
    print(f"Explain-10 Benchmark  : JSON={ex['json_parse_success_rate']*100:.0f}% | Guard={ex['guardrail_pass_rate']*100:.0f}% | Faith={ex['judge_avg_faithfulness']}/5 | Clarity={ex['judge_avg_clarity']}/5 | Unsupp={ex['avg_unsupported_claims']}")
    print(f"\nSaved full summary to : {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
