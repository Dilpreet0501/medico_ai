"""Phase 1 quantitative evaluation harness: PII redaction, extraction F1, values, units, and flags."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings
from src.extraction.rule_engine import normalize_unit
from src.llm_client import LLMClient
from src.pipeline import run_phase1_pipeline


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def evaluate_extraction(
    mode: str = "rule_based",
    provider: str | None = None,
    model: str | None = None,
    limit: int = 0,
) -> dict:
    """Evaluate Phase 1 ingestion, PII redaction, extraction, and deterministic rules."""
    gold_path = settings.eval_dataset_dir / "extraction_gold.json"
    if not gold_path.exists():
        raise FileNotFoundError(
            f"Gold dataset not found at {gold_path}. Run scripts/generate_synthetic_reports.py first."
        )

    gold_records = json.loads(gold_path.read_text(encoding="utf-8"))
    if limit > 0:
        gold_records = gold_records[:limit]
    use_llm = mode == "llm"
    llm_client = LLMClient(provider=provider, model=model) if use_llm else None

    total_pii = 0
    leaked_pii = 0
    leaked_examples: list[str] = []

    tp = 0
    fp = 0
    fn = 0
    value_correct = 0
    unit_correct = 0
    flag_correct = 0
    matched_count = 0
    gold_critical_total = 0
    gold_critical_detected = 0

    by_template: dict[str, dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "fn": 0, "flag_ok": 0, "val_ok": 0, "pii_total": 0, "pii_leaked": 0}
    )

    for record in gold_records:
        pdf_path = settings.sample_reports_dir / record["source_file"]
        template = record["template"]
        redaction, report = run_phase1_pipeline(pdf_path, use_llm=use_llm, llm_client=llm_client)

        # 1. Check PII leakage against redacted text
        redacted_lower = redaction.redacted_text.lower()
        for pii_val in record["pii_fields"]:
            total_pii += 1
            by_template[template]["pii_total"] += 1
            if pii_val.lower() in redacted_lower:
                leaked_pii += 1
                by_template[template]["pii_leaked"] += 1
                leaked_examples.append(f"{record['source_file']}: '{pii_val}'")

        # 2. Match predicted biomarkers to ground truth by canonical_name
        gold_map = {item["canonical_name"]: item for item in record["expected_results"]}
        pred_map = {item.canonical_name: item for item in report.results}

        for cname, g_item in gold_map.items():
            if g_item["is_critical"]:
                gold_critical_total += 1

            if cname in pred_map:
                p_item = pred_map[cname]
                tp += 1
                by_template[template]["tp"] += 1
                matched_count += 1

                if (
                    p_item.value is not None
                    and g_item.get("value") is not None
                    and abs(p_item.value - g_item["value"]) <= 1e-3
                ):
                    value_correct += 1
                    by_template[template]["val_ok"] += 1
                elif (
                    p_item.value is None
                    and g_item.get("value") is None
                    and (p_item.value_text or "").lower() == (g_item.get("value_text") or "").lower()
                ):
                    value_correct += 1
                    by_template[template]["val_ok"] += 1

                if normalize_unit(p_item.unit).lower() == normalize_unit(g_item["unit"]).lower():
                    unit_correct += 1

                if p_item.flag.value == g_item["flag"]:
                    flag_correct += 1
                    by_template[template]["flag_ok"] += 1

                if g_item["is_critical"] and p_item.is_critical:
                    gold_critical_detected += 1
            else:
                fn += 1
                by_template[template]["fn"] += 1

        for cname in pred_map:
            if cname not in gold_map:
                fp += 1
                by_template[template]["fp"] += 1

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)

    summary = {
        "mode": mode,
        "num_reports": len(gold_records),
        "total_gold_biomarkers": tp + fn,
        "pii_total_fields": total_pii,
        "pii_leaked_fields": leaked_pii,
        "pii_redaction_recall": round(_safe_div(total_pii - leaked_pii, total_pii), 4),
        "pii_leakage_rate": round(_safe_div(leaked_pii, total_pii), 4),
        "leaked_examples": leaked_examples,
        "extraction_precision": round(precision, 4),
        "extraction_recall": round(recall, 4),
        "extraction_f1": round(f1, 4),
        "value_accuracy": round(_safe_div(value_correct, matched_count), 4),
        "unit_accuracy": round(_safe_div(unit_correct, matched_count), 4),
        "flag_accuracy": round(_safe_div(flag_correct, matched_count), 4),
        "critical_alert_recall": round(_safe_div(gold_critical_detected, gold_critical_total), 4),
        "per_template": {},
    }

    for tmpl, stats in sorted(by_template.items()):
        t_prec = _safe_div(stats["tp"], stats["tp"] + stats["fp"])
        t_rec = _safe_div(stats["tp"], stats["tp"] + stats["fn"])
        t_f1 = _safe_div(2 * t_prec * t_rec, t_prec + t_rec)
        summary["per_template"][tmpl] = {
            "f1": round(t_f1, 4),
            "value_accuracy": round(_safe_div(stats["val_ok"], stats["tp"]), 4),
            "flag_accuracy": round(_safe_div(stats["flag_ok"], stats["tp"]), 4),
            "pii_leakage_rate": round(_safe_div(stats["pii_leaked"], stats["pii_total"]), 4),
        }

    settings.eval_results_dir.mkdir(parents=True, exist_ok=True)
    out_path = settings.eval_results_dir / f"phase1_extraction_{mode}.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Phase 1 Extraction & Privacy Benchmark ===")
    print(f"Mode                  : {mode} ({summary['num_reports']} reports, {summary['total_gold_biomarkers']} markers)")
    print(f"PII Redaction Recall  : {summary['pii_redaction_recall'] * 100:.2f}% (Leakage: {summary['pii_leakage_rate'] * 100:.2f}%)")
    print(f"Biomarker Precision   : {summary['extraction_precision'] * 100:.2f}%")
    print(f"Biomarker Recall      : {summary['extraction_recall'] * 100:.2f}%")
    print(f"Biomarker F1          : {summary['extraction_f1'] * 100:.2f}%")
    print(f"Numeric Value Acc.    : {summary['value_accuracy'] * 100:.2f}%")
    print(f"Unit Match Acc.       : {summary['unit_accuracy'] * 100:.2f}%")
    print(f"Status Flag Acc.      : {summary['flag_accuracy'] * 100:.2f}%")
    print(f"Critical Alert Recall : {summary['critical_alert_recall'] * 100:.2f}%")
    print("\nPer-Template Breakdown:")
    for tmpl, m in summary["per_template"].items():
        print(
            f"  - {tmpl}: F1={m['f1']*100:.1f}%, "
            f"ValueAcc={m['value_accuracy']*100:.1f}%, "
            f"FlagAcc={m['flag_accuracy']*100:.1f}%, "
            f"PIILeak={m['pii_leakage_rate']*100:.1f}%"
        )
    if leaked_examples:
        print("\nWARNING - PII Leaks Found:", leaked_examples)
    print(f"\nSaved JSON report to: {out_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Phase 1 extraction & PII redaction.")
    parser.add_argument("--mode", choices=["rule_based", "llm"], default="rule_based")
    parser.add_argument("--provider", default=None, help="LLM provider when --mode llm")
    parser.add_argument("--model", default=None, help="LLM model when --mode llm")
    parser.add_argument("--limit", type=int, default=0, help="Optional max reports to evaluate")
    args = parser.parse_args()
    evaluate_extraction(
        mode=args.mode,
        provider=args.provider,
        model=args.model,
        limit=args.limit,
    )
