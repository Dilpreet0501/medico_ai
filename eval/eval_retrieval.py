"""Phase 2 retrieval ablation benchmark: BM25 vs Dense vs Hybrid RRF vs Hybrid + Rerank."""

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings
from src.rag.retriever import HybridRetriever, RetrievalMode

MODES: tuple[RetrievalMode, ...] = ("bm25", "dense", "hybrid", "hybrid_rerank")


def _compute_query_metrics(retrieved_doc_ids: list[str], expected_doc_ids: list[str]) -> dict[str, float]:
    expected_set = set(expected_doc_ids)
    if not expected_set:
        return {"hit_1": 0.0, "recall_3": 0.0, "recall_5": 0.0, "mrr_5": 0.0, "ndcg_5": 0.0}

    hit_1 = 1.0 if (retrieved_doc_ids and retrieved_doc_ids[0] in expected_set) else 0.0
    recall_3 = len(set(retrieved_doc_ids[:3]) & expected_set) / len(expected_set)
    recall_5 = len(set(retrieved_doc_ids[:5]) & expected_set) / len(expected_set)

    mrr_5 = 0.0
    for rank_idx, doc_id in enumerate(retrieved_doc_ids[:5], start=1):
        if doc_id in expected_set:
            mrr_5 = 1.0 / rank_idx
            break

    # Binary relevance NDCG@5 counting each expected doc_id at most once
    seen_rel: set[str] = set()
    dcg = 0.0
    for rank_idx, doc_id in enumerate(retrieved_doc_ids[:5], start=1):
        if doc_id in expected_set and doc_id not in seen_rel:
            seen_rel.add(doc_id)
            dcg += 1.0 / math.log2(rank_idx + 1)

    ideal_hits = min(len(expected_set), 5)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    ndcg_5 = dcg / idcg if idcg > 0 else 0.0

    return {
        "hit_1": hit_1,
        "recall_3": recall_3,
        "recall_5": recall_5,
        "mrr_5": mrr_5,
        "ndcg_5": ndcg_5,
    }


def evaluate_retrieval() -> dict:
    """Run all 4 retrieval modes on the 48-query benchmark and export results."""
    queries_path = settings.eval_dataset_dir / "retrieval_queries.json"
    if not queries_path.exists():
        raise FileNotFoundError(
            f"Benchmark queries not found at {queries_path}. "
            "Run `python scripts/build_retrieval_benchmark.py` first."
        )

    queries = json.loads(queries_path.read_text(encoding="utf-8"))
    results_summary: dict[str, dict] = {}

    with HybridRetriever() as retriever:
        # Warm up dense + reranker once outside timed query loop so cold model load doesn't skew latency
        _ = retriever.search("hemoglobin blood test", mode="hybrid_rerank", top_k=3)

        for mode in MODES:
            metric_buckets: dict[str, list[float]] = defaultdict(list)
            cat_buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

            for item in queries:
                t0 = time.perf_counter()
                hits = retriever.search(item["query"], mode=mode, top_k=5, candidate_k=20)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                retrieved_doc_ids = [h.chunk.doc_id for h in hits]
                qm = _compute_query_metrics(retrieved_doc_ids, item["expected_doc_ids"])

                for k, v in qm.items():
                    metric_buckets[k].append(v)
                    cat_buckets[item["category"]][k].append(v)
                metric_buckets["latency_ms"].append(elapsed_ms)

            n = len(queries)
            mode_summary = {
                "hit_1": round(sum(metric_buckets["hit_1"]) / n, 4),
                "recall_3": round(sum(metric_buckets["recall_3"]) / n, 4),
                "recall_5": round(sum(metric_buckets["recall_5"]) / n, 4),
                "mrr_5": round(sum(metric_buckets["mrr_5"]) / n, 4),
                "ndcg_5": round(sum(metric_buckets["ndcg_5"]) / n, 4),
                "avg_latency_ms": round(sum(metric_buckets["latency_ms"]) / n, 2),
                "by_category": {},
            }
            for cat, cmetrics in sorted(cat_buckets.items()):
                cn = len(cmetrics["recall_5"])
                mode_summary["by_category"][cat] = {
                    "recall_5": round(sum(cmetrics["recall_5"]) / cn, 4),
                    "mrr_5": round(sum(cmetrics["mrr_5"]) / cn, 4),
                }
            results_summary[mode] = mode_summary

    report = {
        "num_queries": len(queries),
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model,
        "modes": results_summary,
    }

    settings.eval_results_dir.mkdir(parents=True, exist_ok=True)
    out_path = settings.eval_results_dir / "phase2_retrieval_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== Phase 2 Medical Retrieval Ablation Benchmark ({len(queries)} Queries) ===")
    print(f"{'Mode':<16} {'Hit@1':>8} {'Recall@3':>10} {'Recall@5':>10} {'MRR@5':>8} {'NDCG@5':>8} {'Latency':>11}")
    print("-" * 77)
    for mode in MODES:
        m = results_summary[mode]
        print(
            f"{mode:<16} "
            f"{m['hit_1']*100:>7.1f}% "
            f"{m['recall_3']*100:>9.1f}% "
            f"{m['recall_5']*100:>9.1f}% "
            f"{m['mrr_5']:>8.3f} "
            f"{m['ndcg_5']:>8.3f} "
            f"{m['avg_latency_ms']:>8.1f} ms"
        )

    print("\nRecall@5 by Query Category:")
    categories = sorted(next(iter(results_summary.values()))["by_category"].keys())
    header = f"{'Category':<26}" + "".join(f"{mode:>15}" for mode in MODES)
    print(header)
    print("-" * len(header))
    for cat in categories:
        row = f"{cat:<26}" + "".join(
            f"{results_summary[mode]['by_category'][cat]['recall_5']*100:>14.1f}%" for mode in MODES
        )
        print(row)

    print(f"\nSaved JSON benchmark to: {out_path}")
    return report


if __name__ == "__main__":
    evaluate_retrieval()
