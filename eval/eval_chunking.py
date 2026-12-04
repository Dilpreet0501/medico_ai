"""3-way chunking ablation benchmark: fixed_size vs semantic vs doc_structure."""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.eval_retrieval import _compute_query_metrics
from src.config import settings
from src.rag.chunker import ChunkStrategy, build_chunks
from src.rag.retriever import medical_tokenize
from src.rag.schemas import KnowledgeChunk, MedicalDocument

STRATEGIES: tuple[ChunkStrategy, ...] = ("fixed_size", "semantic", "doc_structure")

_HARD_DISTRACTOR_IDS: tuple[str, ...] = (
    "alkaline-phosphatase",
    "basic-metabolic-panel-bmp",
    "comprehensive-metabolic-panel-cmp",
    "complete-blood-count-cbc",
    "blood-differential",
    "hematocrit-test",
    "rdw-red-cell-distribution-width",
    "chloride-blood-test",
    "carbon-dioxide-co2-in-blood",
    "anion-gap-blood-test",
    "phosphate-in-blood",
    "prealbumin-blood-test",
    "blood-in-urine",
    "glucose-in-urine-test",
    "bilirubin-in-urine",
    "calcium-in-urine-test",
    "microalbumin-creatinine-ratio",
    "white-blood-cell-wbc-in-stool",
    "red-blood-cell-antibody-screen",
    "hemoglobin-electrophoresis",
    "natriuretic-peptide-tests-bnp-nt-probnp",
    "partial-thromboplastin-time-ptt-test",
    "lactate-dehydrogenase-ldh-test",
    "homocysteine-test",
    "parathyroid-hormone-pth-test",
    "follicle-stimulating-hormone-fsh-levels-test",
)


def _select_stratified_corpus(
    all_docs: list[MedicalDocument],
    queries: list[dict],
    target_docs: int = 60,
) -> list[MedicalDocument]:
    """Build a 60-document clinical sub-corpus: all gold docs + high-confusability distractors."""
    doc_by_id = {d.doc_id: d for d in all_docs}
    selected_ids: list[str] = []
    seen: set[str] = set()

    # 1. Include every gold doc referenced by the 60 benchmark queries
    for q in queries:
        for did in q["expected_doc_ids"]:
            if did in doc_by_id and did not in seen:
                selected_ids.append(did)
                seen.add(did)

    # 2. Add clinical lookalike / panel distractors up to target_docs
    for did in _HARD_DISTRACTOR_IDS:
        if len(selected_ids) >= target_docs:
            break
        if did in doc_by_id and did not in seen:
            selected_ids.append(did)
            seen.add(did)

    # 3. Deterministic alphabetical top-up if needed
    for did in sorted(doc_by_id.keys()):
        if len(selected_ids) >= target_docs:
            break
        if did not in seen:
            selected_ids.append(did)
            seen.add(did)

    return [doc_by_id[did] for did in sorted(selected_ids)]


def _evaluate_strategy(
    strategy: ChunkStrategy,
    docs: list[MedicalDocument],
    queries: list[dict],
    embedder: TextEmbedding,
) -> dict:
    """Chunk, index into in-memory Qdrant + BM25, and score dense & hybrid retrieval."""
    t_start = time.perf_counter()
    chunks = build_chunks(docs, strategy=strategy, embedder=embedder)

    texts = [c.contextual_text for c in chunks]
    vectors = [vec.tolist() for vec in embedder.embed(texts, batch_size=64)]
    vec_dim = len(vectors[0])

    bm25 = BM25Okapi([medical_tokenize(t) for t in texts])
    qdrant = QdrantClient(":memory:")
    collection_name = f"ablation_{strategy}"
    qdrant.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=vec_dim, distance=Distance.COSINE),
    )
    points = [
        PointStruct(id=i, vector=vectors[i], payload=chunks[i].model_dump())
        for i in range(len(chunks))
    ]
    for start in range(0, len(points), 128):
        qdrant.upsert(collection_name=collection_name, points=points[start : start + 128])

    index_time_sec = round(time.perf_counter() - t_start, 2)
    avg_words = round(sum(len(c.text.split()) for c in chunks) / max(len(chunks), 1), 1)

    query_vecs = [vec.tolist() for vec in embedder.embed([q["query"] for q in queries], batch_size=32)]

    def _bm25_hits(query_text: str, k: int) -> list[KnowledgeChunk]:
        tokens = medical_tokenize(query_text)
        if not tokens:
            return []
        scores = bm25.get_scores(tokens)
        top_idx = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)[:k]
        return [chunks[i] for i in top_idx]

    def _dense_hits(qvec: list[float], k: int) -> list[KnowledgeChunk]:
        resp = qdrant.query_points(
            collection_name=collection_name,
            query=qvec,
            limit=k,
            with_payload=True,
        )
        return [KnowledgeChunk(**(pt.payload or {})) for pt in resp.points]

    def _hybrid_hits(query_text: str, qvec: list[float], k: int = 5, cand_k: int = 20) -> list[KnowledgeChunk]:
        b_hits = _bm25_hits(query_text, cand_k)
        d_hits = _dense_hits(qvec, cand_k)
        rrf_scores: dict[str, float] = {}
        lookup: dict[str, KnowledgeChunk] = {}
        for rank, ch in enumerate(b_hits, start=1):
            lookup[ch.chunk_id] = ch
            rrf_scores[ch.chunk_id] = rrf_scores.get(ch.chunk_id, 0.0) + 1.0 / (60 + rank)
        for rank, ch in enumerate(d_hits, start=1):
            lookup[ch.chunk_id] = ch
            rrf_scores[ch.chunk_id] = rrf_scores.get(ch.chunk_id, 0.0) + 1.0 / (60 + rank)
        best_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:k]
        return [lookup[cid] for cid in best_ids]

    eval_modes: dict[str, dict] = {}
    try:
        for mode_name in ("dense", "hybrid"):
            buckets: dict[str, list[float]] = defaultdict(list)
            cat_buckets: dict[str, list[float]] = defaultdict(list)

            for item, qvec in zip(queries, query_vecs):
                hits = (
                    _dense_hits(qvec, k=5)
                    if mode_name == "dense"
                    else _hybrid_hits(item["query"], qvec, k=5, cand_k=20)
                )
                doc_ids = [h.doc_id for h in hits]
                qm = _compute_query_metrics(doc_ids, item["expected_doc_ids"])
                for mkey, mval in qm.items():
                    buckets[mkey].append(mval)
                cat_buckets[item["category"]].append(qm["recall_5"])

            n = len(queries)
            eval_modes[mode_name] = {
                "hit_1": round(sum(buckets["hit_1"]) / n, 4),
                "recall_3": round(sum(buckets["recall_3"]) / n, 4),
                "recall_5": round(sum(buckets["recall_5"]) / n, 4),
                "mrr_5": round(sum(buckets["mrr_5"]) / n, 4),
                "ndcg_5": round(sum(buckets["ndcg_5"]) / n, 4),
                "category_recall_5": {
                    cat: round(sum(vals) / len(vals), 4)
                    for cat, vals in sorted(cat_buckets.items())
                },
            }
    finally:
        qdrant.close()

    return {
        "strategy": strategy,
        "num_chunks": len(chunks),
        "avg_words_per_chunk": avg_words,
        "index_time_sec": index_time_sec,
        "modes": eval_modes,
    }


def run_chunking_ablation() -> dict:
    """Benchmark fixed_size vs semantic vs doc_structure on a 60-doc stratified clinical corpus."""
    if not settings.kb_raw_path.exists():
        raise FileNotFoundError(f"KB not found at {settings.kb_raw_path}")
    queries_path = settings.eval_dataset_dir / "retrieval_queries.json"
    if not queries_path.exists():
        raise FileNotFoundError(f"Queries not found at {queries_path}")

    all_docs = [MedicalDocument(**d) for d in json.loads(settings.kb_raw_path.read_text(encoding="utf-8"))]
    queries = json.loads(queries_path.read_text(encoding="utf-8"))
    eval_docs = _select_stratified_corpus(all_docs, queries, target_docs=60)

    print(
        f"Running 3-way chunking ablation across {len(eval_docs)} stratified NIH docs "
        f"(all gold docs + hard clinical distractors) and {len(queries)} queries...",
        flush=True,
    )
    embedder = TextEmbedding(model_name=settings.embedding_model)

    strategy_results: dict[str, dict] = {}
    for strategy in STRATEGIES:
        print(f"  Evaluating strategy: {strategy} ...", flush=True)
        strategy_results[strategy] = _evaluate_strategy(strategy, eval_docs, queries, embedder)
        print(
            f"    -> {strategy}: {strategy_results[strategy]['num_chunks']} chunks "
            f"in {strategy_results[strategy]['index_time_sec']}s",
            flush=True,
        )

    report = {
        "num_docs": len(eval_docs),
        "total_kb_docs": len(all_docs),
        "corpus_scope": "60-doc stratified clinical sub-corpus (all gold docs + high-confusability panel/urine/blood distractors)",
        "num_queries": len(queries),
        "embedding_model": settings.embedding_model,
        "strategies": strategy_results,
    }
    settings.eval_results_dir.mkdir(parents=True, exist_ok=True)
    out_path = settings.eval_results_dir / "phase2_chunking_ablation.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Phase 2 Chunking Strategy Ablation (60-Doc Clinical Sub-Corpus, 60 Queries) ===")
    print(f"{'Strategy':<15} {'Chunks':>7} {'AvgWords':>9} {'Mode':<8} {'Hit@1':>7} {'Recall@5':>9} {'MRR@5':>7} {'NDCG@5':>7}")
    print("-" * 78)
    for strategy in STRATEGIES:
        s = strategy_results[strategy]
        for mode_name in ("dense", "hybrid"):
            m = s["modes"][mode_name]
            print(
                f"{strategy:<15} {s['num_chunks']:>7} {s['avg_words_per_chunk']:>9.1f} "
                f"{mode_name:<8} {m['hit_1']*100:>6.1f}% {m['recall_5']*100:>8.1f}% "
                f"{m['mrr_5']:>7.3f} {m['ndcg_5']:>7.3f}"
            )
    print(f"\nSaved JSON report to: {out_path}")
    return report


if __name__ == "__main__":
    run_chunking_ablation()
