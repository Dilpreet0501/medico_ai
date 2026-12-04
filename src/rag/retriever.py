"""4-mode clinical retriever: BM25, Dense Vector, Hybrid (RRF), and Hybrid + Cross-Encoder Rerank."""

import json
import re
import threading
from typing import Literal

from fastembed import TextEmbedding
from flashrank import Ranker, RerankRequest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

from src.config import settings
from src.extraction.schemas import LabReport, SeverityFlag
from src.rag.schemas import KnowledgeChunk, RetrievedChunk

RetrievalMode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "for", "on", "with", "at", "by", "from", "as",
    "into", "about", "and", "or", "if", "this", "that", "these", "those",
    "what", "which", "who", "whom", "whose", "why", "how", "when", "where",
    "do", "does", "did", "can", "could", "should", "would", "may", "might",
    "my", "your", "their", "our", "it", "its", "mean", "means", "meaning",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-+][a-z0-9]*)*")


def medical_tokenize(text: str) -> list[str]:
    """Tokenize clinical queries & chunks while keeping acronyms (HbA1c, B12, K+, 25-OH)."""
    lowered = text.lower()
    raw_tokens = _TOKEN_RE.findall(lowered)
    tokens: list[str] = []
    for tok in raw_tokens:
        cleaned = tok.strip("-")
        if not cleaned or cleaned in _STOPWORDS:
            continue
        tokens.append(cleaned)
        # Also emit split sub-parts for hyphenated medical terms (e.g., 25-oh -> 25, oh)
        if "-" in cleaned:
            for sub in cleaned.split("-"):
                if sub and sub not in _STOPWORDS:
                    tokens.append(sub)
    return tokens


class HybridRetriever:
    """Supports ablation across BM25, Dense, Hybrid RRF, and Hybrid + FlashRank Rerank."""

    def __init__(self) -> None:
        if not settings.kb_chunks_path.exists():
            raise FileNotFoundError(
                f"Chunk file not found at {settings.kb_chunks_path}. "
                "Run `python -m src.rag.indexer` first."
            )

        raw_chunks = json.loads(settings.kb_chunks_path.read_text(encoding="utf-8"))
        self.chunks: list[KnowledgeChunk] = [KnowledgeChunk(**c) for c in raw_chunks]
        self._chunk_by_id: dict[str, KnowledgeChunk] = {c.chunk_id: c for c in self.chunks}

        tokenized_corpus = [medical_tokenize(c.contextual_text) for c in self.chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)

        # Lazy-loaded heavy/locked components so BM25-only calls don't touch Qdrant lock
        self._qdrant_lock = threading.Lock()
        self._qdrant: QdrantClient | None = None
        self._embedder: TextEmbedding | None = None
        self._ranker: Ranker | None = None

    def __enter__(self) -> "HybridRetriever":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Close local Qdrant client cleanly to avoid file lock conflicts on Windows."""
        if self._qdrant is not None:
            self._qdrant.close()
            self._qdrant = None

    def _get_qdrant(self) -> QdrantClient:
        with self._qdrant_lock:
            if self._qdrant is not None:
                return self._qdrant

            try:
                settings.qdrant_dir.mkdir(parents=True, exist_ok=True)
                client = QdrantClient(path=str(settings.qdrant_dir))
            except OSError:
                client = QdrantClient(":memory:")

            try:
                has_collection = client.collection_exists(settings.qdrant_collection)
                needs_index = (
                    not has_collection
                    or client.count(settings.qdrant_collection).count == 0
                )
                if needs_index:
                    embedder = self._get_embedder()
                    texts = [c.contextual_text for c in self.chunks]
                    vectors = [vec.tolist() for vec in embedder.embed(texts, batch_size=32)]
                    vector_dim = len(vectors[0])
                    if not has_collection:
                        client.create_collection(
                            collection_name=settings.qdrant_collection,
                            vectors_config=VectorParams(size=vector_dim, distance=Distance.COSINE),
                        )
                    points = [
                        PointStruct(
                            id=idx,
                            vector=vectors[idx],
                            payload=self.chunks[idx].model_dump(),
                        )
                        for idx in range(len(self.chunks))
                    ]
                    for start in range(0, len(points), 64):
                        client.upsert(
                            collection_name=settings.qdrant_collection,
                            points=points[start : start + 64],
                        )
            except Exception:
                client.close()
                raise

            self._qdrant = client
            return self._qdrant

    def _get_embedder(self) -> TextEmbedding:
        if self._embedder is None:
            self._embedder = TextEmbedding(model_name=settings.embedding_model)
        return self._embedder

    def _get_ranker(self) -> Ranker:
        if self._ranker is None:
            settings.flashrank_cache_dir.mkdir(parents=True, exist_ok=True)
            self._ranker = Ranker(
                model_name=settings.reranker_model,
                cache_dir=str(settings.flashrank_cache_dir),
            )
        return self._ranker

    def _search_bm25(self, query: str, top_k: int) -> list[tuple[KnowledgeChunk, float]]:
        tokens = medical_tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in ranked_indices]

    def _search_dense(self, query: str, top_k: int) -> list[tuple[KnowledgeChunk, float]]:
        embedder = self._get_embedder()
        client = self._get_qdrant()
        query_vec = next(embedder.embed([query])).tolist()
        response = client.query_points(
            collection_name=settings.qdrant_collection,
            query=query_vec,
            limit=top_k,
            with_payload=True,
        )
        hits: list[tuple[KnowledgeChunk, float]] = []
        for pt in response.points:
            payload = pt.payload or {}
            chunk = KnowledgeChunk(**payload)
            hits.append((chunk, float(pt.score)))
        return hits

    def _search_hybrid_rrf(
        self, query: str, top_k: int, candidate_k: int = 20, rrf_k: int = 60
    ) -> list[tuple[KnowledgeChunk, float]]:
        bm25_hits = self._search_bm25(query, top_k=candidate_k)
        dense_hits = self._search_dense(query, top_k=candidate_k)

        rrf_scores: dict[str, float] = {}
        chunk_lookup: dict[str, KnowledgeChunk] = {}

        for rank, (chunk, _score) in enumerate(bm25_hits, start=1):
            chunk_lookup[chunk.chunk_id] = chunk
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)

        for rank, (chunk, _score) in enumerate(dense_hits, start=1):
            chunk_lookup[chunk.chunk_id] = chunk
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)

        sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]
        return [(chunk_lookup[cid], rrf_scores[cid]) for cid in sorted_ids]

    def search(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 5,
        candidate_k: int = 20,
    ) -> list[RetrievedChunk]:
        """Retrieve ranked clinical knowledge chunks using the chosen retrieval mode."""
        if mode == "bm25":
            raw_hits = self._search_bm25(query, top_k=top_k)
        elif mode == "dense":
            raw_hits = self._search_dense(query, top_k=top_k)
        elif mode == "hybrid":
            raw_hits = self._search_hybrid_rrf(query, top_k=top_k, candidate_k=candidate_k)
        elif mode == "hybrid_rerank":
            candidates = self._search_hybrid_rrf(query, top_k=candidate_k, candidate_k=candidate_k)
            if not candidates:
                raw_hits = []
            else:
                ranker = self._get_ranker()
                passages = [
                    {"id": idx, "text": chunk.contextual_text}
                    for idx, (chunk, _) in enumerate(candidates)
                ]
                reranked = ranker.rerank(RerankRequest(query=query, passages=passages))
                raw_hits = [
                    (candidates[int(item["id"])][0], float(item["score"]))
                    for item in reranked[:top_k]
                ]
        else:
            raise ValueError(f"Unknown retrieval mode: '{mode}'")

        return [
            RetrievedChunk(chunk=chunk, score=round(score, 6), mode=mode, rank=idx)
            for idx, (chunk, score) in enumerate(raw_hits, start=1)
        ]

    GENERIC_META_DOCS: frozenset[str] = frozenset(
        {
            "how-to-prepare-for-a-lab-test",
            "how-to-prepare-your-child-for-a-lab-test",
            "what-you-need-to-know-about-blood-testing",
            "how-to-understand-your-lab-results",
            "how-to-cope-with-medical-test-anxiety",
            "differential-diagnosis",
        }
    )

    CLINICAL_QUERY_ALIASES: dict[str, str] = {
        "mch": "Red Blood Cell (RBC) Indices",
        "mchc": "Red Blood Cell (RBC) Indices",
        "rdw": "RDW (Red Cell Distribution Width)",
        "rdw-cv": "RDW (Red Cell Distribution Width)",
        "rdw-sd": "RDW Blood Test",
        "red cell distribution width sd": "RDW Blood Test",
        "red cell distribution width cv": "RDW (Red Cell Distribution Width)",
        "rdwcv": "RDW (Red Cell Distribution Width)",
        "rdwsd": "RDW Blood Test",
        "neutrophil": "Blood Differential",
        "neutrophils": "Blood Differential",
        "segmented": "Blood Differential",
        "band": "Blood Differential",
        "stab": "Blood Differential",
        "lymphocyte": "Blood Differential",
        "lymphocytes": "Blood Differential",
        "monocyte": "Blood Differential",
        "monocytes": "Blood Differential",
        "eosinophil": "Blood Differential",
        "eosinophils": "Blood Differential",
        "basophil": "Blood Differential",
        "basophils": "Blood Differential",
        "pct": "Platelet Tests",
        "plateletcrit": "Platelet Tests",
        "pdw": "Platelet Tests",
        "mpv": "Platelet Tests",
        "p-lcc": "Platelet Tests",
        "p-lcr": "Platelet Tests",
        "plcr": "Platelet Tests",
        "plcr (platelet-large cell ratio)": "Platelet Tests",
        "urine rbcs": "Blood in Urine",
        "rbcs": "Blood in Urine",
        "urinary albumin": "Microalbumin Creatinine Ratio",
        "urine albumin/creatinine ratio": "Microalbumin Creatinine Ratio",
        "urinary creatinine": "Creatinine Test",
        "urea": "BUN (Blood Urea Nitrogen)",
        "bun (blood urea nitrogen)": "BUN (Blood Urea Nitrogen)",
        "acetone": "Ketones in Urine",
    }

    def retrieve_for_lab_report(
        self,
        report: LabReport,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 3,
    ) -> dict[str, list[RetrievedChunk]]:
        """Retrieve NIH MedlinePlus evidence for every biomarker in a Phase 1 LabReport.

        Critical and abnormal markers are ordered first to prioritize clinical attention.
        """
        severity_priority = {
            SeverityFlag.CRITICAL_HIGH: 0,
            SeverityFlag.CRITICAL_LOW: 0,
            SeverityFlag.HIGH: 1,
            SeverityFlag.LOW: 1,
            SeverityFlag.NORMAL: 2,
            SeverityFlag.UNKNOWN: 3,
        }
        ordered = sorted(
            report.results,
            key=lambda r: (severity_priority.get(r.flag, 3), r.canonical_name),
        )

        is_large_report = len(ordered) > 20
        rerank_budget = 10
        query_cache: dict[tuple[str, str, str], list[RetrievedChunk]] = {}
        evidence: dict[str, list[RetrievedChunk]] = {}
        for res in ordered:
            base_name = re.sub(
                r"\s*\((?:%|absolute)\)\s*$", "", res.canonical_name, flags=re.IGNORECASE
            ).strip()
            target_term = self.CLINICAL_QUERY_ALIASES.get(
                res.canonical_name.lower(),
                self.CLINICAL_QUERY_ALIASES.get(base_name.lower(), res.canonical_name),
            )
            if res.flag in (SeverityFlag.CRITICAL_HIGH, SeverityFlag.HIGH):
                query = f"{target_term} lab test high elevated result meaning"
            elif res.flag in (SeverityFlag.CRITICAL_LOW, SeverityFlag.LOW):
                query = f"{target_term} lab test low result meaning"
            else:
                query = f"What is {target_term} test"

            if mode == "hybrid_rerank" and is_large_report:
                if res.flag in (SeverityFlag.NORMAL, SeverityFlag.UNKNOWN):
                    effective_mode: RetrievalMode = "hybrid"
                elif res.flag in (SeverityFlag.CRITICAL_HIGH, SeverityFlag.CRITICAL_LOW):
                    effective_mode = mode
                else:
                    rerank_key = (mode, target_term.lower(), query)
                    if rerank_key in query_cache:
                        evidence[res.canonical_name] = query_cache[rerank_key]
                        continue
                    if rerank_budget > 0:
                        effective_mode = mode
                        rerank_budget -= 1
                    else:
                        effective_mode = "hybrid"
            else:
                effective_mode = mode

            cache_key = (effective_mode, target_term.lower(), query)
            if cache_key in query_cache:
                evidence[res.canonical_name] = query_cache[cache_key]
                continue

            candidates = self.search(
                query=query,
                mode=effective_mode,
                top_k=max(top_k * 3, 8),
            )
            aligned = self._align_hits_to_biomarker(
                target_term, candidates, top_k=top_k, mode=effective_mode
            )
            query_cache[cache_key] = aligned
            evidence[res.canonical_name] = aligned

        return evidence

    @classmethod
    def _align_hits_to_biomarker(
        cls,
        canonical_name: str,
        candidates: list[RetrievedChunk],
        top_k: int,
        mode: str = "hybrid_rerank",
    ) -> list[RetrievedChunk]:
        """Prefer exact biomarker title/doc_id matches and filter out generic/irrelevant pages."""
        filtered = [h for h in candidates if h.chunk.doc_id not in cls.GENERIC_META_DOCS]
        if not filtered:
            return []

        name_tokens = [
            tok for tok in medical_tokenize(canonical_name) if len(tok) >= 3
        ]
        if not name_tokens:
            return filtered[:top_k]

        core_phrase = re.sub(r"\([^)]*\)", "", canonical_name).strip().lower()

        def _title_match_tier(hit: RetrievedChunk) -> int:
            title_low = hit.chunk.test_title.lower()
            doc_low = hit.chunk.doc_id.lower()
            if core_phrase and (core_phrase in title_low or core_phrase.replace(" ", "-") in doc_low):
                return 0
            title_tokens = set(medical_tokenize(hit.chunk.test_title))
            if all(tok in title_tokens for tok in name_tokens):
                return 1
            if any(tok in title_tokens for tok in name_tokens):
                return 2
            return 3

        scored = [(_title_match_tier(h), h.rank, h) for h in filtered]
        in_domain = [item for item in scored if item[0] < 3]
        if in_domain:
            # Keep title-relevant hits; include high-confidence cross-encoder hits only if needed
            selected = sorted(in_domain, key=lambda x: (x[0], x[1]))[:top_k]
        else:
            # Tier 3 has zero title/doc overlap: only keep chunks that explicitly mention a target token in text
            text_matched = [
                item
                for item in scored
                if any(
                    re.search(rf"\b{re.escape(tok)}\b", item[2].chunk.text.lower())
                    for tok in name_tokens
                )
            ]
            if mode == "hybrid_rerank":
                high_conf = [item for item in text_matched if item[2].score >= 0.45]
                selected = sorted(high_conf, key=lambda x: x[1])[:top_k]
            else:
                selected = sorted(text_matched, key=lambda x: x[1])[:top_k]

        return [
            hit.model_copy(update={"rank": idx})
            for idx, (_, _, hit) in enumerate(selected, start=1)
        ]
