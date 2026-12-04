"""Build local chunks, cached dense embeddings (FastEmbed), Qdrant vector index, and warm reranker."""

import hashlib
import json

from fastembed import TextEmbedding
from flashrank import Ranker, RerankRequest
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointIdsList, PointStruct, VectorParams

from src.config import settings
from src.rag.chunker import build_chunks
from src.rag.schemas import MedicalDocument


def _clear_collection_points(client: QdrantClient, collection_name: str) -> None:
    """Remove all existing points without deleting folders (avoids Windows/OneDrive rmdir locks)."""
    while True:
        records, _ = client.scroll(
            collection_name=collection_name,
            limit=500,
            with_payload=False,
            with_vectors=False,
        )
        if not records:
            break
        ids = [rec.id for rec in records]
        client.delete(
            collection_name=collection_name,
            points_selector=PointIdsList(points=ids),
        )


def _compute_or_load_embeddings(texts: list[str], chunks_hash: str) -> list[list[float]]:
    """Load cached chunk embeddings if chunks.json hash matches, else compute and cache."""
    npy_path = settings.knowledge_base_dir / "doc_structure_embeddings.npy"
    sha_path = settings.knowledge_base_dir / "doc_structure_embeddings.sha256"

    if npy_path.exists() and sha_path.exists():
        saved_hash = sha_path.read_text(encoding="utf-8").strip()
        if saved_hash == chunks_hash:
            arr = np.load(npy_path)
            if len(arr) == len(texts):
                print(
                    f"Loaded {len(arr)} cached embeddings from {npy_path.name} (dim={arr.shape[1]}).",
                    flush=True,
                )
                return arr.tolist()

    print(f"Loading local embedding model: {settings.embedding_model}", flush=True)
    embedder = TextEmbedding(model_name=settings.embedding_model)
    vectors: list[list[float]] = []
    total = len(texts)
    for idx, vec in enumerate(embedder.embed(texts, batch_size=32), start=1):
        vectors.append(vec.tolist())
        if idx % 500 == 0 or idx == total:
            print(f"  Embedded {idx}/{total} chunks...", flush=True)

    arr = np.asarray(vectors, dtype=np.float32)
    np.save(npy_path, arr)
    sha_path.write_text(chunks_hash, encoding="utf-8")
    print(f"Generated and cached {len(vectors)} embeddings (dim={arr.shape[1]}).", flush=True)
    return vectors


def build_indexes(warm_reranker: bool = True) -> int:
    """Chunk MedlinePlus docs, embed locally, index into Qdrant, and close client cleanly."""
    if not settings.kb_raw_path.exists():
        raise FileNotFoundError(
            f"MedlinePlus KB not found at {settings.kb_raw_path}. "
            "Run `python -m src.rag.knowledge_builder` first."
        )

    raw_docs = json.loads(settings.kb_raw_path.read_text(encoding="utf-8"))
    docs = [MedicalDocument(**item) for item in raw_docs]

    chunks = build_chunks(docs, output_path=settings.kb_chunks_path)
    print(
        f"Created {len(chunks)} section-aware chunks from {len(docs)} documents -> {settings.kb_chunks_path}",
        flush=True,
    )

    chunks_hash = hashlib.sha256(settings.kb_chunks_path.read_bytes()).hexdigest()
    texts = [chunk.contextual_text for chunk in chunks]
    vectors = _compute_or_load_embeddings(texts, chunks_hash)
    vector_dim = len(vectors[0])

    settings.qdrant_dir.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(settings.qdrant_dir))
    try:
        if not client.collection_exists(settings.qdrant_collection):
            client.create_collection(
                collection_name=settings.qdrant_collection,
                vectors_config=VectorParams(size=vector_dim, distance=Distance.COSINE),
            )
        else:
            _clear_collection_points(client, settings.qdrant_collection)

        points = [
            PointStruct(
                id=idx,
                vector=vectors[idx],
                payload=chunks[idx].model_dump(),
            )
            for idx in range(len(chunks))
        ]

        batch_size = 64
        for start in range(0, len(points), batch_size):
            client.upsert(
                collection_name=settings.qdrant_collection,
                points=points[start : start + batch_size],
            )
        print(
            f"Indexed {len(points)} chunks into Qdrant collection "
            f"'{settings.qdrant_collection}' at {settings.qdrant_dir}",
            flush=True,
        )
    finally:
        client.close()

    if warm_reranker:
        settings.flashrank_cache_dir.mkdir(parents=True, exist_ok=True)
        print(f"Warming local FlashRank reranker cache: {settings.reranker_model}", flush=True)
        ranker = Ranker(
            model_name=settings.reranker_model,
            cache_dir=str(settings.flashrank_cache_dir),
        )
        ranker.rerank(
            RerankRequest(
                query="hemoglobin test",
                passages=[{"id": 0, "text": "Hemoglobin measures oxygen-carrying protein in red blood cells."}],
            )
        )
        print("FlashRank reranker ready.", flush=True)

    return len(chunks)


if __name__ == "__main__":
    build_indexes()
