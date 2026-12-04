"""Chunking strategies for clinical documents: fixed_size, doc_structure, and semantic."""

import json
import re
from pathlib import Path
from typing import Literal

from fastembed import TextEmbedding
import numpy as np

from src.config import settings
from src.rag.schemas import KnowledgeChunk, MedicalDocument

ChunkStrategy = Literal["fixed_size", "doc_structure", "semantic"]


def _split_sentences(text: str) -> list[str]:
    """Split text cleanly into paragraphs and sentences without breaking short lines."""
    sentences: list[str] = []
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        parts = re.split(r"(?<=[.!?])\s+|\n(?=- )", para)
        for p in parts:
            cleaned = p.strip()
            if cleaned:
                sentences.append(cleaned)
    return sentences


def _merge_short_fragments(sentences: list[str], min_words: int = 8) -> list[str]:
    """Group ultra-short fragments/bullets with the adjacent sentence for faster semantic chunking."""
    merged: list[str] = []
    buffer: list[str] = []
    buffer_words = 0

    for sent in sentences:
        buffer.append(sent)
        buffer_words += len(sent.split())
        if buffer_words >= min_words:
            merged.append(" ".join(buffer))
            buffer = []
            buffer_words = 0

    if buffer:
        if merged:
            merged[-1] = f"{merged[-1]} {' '.join(buffer)}"
        else:
            merged.append(" ".join(buffer))
    return merged


def chunk_document_fixed_size(
    doc: MedicalDocument,
    window_words: int = 180,
    overlap_words: int = 30,
) -> list[KnowledgeChunk]:
    """Naive baseline: fixed word-window slicing with NO section boundaries or metadata headers."""
    full_text = "\n\n".join(sec.content for sec in doc.sections if sec.content.strip())
    words = full_text.split()
    if not words:
        return []

    step = max(1, window_words - overlap_words)
    chunks: list[KnowledgeChunk] = []

    for idx, start in enumerate(range(0, len(words), step)):
        slice_words = words[start : start + window_words]
        if not slice_words:
            break
        body = " ".join(slice_words)
        chunks.append(
            KnowledgeChunk(
                chunk_id=f"{doc.doc_id}__fixed_c{idx:02d}",
                doc_id=doc.doc_id,
                test_title=doc.title,
                aliases=doc.aliases,
                section="Full Document",
                source_url=doc.source_url,
                text=body,
                contextual_text=body,
            )
        )
        if start + window_words >= len(words):
            break
    return chunks


def chunk_document(
    doc: MedicalDocument,
    max_words: int = 220,
    overlap_words: int = 40,
) -> list[KnowledgeChunk]:
    """Document-structure strategy: section-preserving splits with contextual headers."""
    chunks: list[KnowledgeChunk] = []
    alias_str = ", ".join(doc.aliases) if doc.aliases else "None"

    for sec_idx, section in enumerate(doc.sections):
        sentences = _split_sentences(section.content)
        if not sentences:
            continue

        section_chunks: list[str] = []
        current_sents: list[str] = []
        current_words = 0

        for sent in sentences:
            sent_words = len(sent.split())
            if current_sents and (current_words + sent_words > max_words):
                section_chunks.append(" ".join(current_sents))
                overlap_sents: list[str] = []
                overlap_count = 0
                for prev in reversed(current_sents):
                    prev_len = len(prev.split())
                    if overlap_count + prev_len <= overlap_words or not overlap_sents:
                        overlap_sents.insert(0, prev)
                        overlap_count += prev_len
                    else:
                        break
                current_sents = overlap_sents
                current_words = overlap_count

            current_sents.append(sent)
            current_words += sent_words

        if current_sents:
            section_chunks.append(" ".join(current_sents))

        for chunk_idx, body in enumerate(section_chunks):
            chunk_id = f"{doc.doc_id}__s{sec_idx:02d}_c{chunk_idx:02d}"
            contextual_text = (
                f"Test: {doc.title} | Aliases: {alias_str} | Section: {section.heading}\n"
                f"{body}"
            )
            chunks.append(
                KnowledgeChunk(
                    chunk_id=chunk_id,
                    doc_id=doc.doc_id,
                    test_title=doc.title,
                    aliases=doc.aliases,
                    section=section.heading,
                    source_url=doc.source_url,
                    text=body,
                    contextual_text=contextual_text,
                )
            )

    return chunks


def chunk_documents_semantic(
    docs: list[MedicalDocument],
    max_words: int = 220,
    min_words: int = 60,
    sim_threshold: float = 0.72,
    embedder: TextEmbedding | None = None,
) -> list[KnowledgeChunk]:
    """Semantic chunking: split on embedding cosine-similarity drops across adjacent sentences."""
    doc_sentences: list[list[str]] = []
    flat_sentences: list[str] = []

    for doc in docs:
        raw_text = "\n\n".join(sec.content for sec in doc.sections if sec.content.strip())
        sents = _merge_short_fragments(_split_sentences(raw_text), min_words=8)
        doc_sentences.append(sents)
        flat_sentences.extend(sents)

    if not flat_sentences:
        return []

    model = embedder or TextEmbedding(model_name=settings.embedding_model)
    raw_vecs = list(model.embed(flat_sentences, batch_size=128))
    vec_matrix = np.asarray(raw_vecs, dtype=np.float32)
    norms = np.linalg.norm(vec_matrix, axis=1, keepdims=True) + 1e-12
    vec_matrix = vec_matrix / norms

    all_chunks: list[KnowledgeChunk] = []
    cursor = 0

    for doc, sents in zip(docs, doc_sentences):
        n_sents = len(sents)
        if n_sents == 0:
            continue
        doc_vecs = vec_matrix[cursor : cursor + n_sents]
        cursor += n_sents

        if n_sents > 1:
            sims = [float(np.dot(doc_vecs[i], doc_vecs[i + 1])) for i in range(n_sents - 1)]
            doc_thresh = min(sim_threshold, float(np.percentile(sims, 25))) if len(sims) >= 2 else sim_threshold
        else:
            sims = []
            doc_thresh = sim_threshold

        groups: list[str] = []
        current: list[str] = [sents[0]]
        current_words = len(sents[0].split())

        for idx in range(1, n_sents):
            sent = sents[idx]
            sent_words = len(sent.split())
            sim = sims[idx - 1]
            topic_shift = sim < doc_thresh and current_words >= min_words
            too_long = current_words + sent_words > max_words

            if topic_shift or too_long:
                groups.append(" ".join(current))
                current = [sent]
                current_words = sent_words
            else:
                current.append(sent)
                current_words += sent_words

        if current:
            groups.append(" ".join(current))

        for chunk_idx, body in enumerate(groups):
            contextual_text = f"Test: {doc.title}\n{body}"
            all_chunks.append(
                KnowledgeChunk(
                    chunk_id=f"{doc.doc_id}__sem_c{chunk_idx:02d}",
                    doc_id=doc.doc_id,
                    test_title=doc.title,
                    aliases=doc.aliases,
                    section="Semantic Segment",
                    source_url=doc.source_url,
                    text=body,
                    contextual_text=contextual_text,
                )
            )

    return all_chunks


def build_chunks(
    docs: list[MedicalDocument],
    strategy: ChunkStrategy = "doc_structure",
    max_words: int | None = None,
    overlap_words: int | None = None,
    output_path: Path | None = None,
    embedder: TextEmbedding | None = None,
) -> list[KnowledgeChunk]:
    """Chunk MedicalDocument list using `fixed_size`, `doc_structure`, or `semantic`."""
    m_words = max_words or settings.chunk_max_words
    o_words = overlap_words or settings.chunk_overlap_words

    if strategy == "fixed_size":
        all_chunks = [
            chunk
            for doc in docs
            for chunk in chunk_document_fixed_size(doc, window_words=180, overlap_words=30)
        ]
    elif strategy == "doc_structure":
        all_chunks = [
            chunk
            for doc in docs
            for chunk in chunk_document(doc, max_words=m_words, overlap_words=o_words)
        ]
    elif strategy == "semantic":
        all_chunks = chunk_documents_semantic(docs, max_words=m_words, embedder=embedder)
    else:
        raise ValueError(f"Unknown chunking strategy: '{strategy}'")

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [chunk.model_dump() for chunk in all_chunks]
        output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return all_chunks
