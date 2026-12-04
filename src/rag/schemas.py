"""Pydantic schemas for the clinical knowledge base, chunks, and RAG retrieval results."""

from pydantic import BaseModel, Field


class MedlineSection(BaseModel):
    """Single clinical section from an authoritative medical guide."""

    heading: str
    content: str


class MedicalDocument(BaseModel):
    """Structured clinical guide scraped from NIH MedlinePlus Lab Tests."""

    doc_id: str
    title: str
    aliases: list[str] = Field(default_factory=list)
    source_url: str
    source_org: str = "NIH MedlinePlus"
    sections: list[MedlineSection] = Field(default_factory=list)


class KnowledgeChunk(BaseModel):
    """Section-aware chunk with contextual header metadata for retrieval & citation."""

    chunk_id: str
    doc_id: str
    test_title: str
    aliases: list[str] = Field(default_factory=list)
    section: str
    source_url: str
    text: str
    contextual_text: str


class RetrievedChunk(BaseModel):
    """Ranked retrieval hit returned by BM25, dense, hybrid, or reranked search."""

    chunk: KnowledgeChunk
    score: float
    mode: str
    rank: int
