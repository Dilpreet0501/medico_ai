"""Centralized configuration and directory paths for MedicoAI."""

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    sample_reports_dir: Path = PROJECT_ROOT / "data" / "sample_reports"
    knowledge_base_dir: Path = PROJECT_ROOT / "data" / "knowledge_base"
    kb_raw_path: Path = PROJECT_ROOT / "data" / "knowledge_base" / "medlineplus_lab_tests.json"
    kb_chunks_path: Path = PROJECT_ROOT / "data" / "knowledge_base" / "chunks.json"
    qdrant_dir: Path = PROJECT_ROOT / "data" / "qdrant_db"
    flashrank_cache_dir: Path = PROJECT_ROOT / "data" / "flashrank_cache"
    eval_dataset_dir: Path = PROJECT_ROOT / "data" / "eval_dataset"
    eval_results_dir: Path = PROJECT_ROOT / "eval" / "results"

    # RAG & embedding settings
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    reranker_model: str = Field(default="ms-marco-MiniLM-L-12-v2")
    qdrant_collection: str = Field(default="medlineplus_lab_tests")
    chunk_max_words: int = Field(default=220)
    chunk_overlap_words: int = Field(default=40)

    # LLM provider settings (defaults to dummy until API key is added)
    llm_provider: str = Field(default="dummy")
    llm_model: str = Field(default="gemini-3.1-flash-lite")
    llm_base_url: str = Field(default="")
    gemini_api_key: str = Field(default="")
    openai_api_key: str = Field(default="")
    groq_api_key: str = Field(default="")
    ollama_base_url: str = Field(default="http://localhost:11434")
    llm_timeout_seconds: float = Field(default=40.0)


settings = Settings()
