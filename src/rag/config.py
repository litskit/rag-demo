from __future__ import annotations

"""Application configuration."""

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-backed application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="RAG_",
        extra="ignore",
    )

    app_name: str = "rag-system"
    env: str = "development"
    log_level: str = "INFO"
    data_dir: Path = Path("data")
    chroma_dir: Path = Path("data/chroma")
    collection_name: str = "documents"
    embedding_provider: str = "openai"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    embedding_batch_size: int = Field(default=32, ge=1)
    llm_provider: str = "openai"
    llm_model: str = "gpt-4.1-mini"
    chunk_size: int = Field(default=500, ge=1)
    chunk_overlap: int = Field(default=50, ge=0)
    top_k: int = Field(default=4, ge=1)
    score_threshold: float = 0.0
    retrieval_candidate_multiplier: int = Field(default=3, ge=1)
    retrieval_max_chunks_per_source: int = Field(default=2, ge=1)
    prompt_max_context_chars: int = Field(default=4000, ge=256)
    prompt_max_chunk_chars: int = Field(default=1200, ge=128)
    openai_api_key: Optional[str] = Field(default=None, validation_alias="OPENAI_API_KEY")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return settings
