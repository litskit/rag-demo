"""Embeddings abstraction and provider-backed implementations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from openai import OpenAI

from .config import Settings, get_settings
from .documents import DocumentChunk, EmbeddedChunk


class EmbeddingProvider(Protocol):
    """Provider contract for embedding text."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text."""


@dataclass
class OpenAIEmbeddingProvider:
    """OpenAI-compatible embeddings provider."""

    api_key: str
    model: str
    dimensions: int | None = None

    def __post_init__(self) -> None:
        self._client = OpenAI(api_key=self.api_key)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        response = self._client.embeddings.create(
            input=texts,
            model=self.model,
            dimensions=self.dimensions,
        )
        return [item.embedding for item in response.data]


@dataclass
class EmbeddingService:
    """Application-facing embedding service."""

    provider: EmbeddingProvider

    def embed_chunks(self, chunks: list[DocumentChunk]) -> list[EmbeddedChunk]:
        vectors = self.provider.embed_texts([chunk.content for chunk in chunks])
        if len(vectors) != len(chunks):
            raise ValueError("embedding provider returned a mismatched vector count")

        return [
            EmbeddedChunk(
                chunk_id=chunk.chunk_id,
                source_id=chunk.source_id,
                content=chunk.content,
                metadata=dict(chunk.metadata),
                vector=vector,
            )
            for chunk, vector in zip(chunks, vectors)
        ]

    def embed_query(self, query: str) -> list[float]:
        vectors = self.provider.embed_texts([query])
        if len(vectors) != 1:
            raise ValueError("embedding provider returned an unexpected query vector count")
        return vectors[0]


def build_embedding_service(
    settings: Settings | None = None,
    provider: EmbeddingProvider | None = None,
) -> EmbeddingService:
    if provider is not None:
        return EmbeddingService(provider=provider)

    resolved_settings = settings or get_settings()
    if resolved_settings.embedding_provider != "openai":
        raise ValueError(f"unsupported embedding provider: {resolved_settings.embedding_provider}")
    if not resolved_settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is required for the OpenAI embedding provider")

    return EmbeddingService(
        provider=OpenAIEmbeddingProvider(
            api_key=resolved_settings.openai_api_key,
            model=resolved_settings.embedding_model,
            dimensions=resolved_settings.embedding_dimensions,
        )
    )
