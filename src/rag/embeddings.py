"""Embeddings abstraction and provider-backed implementations."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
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
    batch_size: int = 32
    _cache: dict[str, list[float]] = field(default_factory=dict)

    def embed_chunks(self, chunks: list[DocumentChunk]) -> list[EmbeddedChunk]:
        vectors = self._embed_texts([chunk.content for chunk in chunks])

        return [
            EmbeddedChunk(
                chunk_id=chunk.chunk_id,
                source_id=chunk.source_id,
                content=chunk.content,
                metadata=dict(chunk.metadata),
                vector=list(vector),
            )
            for chunk, vector in zip(chunks, vectors)
        ]

    def embed_query(self, query: str) -> list[float]:
        cleaned_query = _prepare_text(query)
        if not cleaned_query:
            raise ValueError("query must not be empty after normalization")

        vectors = self._embed_texts([cleaned_query])
        if len(vectors) != 1:
            raise ValueError("embedding provider returned an unexpected query vector count")
        return list(vectors[0])

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        prepared_texts = [_prepare_text(text) for text in texts]
        pending_texts: list[str] = []
        pending_seen: set[str] = set()

        for text in prepared_texts:
            if not text:
                raise ValueError("embedding input must not be empty after normalization")
            if text in self._cache or text in pending_seen:
                continue
            pending_texts.append(text)
            pending_seen.add(text)

        for start in range(0, len(pending_texts), self.batch_size):
            batch = pending_texts[start:start + self.batch_size]
            vectors = self.provider.embed_texts(batch)
            if len(vectors) != len(batch):
                raise ValueError("embedding provider returned a mismatched vector count")
            for text, vector in zip(batch, vectors):
                self._cache[text] = _normalize_vector(vector)

        return [list(self._cache[text]) for text in prepared_texts]


def _prepare_text(text: str) -> str:
    return " ".join(text.split())


def _normalize_vector(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return list(vector)
    return [value / norm for value in vector]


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
        ),
        batch_size=resolved_settings.embedding_batch_size,
    )
