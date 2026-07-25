"""Indexing orchestration from chunks to vector storage."""

from __future__ import annotations

from dataclasses import dataclass

from .documents import DocumentChunk, EmbeddedChunk
from .embeddings import EmbeddingService
from .vector_store import ChromaVectorStore


@dataclass
class IndexingService:
    """Coordinates embedding and vector-store upserts."""

    embedding_service: EmbeddingService
    vector_store: ChromaVectorStore

    def index_chunks(self, chunks: list[DocumentChunk]) -> list[EmbeddedChunk]:
        embedded_chunks = self.embedding_service.embed_chunks(chunks)
        self.vector_store.upsert(embedded_chunks)
        return embedded_chunks
