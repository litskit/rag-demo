"""Indexing orchestration from chunks to vector storage."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from .documents import DocumentChunk, EmbeddedChunk
from .embeddings import EmbeddingService
from .vector_store import ChromaVectorStore

LOGGER = logging.getLogger(__name__)


@dataclass
class IndexingService:
    """Coordinates embedding and vector-store upserts."""

    embedding_service: EmbeddingService
    vector_store: ChromaVectorStore

    def index_chunks(self, chunks: list[DocumentChunk]) -> list[EmbeddedChunk]:
        # Build a per-source index of the incoming chunk IDs so we can detect
        # chunks that were removed since the last ingest of each source.
        new_ids_by_source: dict[str, set[str]] = {}
        for chunk in chunks:
            new_ids_by_source.setdefault(chunk.source_id, set()).add(chunk.chunk_id)

        for source_id, new_ids in new_ids_by_source.items():
            existing_ids = set(self.vector_store.get_ids_for_source(source_id))
            stale_ids = existing_ids - new_ids
            if stale_ids:
                LOGGER.info(
                    "Removing %d stale chunk(s) for source %s",
                    len(stale_ids),
                    source_id,
                )
                self.vector_store.delete(list(stale_ids))

        embedded_chunks = self.embedding_service.embed_chunks(chunks)
        self.vector_store.upsert(embedded_chunks)
        return embedded_chunks
