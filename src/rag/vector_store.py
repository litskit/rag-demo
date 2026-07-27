"""Vector store integration built on Chroma."""

from __future__ import annotations

from dataclasses import dataclass

import chromadb
from chromadb.config import Settings as ChromaSettings

from .config import Settings, get_settings
from .documents import EmbeddedChunk


@dataclass
class ChromaVectorStore:
    """Local vector store backed by a persistent Chroma collection."""

    settings: Settings

    def __post_init__(self) -> None:
        self._client = chromadb.PersistentClient(
            path=str(self.settings.chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.settings.collection_name,
            metadata={"distance": "cosine"},
        )

    def upsert(self, chunks: list[EmbeddedChunk]) -> None:
        if not chunks:
            return

        self._collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            embeddings=[chunk.vector for chunk in chunks],
            documents=[chunk.content for chunk in chunks],
            metadatas=[chunk.metadata for chunk in chunks],
        )

    def count(self) -> int:
        return self._collection.count()

    def get(self, ids: list[str]) -> dict:
        return self._collection.get(ids=ids)

    def query(self, query_vector: list[float], top_k: int) -> dict:
        return self._collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

    def get_ids_for_source(self, source_id: str) -> list[str]:
        """Return all chunk IDs currently stored for the given source."""
        result = self._collection.get(where={"source_path": source_id})
        return result.get("ids", [])

    def delete(self, ids: list[str]) -> None:
        """Delete chunks by ID."""
        if not ids:
            return
        self._collection.delete(ids=ids)


def build_vector_store(settings: Settings | None = None) -> ChromaVectorStore:
    return ChromaVectorStore(settings=settings or get_settings())
