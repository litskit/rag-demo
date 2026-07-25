"""Retrieval from the vector store."""

from __future__ import annotations

from dataclasses import dataclass

from .config import Settings, get_settings
from .documents import RetrievedChunk
from .embeddings import EmbeddingService
from .vector_store import ChromaVectorStore


@dataclass
class RetrievalService:
    """Coordinates query embedding and similarity search."""

    embedding_service: EmbeddingService
    vector_store: ChromaVectorStore
    settings: Settings

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        query_vector = self.embedding_service.embed_query(query)
        search_results = self.vector_store.query(
            query_vector=query_vector,
            top_k=top_k or self.settings.top_k,
        )

        distances = search_results.get("distances", [[]])[0]
        documents = search_results.get("documents", [[]])[0]
        metadatas = search_results.get("metadatas", [[]])[0]
        ids = search_results.get("ids", [[]])[0]
        minimum_score = self.settings.score_threshold if score_threshold is None else score_threshold

        results: list[RetrievedChunk] = []
        for chunk_id, content, metadata, distance in zip(ids, documents, metadatas, distances):
            score = max(0.0, 1.0 - float(distance))
            if score < minimum_score:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    source_id=metadata.get("source_path", chunk_id),
                    content=content,
                    score=score,
                    metadata=metadata,
                )
            )
        return results


def build_retrieval_service(
    embedding_service: EmbeddingService,
    vector_store: ChromaVectorStore,
    settings: Settings | None = None,
) -> RetrievalService:
    return RetrievalService(
        embedding_service=embedding_service,
        vector_store=vector_store,
        settings=settings or get_settings(),
    )
