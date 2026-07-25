"""Retrieval from the vector store."""

from __future__ import annotations

from dataclasses import dataclass
import re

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
        normalized_query = _normalize_query(query)
        if not normalized_query:
            return []

        query_vector = self.embedding_service.embed_query(normalized_query)
        requested_top_k = top_k or self.settings.top_k
        search_results = self.vector_store.query(
            query_vector=query_vector,
            top_k=max(
                requested_top_k,
                requested_top_k * self.settings.retrieval_candidate_multiplier,
            ),
        )

        distances = search_results.get("distances", [[]])[0]
        documents = search_results.get("documents", [[]])[0]
        metadatas = search_results.get("metadatas", [[]])[0]
        ids = search_results.get("ids", [[]])[0]
        minimum_score = self.settings.score_threshold if score_threshold is None else score_threshold
        query_terms = _extract_terms(normalized_query)

        scored_results: list[RetrievedChunk] = []
        for chunk_id, content, metadata, distance in zip(ids, documents, metadatas, distances):
            vector_score = 1.0 / (1.0 + max(float(distance), 0.0))
            lexical_score = _lexical_overlap_score(query_terms, content)
            score = (0.8 * vector_score) + (0.2 * lexical_score)
            if score < minimum_score:
                continue
            result_metadata = dict(metadata)
            result_metadata.update(
                {
                    "vector_score": f"{vector_score:.6f}",
                    "lexical_score": f"{lexical_score:.6f}",
                    "retrieval_score": f"{score:.6f}",
                }
            )
            scored_results.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    source_id=metadata.get("source_path", chunk_id),
                    content=content,
                    score=score,
                    metadata=result_metadata,
                )
            )

        ranked_results = sorted(
            scored_results,
            key=lambda item: (
                item.score,
                float(item.metadata.get("vector_score", "0")),
            ),
            reverse=True,
        )

        per_source_counts: dict[str, int] = {}
        final_results: list[RetrievedChunk] = []
        for result in ranked_results:
            source_key = result.metadata.get("source_path", result.source_id)
            current_count = per_source_counts.get(source_key, 0)
            if current_count >= self.settings.retrieval_max_chunks_per_source:
                continue
            per_source_counts[source_key] = current_count + 1
            final_results.append(result)
            if len(final_results) >= requested_top_k:
                break

        return final_results


def _normalize_query(query: str) -> str:
    return " ".join(query.split())


def _extract_terms(text: str) -> set[str]:
    stopwords = {
        "a",
        "an",
        "and",
        "are",
        "for",
        "how",
        "in",
        "is",
        "of",
        "on",
        "or",
        "the",
        "to",
        "what",
        "when",
        "where",
        "why",
    }
    return {term for term in re.findall(r"[a-z0-9]+", text.lower()) if term not in stopwords}


def _lexical_overlap_score(query_terms: set[str], content: str) -> float:
    if not query_terms:
        return 0.0

    content_terms = _extract_terms(content)
    if not content_terms:
        return 0.0

    matches = len(query_terms.intersection(content_terms))
    return matches / len(query_terms)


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
