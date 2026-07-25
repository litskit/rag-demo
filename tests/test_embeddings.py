from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pytest

from rag.chunking import ChunkingConfig, chunk_document
from rag.config import Settings
from rag.documents import DocumentChunk, SourceDocument
from rag.embeddings import EmbeddingService, build_embedding_service


@dataclass
class FakeEmbeddingProvider:
    vectors: list[list[float]]
    calls: int = 0
    texts_seen: Optional[list[list[str]]] = None

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.texts_seen is None:
            self.texts_seen = []
        self.texts_seen.append(list(texts))
        return self.vectors[: len(texts)]


def test_embed_chunks_preserves_chunk_order_and_metadata() -> None:
    document = SourceDocument(
        source_id="guide.md",
        path=Path("guide.md"),
        content="alpha beta gamma delta epsilon zeta eta theta iota kappa lambda " * 4,
        metadata={"source_path": "guide.md", "extension": ".md"},
    )
    chunks = chunk_document(document, config=ChunkingConfig(chunk_size=60, chunk_overlap=10))
    provider = FakeEmbeddingProvider(
        vectors=[[float(index), float(index) + 0.5] for index, _ in enumerate(chunks)]
    )

    embedded_chunks = EmbeddingService(provider=provider).embed_chunks(chunks)

    assert [item.chunk_id for item in embedded_chunks] == [chunk.chunk_id for chunk in chunks]
    assert embedded_chunks[0].metadata["source_path"] == "guide.md"
    assert round(sum(value * value for value in embedded_chunks[0].vector), 6) == 1.0


def test_embed_query_returns_single_vector() -> None:
    provider = FakeEmbeddingProvider(vectors=[[1.0, 2.0, 3.0]])

    vector = EmbeddingService(provider=provider).embed_query("what is rag?")

    assert round(sum(value * value for value in vector), 6) == 1.0


def test_build_embedding_service_requires_api_key_for_openai() -> None:
    settings = Settings(
        embedding_provider="openai",
        embedding_model="text-embedding-3-small",
        embedding_dimensions=1536,
        openai_api_key=None,
    )

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_embedding_service(settings=settings)


def test_embed_chunks_rejects_mismatched_vector_count() -> None:
    provider = FakeEmbeddingProvider(vectors=[[0.1, 0.2]])
    first_chunk = DocumentChunk(
        chunk_id="a#chunk-0",
        source_id="a",
        content="chunk one",
        metadata={"source_path": "a"},
    )
    second_chunk = DocumentChunk(
        chunk_id="a#chunk-1",
        source_id="a",
        content="chunk two",
        metadata={"source_path": "a"},
    )

    with pytest.raises(ValueError, match="mismatched"):
        EmbeddingService(provider=provider).embed_chunks([first_chunk, second_chunk])


def test_embed_query_reuses_cached_vector_for_duplicate_queries() -> None:
    provider = FakeEmbeddingProvider(vectors=[[3.0, 4.0]])
    service = EmbeddingService(provider=provider)

    first = service.embed_query("what is rag?")
    second = service.embed_query("what   is   rag?  ")

    assert first == second
    assert provider.calls == 1


def test_embed_chunks_batches_and_deduplicates_repeated_chunk_text() -> None:
    provider = FakeEmbeddingProvider(vectors=[[1.0, 0.0]])
    service = EmbeddingService(provider=provider, batch_size=1)
    chunks = [
        DocumentChunk(chunk_id="a", source_id="a", content="same text", metadata={"source_path": "a"}),
        DocumentChunk(chunk_id="b", source_id="b", content="same text", metadata={"source_path": "b"}),
    ]

    embedded = service.embed_chunks(chunks)

    assert len(embedded) == 2
    assert provider.calls == 1
