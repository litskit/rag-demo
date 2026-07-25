from dataclasses import dataclass
from pathlib import Path

import pytest

from rag.chunking import ChunkingConfig, chunk_document
from rag.config import Settings
from rag.documents import DocumentChunk, SourceDocument
from rag.embeddings import EmbeddingService, build_embedding_service


@dataclass
class FakeEmbeddingProvider:
    vectors: list[list[float]]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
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
    assert embedded_chunks[0].vector == [0.0, 0.5]


def test_embed_query_returns_single_vector() -> None:
    provider = FakeEmbeddingProvider(vectors=[[1.0, 2.0, 3.0]])

    vector = EmbeddingService(provider=provider).embed_query("what is rag?")

    assert vector == [1.0, 2.0, 3.0]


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
    chunk = DocumentChunk(
        chunk_id="a#chunk-0",
        source_id="a",
        content="chunk",
        metadata={"source_path": "a"},
    )

    with pytest.raises(ValueError, match="mismatched"):
        EmbeddingService(provider=provider).embed_chunks([chunk, chunk])
