from dataclasses import dataclass
from pathlib import Path

from rag.chunking import ChunkingConfig, chunk_document
from rag.config import Settings
from rag.documents import SourceDocument
from rag.embeddings import EmbeddingService
from rag.indexing import IndexingService
from rag.vector_store import ChromaVectorStore


@dataclass
class FakeEmbeddingProvider:
    dimensions: int = 3

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[float(index), float(index) + 1.0, float(index) + 2.0] for index, _ in enumerate(texts)]


def _build_chunks() -> list:
    document = SourceDocument(
        source_id="guide.md",
        path=Path("guide.md"),
        content="alpha beta gamma delta epsilon zeta eta theta iota kappa lambda " * 4,
        metadata={"source_path": "guide.md", "extension": ".md"},
    )
    return chunk_document(document, config=ChunkingConfig(chunk_size=70, chunk_overlap=10))


def test_index_chunks_upserts_into_chroma(tmp_path: Path) -> None:
    settings = Settings(chroma_dir=tmp_path / "chroma", collection_name="test-index")
    service = IndexingService(
        embedding_service=EmbeddingService(provider=FakeEmbeddingProvider()),
        vector_store=ChromaVectorStore(settings=settings),
    )

    chunks = _build_chunks()
    embedded_chunks = service.index_chunks(chunks)

    assert len(embedded_chunks) == len(chunks)
    assert service.vector_store.count() == len(chunks)


def test_index_chunks_is_idempotent_for_existing_chunk_ids(tmp_path: Path) -> None:
    settings = Settings(chroma_dir=tmp_path / "chroma", collection_name="test-idempotent")
    service = IndexingService(
        embedding_service=EmbeddingService(provider=FakeEmbeddingProvider()),
        vector_store=ChromaVectorStore(settings=settings),
    )
    chunks = _build_chunks()

    service.index_chunks(chunks)
    service.index_chunks(chunks)

    assert service.vector_store.count() == len(chunks)


def test_upsert_replaces_existing_document_content(tmp_path: Path) -> None:
    settings = Settings(chroma_dir=tmp_path / "chroma", collection_name="test-replace")
    store = ChromaVectorStore(settings=settings)
    service = IndexingService(
        embedding_service=EmbeddingService(provider=FakeEmbeddingProvider()),
        vector_store=store,
    )

    chunks = _build_chunks()
    service.index_chunks(chunks)

    changed_first = chunks[0]
    replacement_chunk = type(changed_first)(
        chunk_id=changed_first.chunk_id,
        source_id=changed_first.source_id,
        content="updated content",
        metadata=changed_first.metadata,
    )
    service.index_chunks([replacement_chunk])

    stored = store.get(ids=[replacement_chunk.chunk_id])
    assert stored["documents"][0] == "updated content"
