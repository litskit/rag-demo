from dataclasses import dataclass
from pathlib import Path

from rag.chunking import ChunkingConfig, chunk_document
from rag.config import Settings
from rag.documents import SourceDocument
from rag.embeddings import EmbeddingService
from rag.indexing import IndexingService
from rag.retrieval import RetrievalService
from rag.vector_store import ChromaVectorStore


@dataclass
class FakeEmbeddingProvider:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[float(index), float(index) + 1.0, float(index) + 2.0] for index, _ in enumerate(texts)]


def _index_fixture_chunks(tmp_path: Path) -> RetrievalService:
    settings = Settings(
        chroma_dir=tmp_path / "chroma",
        collection_name="retrieval-test",
        top_k=3,
        score_threshold=0.0,
    )
    embedding_service = EmbeddingService(provider=FakeEmbeddingProvider())
    vector_store = ChromaVectorStore(settings=settings)
    indexer = IndexingService(embedding_service=embedding_service, vector_store=vector_store)
    document = SourceDocument(
        source_id="guide.md",
        path=Path("guide.md"),
        content="alpha beta gamma delta epsilon zeta eta theta iota kappa lambda " * 5,
        metadata={"source_path": "guide.md", "extension": ".md"},
    )
    chunks = chunk_document(document, config=ChunkingConfig(chunk_size=65, chunk_overlap=10))
    indexer.index_chunks(chunks)
    return RetrievalService(
        embedding_service=embedding_service,
        vector_store=vector_store,
        settings=settings,
    )


def test_retrieve_returns_ranked_chunks_from_vector_store(tmp_path: Path) -> None:
    retrieval_service = _index_fixture_chunks(tmp_path)

    results = retrieval_service.retrieve("alpha question", top_k=2)

    assert len(results) == 2
    assert results[0].chunk_id == "guide.md#chunk-0"
    assert results[0].score >= results[1].score


def test_retrieve_applies_score_threshold(tmp_path: Path) -> None:
    retrieval_service = _index_fixture_chunks(tmp_path)

    results = retrieval_service.retrieve("alpha question", top_k=2, score_threshold=1.1)

    assert results == []
