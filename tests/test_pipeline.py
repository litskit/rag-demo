from dataclasses import dataclass
from pathlib import Path

from rag.config import Settings
from rag.embeddings import EmbeddingService
from rag.indexing import IndexingService
from rag.llm import LLMService
from rag.pipeline import build_pipeline
from rag.retrieval import RetrievalService
from rag.vector_store import ChromaVectorStore


@dataclass
class FakeEmbeddingProvider:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[float(index), float(index) + 1.0, float(index) + 2.0] for index, _ in enumerate(texts)]


@dataclass
class FakeLLMProvider:
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return "RAG answers using the indexed fixture documents."


def test_pipeline_ingests_fixture_documents_and_answers_queries(tmp_path: Path) -> None:
    settings = Settings(
        chroma_dir=tmp_path / "chroma",
        collection_name="pipeline-test",
        chunk_size=80,
        chunk_overlap=10,
        top_k=2,
    )
    embedding_service = EmbeddingService(provider=FakeEmbeddingProvider())
    vector_store = ChromaVectorStore(settings=settings)
    indexing_service = IndexingService(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )
    retrieval_service = RetrievalService(
        embedding_service=embedding_service,
        vector_store=vector_store,
        settings=settings,
    )
    llm_service = LLMService(provider=FakeLLMProvider())
    pipeline = build_pipeline(
        indexing_service=indexing_service,
        retrieval_service=retrieval_service,
        llm_service=llm_service,
        settings=settings,
    )

    ingestion_result = pipeline.ingest_path(Path("tests/fixtures/docs"))
    answer = pipeline.answer("What do the fixture documents describe?")

    assert ingestion_result.document_count == 2
    assert ingestion_result.chunk_count >= 2
    assert answer.answer == "RAG answers using the indexed fixture documents."
    assert answer.used_context is True
    assert answer.citations


def test_pipeline_returns_fallback_when_index_is_empty(tmp_path: Path) -> None:
    settings = Settings(
        chroma_dir=tmp_path / "chroma",
        collection_name="pipeline-empty",
        chunk_size=80,
        chunk_overlap=10,
        top_k=2,
    )
    embedding_service = EmbeddingService(provider=FakeEmbeddingProvider())
    vector_store = ChromaVectorStore(settings=settings)
    pipeline = build_pipeline(
        indexing_service=IndexingService(embedding_service=embedding_service, vector_store=vector_store),
        retrieval_service=RetrievalService(
            embedding_service=embedding_service,
            vector_store=vector_store,
            settings=settings,
        ),
        llm_service=LLMService(provider=FakeLLMProvider()),
        settings=settings,
    )

    answer = pipeline.answer("What is missing?")

    assert answer.used_context is False
    assert answer.citations == []
