"""End-to-end RAG orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .chunking import ChunkingConfig, chunk_documents
from .config import Settings, get_settings
from .documents import GeneratedAnswer, SourceDocument
from .indexing import IndexingService
from .llm import LLMService
from .loaders import load_documents
from .retrieval import RetrievalService


@dataclass(frozen=True)
class IngestionResult:
    document_count: int
    chunk_count: int


@dataclass
class RAGPipeline:
    """Coordinates ingestion and answering across the RAG stack."""

    indexing_service: IndexingService
    retrieval_service: RetrievalService
    llm_service: LLMService
    settings: Settings

    @property
    def chunking_config(self) -> ChunkingConfig:
        return ChunkingConfig(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )

    def ingest_documents(self, documents: list[SourceDocument]) -> IngestionResult:
        chunks = chunk_documents(documents, config=self.chunking_config)
        self.indexing_service.index_chunks(chunks)
        return IngestionResult(document_count=len(documents), chunk_count=len(chunks))

    def ingest_path(self, root: Path) -> IngestionResult:
        documents = load_documents(root)
        return self.ingest_documents(documents)

    def answer(self, query: str) -> GeneratedAnswer:
        retrieved_chunks = self.retrieval_service.retrieve(query=query)
        return self.llm_service.answer(query=query, chunks=retrieved_chunks)


def build_pipeline(
    indexing_service: IndexingService,
    retrieval_service: RetrievalService,
    llm_service: LLMService,
    settings: Settings | None = None,
) -> RAGPipeline:
    return RAGPipeline(
        indexing_service=indexing_service,
        retrieval_service=retrieval_service,
        llm_service=llm_service,
        settings=settings or get_settings(),
    )
