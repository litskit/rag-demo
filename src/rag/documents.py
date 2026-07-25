"""Core document models used across the RAG pipeline."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SourceDocument:
    """A raw document loaded from a supported source file."""

    source_id: str
    path: Path
    content: str
    metadata: dict[str, str]


@dataclass(frozen=True)
class DocumentChunk:
    """A chunk derived from a source document."""

    chunk_id: str
    source_id: str
    content: str
    metadata: dict[str, str]


@dataclass(frozen=True)
class EmbeddedChunk:
    """A document chunk paired with its embedding vector."""

    chunk_id: str
    source_id: str
    content: str
    metadata: dict[str, str]
    vector: list[float]


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned from similarity search."""

    chunk_id: str
    source_id: str
    content: str
    score: float
    metadata: dict[str, str]


@dataclass(frozen=True)
class GeneratedAnswer:
    """An answer produced from retrieved context."""

    answer: str
    citations: list[str]
    used_context: bool




