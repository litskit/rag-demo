"""Document chunking for downstream embedding and retrieval."""

from __future__ import annotations

from dataclasses import dataclass

from .documents import DocumentChunk, SourceDocument


@dataclass(frozen=True)
class ChunkingConfig:
    """Controls how raw document text is segmented."""

    chunk_size: int = 500
    chunk_overlap: int = 50

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")


def chunk_document(document: SourceDocument, config: ChunkingConfig | None = None) -> list[DocumentChunk]:
    """Split a source document into stable overlapping chunks."""

    resolved_config = config or ChunkingConfig()
    segments = _split_text(
        text=document.content,
        chunk_size=resolved_config.chunk_size,
        chunk_overlap=resolved_config.chunk_overlap,
    )

    chunks: list[DocumentChunk] = []
    total_chunks = len(segments)
    for index, (start, end, content) in enumerate(segments):
        metadata = dict(document.metadata)
        metadata.update(
            {
                "chunk_index": str(index),
                "chunk_count": str(total_chunks),
                "chunk_start": str(start),
                "chunk_end": str(end),
            }
        )
        chunks.append(
            DocumentChunk(
                chunk_id=f"{document.source_id}#chunk-{index}",
                source_id=document.source_id,
                content=content,
                metadata=metadata,
            )
        )
    return chunks


def chunk_documents(
    documents: list[SourceDocument],
    config: ChunkingConfig | None = None,
) -> list[DocumentChunk]:
    """Chunk a list of source documents."""

    chunks: list[DocumentChunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, config=config))
    return chunks


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[tuple[int, int, str]]:
    if not text:
        return []

    segments: list[tuple[int, int, str]] = []
    text_length = len(text)
    start = 0

    while start < text_length:
        tentative_end = min(start + chunk_size, text_length)
        end = tentative_end
        if tentative_end < text_length:
            boundary = max(
                text.rfind("\n", start, tentative_end),
                text.rfind(" ", start, tentative_end),
            )
            if boundary > start:
                end = boundary

        chunk_text = text[start:end].strip()
        if chunk_text:
            segments.append((start, end, chunk_text))

        if end >= text_length:
            break

        next_start = max(end - chunk_overlap, start + 1)
        while next_start < text_length and text[next_start].isspace():
            next_start += 1
        start = next_start

    return segments
