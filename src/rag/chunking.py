"""Document chunking for downstream embedding and retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha1
import re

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
    """Split a source document into stable, structure-aware chunks."""

    resolved_config = config or ChunkingConfig()
    segments = _split_text(
        text=document.content,
        chunk_size=resolved_config.chunk_size,
        chunk_overlap=resolved_config.chunk_overlap,
    )

    chunks: list[DocumentChunk] = []
    total_chunks = len(segments)
    for index, (start, end, content, section_heading) in enumerate(segments):
        metadata = dict(document.metadata)
        metadata.update(
            {
                "chunk_index": str(index),
                "chunk_count": str(total_chunks),
                "chunk_start": str(start),
                "chunk_end": str(end),
                "section_heading": section_heading,
                "chunk_sha1": sha1(content.encode("utf-8")).hexdigest(),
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
    blocks = _build_blocks(text)
    if not text:
        return []

    segments: list[tuple[int, int, str, str]] = []
    current_blocks: list[tuple[int, int, str, str]] = []
    current_length = 0

    for start, end, content, section_heading in blocks:
        block_length = len(content)
        if current_blocks and current_length + block_length > chunk_size:
            segments.append(_merge_blocks(current_blocks))
            current_blocks = _overlap_blocks(current_blocks, chunk_overlap)
            current_length = sum(len(block[2]) for block in current_blocks)

        if block_length > chunk_size:
            for split_segment in _split_large_block(start, content, section_heading, chunk_size, chunk_overlap):
                if current_blocks:
                    segments.append(_merge_blocks(current_blocks))
                    current_blocks = []
                    current_length = 0
                segments.append(split_segment)
            continue

        current_blocks.append((start, end, content, section_heading))
        current_length += block_length

    if current_blocks:
        segments.append(_merge_blocks(current_blocks))

    return segments


def _build_blocks(text: str) -> list[tuple[int, int, str, str]]:
    blocks: list[tuple[int, int, str, str]] = []
    active_heading = ""
    cursor = 0

    for paragraph in re.split(r"\n\s*\n", text):
        content = paragraph.strip()
        if not content:
            cursor += len(paragraph) + 2
            continue

        start = text.find(paragraph, cursor)
        end = start + len(paragraph)
        cursor = end

        heading = _extract_heading(content)
        if heading:
            active_heading = heading

        section_heading = active_heading
        block_text = content
        if section_heading and not content.startswith(section_heading):
            block_text = f"{section_heading}\n{content}"

        blocks.append((start, end, block_text, section_heading))

    return blocks


def _extract_heading(content: str) -> str:
    first_line = content.splitlines()[0].strip()
    if first_line.startswith("#"):
        return first_line.lstrip("# ").strip()
    return ""


def _merge_blocks(blocks: list[tuple[int, int, str, str]]) -> tuple[int, int, str, str]:
    start = blocks[0][0]
    end = blocks[-1][1]
    texts = [block[2] for block in blocks]
    section_heading = blocks[-1][3]
    return start, end, "\n\n".join(texts).strip(), section_heading


def _overlap_blocks(
    blocks: list[tuple[int, int, str, str]],
    chunk_overlap: int,
) -> list[tuple[int, int, str, str]]:
    if chunk_overlap <= 0:
        return []

    overlapped: list[tuple[int, int, str, str]] = []
    carried_length = 0
    for block in reversed(blocks):
        carried_length += len(block[2])
        overlapped.insert(0, block)
        if carried_length >= chunk_overlap:
            break
    return overlapped


def _split_large_block(
    start_offset: int,
    content: str,
    section_heading: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[int, int, str, str]]:
    segments: list[tuple[int, int, str, str]] = []
    local_start = 0
    content_length = len(content)

    while local_start < content_length:
        local_end = min(local_start + chunk_size, content_length)
        if local_end < content_length:
            boundary = max(
                content.rfind("\n", local_start, local_end),
                content.rfind(". ", local_start, local_end),
                content.rfind(" ", local_start, local_end),
            )
            if boundary > local_start:
                local_end = boundary + (1 if content[boundary:boundary + 2] == ". " else 0)

        chunk_text = content[local_start:local_end].strip()
        if chunk_text:
            segments.append(
                (
                    start_offset + local_start,
                    start_offset + local_end,
                    chunk_text,
                    section_heading,
                )
            )

        if local_end >= content_length:
            break

        local_start = max(local_end - chunk_overlap, local_start + 1)
        while local_start < content_length and content[local_start].isspace():
            local_start += 1

    return segments
