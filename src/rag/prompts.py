"""Prompt assembly helpers for RAG generation."""

from __future__ import annotations

from .documents import RetrievedChunk

SYSTEM_PROMPT = (
    "You answer questions using only the provided context. "
    "Do not use outside knowledge. "
    "If the context is insufficient, say that the answer could not be grounded in the indexed documents. "
    "When context is present, explain the answer briefly and cite the source paths that support it."
)


def build_context_block(
    chunks: list[RetrievedChunk],
    max_context_chars: int = 4000,
    max_chunk_chars: int = 1200,
) -> str:
    lines: list[str] = []
    total_chars = 0
    for index, chunk in enumerate(chunks, start=1):
        source_path = chunk.metadata.get("source_path", chunk.source_id)
        chunk_text = _truncate_text(chunk.content, max_chunk_chars)
        block = (
            f"<chunk rank=\"{index}\" source=\"{source_path}\" score=\"{chunk.score:.4f}\">\n"
            f"{chunk_text}\n"
            f"</chunk>"
        )
        if total_chars + len(block) > max_context_chars:
            break
        lines.append(block)
        total_chars += len(block)
    return "\n\n".join(lines)


def build_user_prompt(
    query: str,
    chunks: list[RetrievedChunk],
    max_context_chars: int = 4000,
    max_chunk_chars: int = 1200,
) -> str:
    normalized_query = normalize_query(query)
    context_block = build_context_block(
        chunks,
        max_context_chars=max_context_chars,
        max_chunk_chars=max_chunk_chars,
    )
    return (
        f"Question:\n{normalized_query}\n\n"
        f"Context:\n{context_block}\n\n"
        "Instructions:\n"
        "1. Use only the provided context.\n"
        "2. If the context is insufficient, explicitly say so.\n"
        "3. Keep the answer concise and grounded.\n"
        "4. Cite source paths inline when you use a fact."
    )


def extract_citations(chunks: list[RetrievedChunk]) -> list[str]:
    seen: set[str] = set()
    citations: list[str] = []
    for chunk in chunks:
        source_path = chunk.metadata.get("source_path", chunk.source_id)
        if source_path in seen:
            continue
        seen.add(source_path)
        citations.append(source_path)
    return citations


def normalize_query(query: str) -> str:
    return " ".join(query.split())


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return f"{text[: max_chars - 3].rstrip()}..."
