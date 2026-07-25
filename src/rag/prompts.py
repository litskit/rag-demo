"""Prompt assembly helpers for RAG generation."""

from __future__ import annotations

from .documents import RetrievedChunk

SYSTEM_PROMPT = (
    "You answer questions using only the provided context. "
    "If the context is insufficient, say that the answer could not be grounded in the indexed documents."
)


def build_context_block(chunks: list[RetrievedChunk]) -> str:
    lines: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        source_path = chunk.metadata.get("source_path", chunk.source_id)
        lines.append(f"[{index}] source={source_path} score={chunk.score:.4f}")
        lines.append(chunk.content)
    return "\n\n".join(lines)


def build_user_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    context_block = build_context_block(chunks)
    return (
        f"Question:\n{query}\n\n"
        f"Context:\n{context_block}\n\n"
        "Answer the question with concise grounded reasoning and cite sources using their source paths."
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
