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
