"""Document source discovery and loading."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

from .documents import SourceDocument

LOGGER = logging.getLogger(__name__)
SUPPORTED_EXTENSIONS = frozenset({".md", ".txt"})


def discover_source_files(root: Path, extensions: Iterable[str] | None = None) -> list[Path]:
    """Return supported source files beneath the root in deterministic order."""

    normalized_extensions = {
        extension if extension.startswith(".") else f".{extension}"
        for extension in (extensions or SUPPORTED_EXTENSIONS)
    }
    files = [
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in normalized_extensions
    ]
    return sorted(files)


def load_document(path: Path, root: Path | None = None) -> SourceDocument:
    """Load a supported file into a source document."""

    resolved_root = root.resolve() if root else path.parent.resolve()
    relative_path = path.resolve().relative_to(resolved_root)

    try:
        content = path.read_text(encoding="utf-8")
        had_decode_replacement = "false"
    except UnicodeDecodeError:
        LOGGER.warning("UTF-8 decode failed for %s, replacing invalid characters", path)
        content = path.read_text(encoding="utf-8", errors="replace")
        had_decode_replacement = "true"

    metadata = {
        "source_path": relative_path.as_posix(),
        "file_name": path.name,
        "extension": path.suffix.lower(),
        "character_count": str(len(content)),
        "line_count": str(len(content.splitlines())),
        "decode_replacement": had_decode_replacement,
    }
    return SourceDocument(
        source_id=relative_path.as_posix(),
        path=path.resolve(),
        content=content,
        metadata=metadata,
    )


def load_documents(root: Path, extensions: Iterable[str] | None = None) -> list[SourceDocument]:
    """Load all supported documents beneath the root."""

    documents: list[SourceDocument] = []
    for path in discover_source_files(root, extensions=extensions):
        try:
            documents.append(load_document(path=path, root=root))
        except OSError as error:
            LOGGER.warning("Skipping unreadable file %s: %s", path, error)
    return documents
