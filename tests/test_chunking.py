from pathlib import Path

from rag.chunking import ChunkingConfig, chunk_document, chunk_documents
from rag.documents import SourceDocument


def test_chunk_document_produces_stable_chunk_ids_and_metadata() -> None:
    document = SourceDocument(
        source_id="guide.md",
        path=None,
        content=("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda " * 8).strip(),
        metadata={"source_path": "guide.md", "extension": ".md"},
    )

    chunks = chunk_document(document, config=ChunkingConfig(chunk_size=80, chunk_overlap=10))

    assert len(chunks) > 1
    assert chunks[0].chunk_id == "guide.md#chunk-0"
    assert chunks[1].chunk_id == "guide.md#chunk-1"
    assert chunks[0].metadata["chunk_index"] == "0"
    assert chunks[0].metadata["chunk_count"] == str(len(chunks))
    assert chunks[0].metadata["chunk_sha1"]


def test_chunk_document_respects_short_content() -> None:
    document = SourceDocument(
        source_id="notes.txt",
        path=None,
        content="short document",
        metadata={"source_path": "notes.txt", "extension": ".txt"},
    )

    chunks = chunk_document(document, config=ChunkingConfig(chunk_size=80, chunk_overlap=10))

    assert len(chunks) == 1
    assert chunks[0].content == "short document"


def test_chunk_documents_flattens_all_source_documents() -> None:
    documents = [
        SourceDocument(
            source_id="a.md",
            path=None,
            content="one two three four five six seven eight nine ten " * 3,
            metadata={"source_path": "a.md", "extension": ".md"},
        ),
        SourceDocument(
            source_id="b.txt",
            path=None,
            content="small",
            metadata={"source_path": "b.txt", "extension": ".txt"},
        ),
    ]

    chunks = chunk_documents(documents, config=ChunkingConfig(chunk_size=30, chunk_overlap=5))

    assert chunks[0].source_id == "a.md"
    assert chunks[-1].source_id == "b.txt"


def test_chunk_document_carries_heading_context_into_following_blocks() -> None:
    document = SourceDocument(
        source_id="guide.md",
        path=Path("guide.md"),
        content="# Retrieval\n\nRetrieval finds relevant chunks.\n\nRanking decides which chunks are best.",
        metadata={"source_path": "guide.md", "extension": ".md"},
    )

    chunks = chunk_document(document, config=ChunkingConfig(chunk_size=70, chunk_overlap=0))

    assert len(chunks) >= 2
    assert chunks[0].metadata["section_heading"] == "Retrieval"
    assert chunks[1].content.startswith("Retrieval")
