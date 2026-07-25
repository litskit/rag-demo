from pathlib import Path

from rag.loaders import discover_source_files, load_document, load_documents


def test_discover_source_files_returns_supported_files_in_order() -> None:
    root = Path("tests/fixtures/docs")

    files = discover_source_files(root)

    assert [path.name for path in files] == ["guide.md", "notes.txt"]


def test_load_document_preserves_relative_metadata() -> None:
    root = Path("tests/fixtures/docs")
    document = load_document(root / "guide.md", root=root)

    assert document.source_id == "guide.md"
    assert document.metadata["source_path"] == "guide.md"
    assert document.metadata["extension"] == ".md"
    assert document.content.startswith("# Overview")


def test_load_documents_skips_unsupported_files() -> None:
    root = Path("tests/fixtures/docs")

    documents = load_documents(root)

    assert [document.source_id for document in documents] == ["guide.md", "notes.txt"]
