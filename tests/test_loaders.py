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
    assert document.metadata["content_sha1"]
    assert document.content.startswith("# Overview")


def test_load_documents_skips_unsupported_files() -> None:
    root = Path("tests/fixtures/docs")

    documents = load_documents(root)

    assert [document.source_id for document in documents] == ["guide.md", "notes.txt"]


def test_load_document_normalizes_newlines_and_blank_runs(tmp_path: Path) -> None:
    file_path = tmp_path / "messy.txt"
    file_path.write_text("first\r\n\r\n\r\nsecond   \rthird\n\n", encoding="utf-8")

    document = load_document(file_path, root=tmp_path)

    assert document.content == "first\n\nsecond\nthird"
