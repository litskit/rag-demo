from dataclasses import dataclass
from pathlib import Path

from fastapi.testclient import TestClient

from rag.api import create_app
from rag.documents import GeneratedAnswer
from rag.pipeline import IngestionResult


@dataclass
class FakePipeline:
    def ingest_path(self, root: Path) -> IngestionResult:
        assert root == Path("tests/fixtures/docs")
        return IngestionResult(document_count=2, chunk_count=4)

    def answer(self, query: str) -> GeneratedAnswer:
        assert query == "What is RAG?"
        return GeneratedAnswer(
            answer="RAG combines retrieval and generation.",
            citations=["guide.md"],
            used_context=True,
        )


def test_ingest_endpoint_uses_pipeline_dependency_override() -> None:
    app = create_app()
    app.dependency_overrides[app.state.get_pipeline_dependency] = lambda: FakePipeline()
    client = TestClient(app)

    response = client.post("/ingest", json={"path": "tests/fixtures/docs"})

    assert response.status_code == 200
    assert response.json() == {"document_count": 2, "chunk_count": 4}


def test_query_endpoint_uses_pipeline_dependency_override() -> None:
    app = create_app()
    app.dependency_overrides[app.state.get_pipeline_dependency] = lambda: FakePipeline()
    client = TestClient(app)

    response = client.post("/query", json={"question": "What is RAG?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "RAG combines retrieval and generation.",
        "citations": ["guide.md"],
        "used_context": True,
    }
