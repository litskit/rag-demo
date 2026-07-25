from fastapi.testclient import TestClient

from rag.api import create_app


def test_healthcheck_returns_ok() -> None:
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_query_returns_503_when_pipeline_is_not_configured() -> None:
    client = TestClient(create_app())

    response = client.post("/query", json={"question": "What is RAG?"})

    assert response.status_code == 503


def test_query_rejects_blank_question() -> None:
    app = create_app()
    app.dependency_overrides[app.state.get_pipeline_dependency] = lambda: object()
    client = TestClient(app)

    response = client.post("/query", json={"question": "   "})

    assert response.status_code == 422

