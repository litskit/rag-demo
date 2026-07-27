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


def test_query_503_does_not_expose_internal_error_details() -> None:
    client = TestClient(create_app())

    response = client.post("/query", json={"question": "What is RAG?"})

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "OPENAI_API_KEY" not in detail
    assert "openai" not in detail.lower()
    assert "traceback" not in detail.lower()

