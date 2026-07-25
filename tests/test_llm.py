from dataclasses import dataclass

from rag.documents import RetrievedChunk
from rag.llm import LLMService, NO_CONTEXT_FALLBACK
from rag.prompts import build_user_prompt, extract_citations


@dataclass
class FakeLLMProvider:
    response_text: str
    calls: int = 0

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        assert "Question:" in user_prompt
        assert "Context:" in user_prompt
        return self.response_text


def _chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="guide.md#chunk-0",
            source_id="guide.md",
            content="RAG combines retrieval with generation.",
            score=0.9,
            metadata={"source_path": "guide.md"},
        ),
        RetrievedChunk(
            chunk_id="notes.txt#chunk-0",
            source_id="notes.txt",
            content="Embeddings map text to vectors.",
            score=0.8,
            metadata={"source_path": "notes.txt"},
        ),
    ]


def test_build_user_prompt_includes_query_and_context() -> None:
    prompt = build_user_prompt(query="What is RAG?", chunks=_chunks())

    assert "What is RAG?" in prompt
    assert "guide.md" in prompt
    assert "notes.txt" in prompt
    assert "<chunk" in prompt


def test_extract_citations_returns_unique_source_paths() -> None:
    citations = extract_citations(_chunks() + [_chunks()[0]])

    assert citations == ["guide.md", "notes.txt"]


def test_answer_uses_context_and_returns_citations() -> None:
    provider = FakeLLMProvider(response_text="RAG uses retrieval before generation.")

    answer = LLMService(provider=provider).answer("What is RAG?", _chunks())

    assert answer.answer == "RAG uses retrieval before generation."
    assert answer.citations == ["guide.md", "notes.txt"]
    assert answer.used_context is True
    assert provider.calls == 1


def test_answer_returns_fallback_without_context() -> None:
    provider = FakeLLMProvider(response_text="unused")

    answer = LLMService(provider=provider).answer("What is RAG?", [])

    assert answer.answer == NO_CONTEXT_FALLBACK
    assert answer.citations == []
    assert answer.used_context is False
    assert provider.calls == 0


def test_build_user_prompt_limits_context_size() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id="guide.md#chunk-0",
            source_id="guide.md",
            content="x" * 500,
            score=0.9,
            metadata={"source_path": "guide.md"},
        ),
        RetrievedChunk(
            chunk_id="notes.txt#chunk-0",
            source_id="notes.txt",
            content="y" * 500,
            score=0.8,
            metadata={"source_path": "notes.txt"},
        ),
    ]

    prompt = build_user_prompt(
        query="What is RAG?",
        chunks=chunks,
        max_context_chars=350,
        max_chunk_chars=200,
    )

    assert prompt.count("<chunk") == 1
    assert len(prompt) < 1000
