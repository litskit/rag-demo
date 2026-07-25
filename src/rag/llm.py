"""LLM generation for RAG answers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from openai import OpenAI

from .config import Settings, get_settings
from .documents import GeneratedAnswer, RetrievedChunk
from .prompts import SYSTEM_PROMPT, build_user_prompt, extract_citations

NO_CONTEXT_FALLBACK = (
    "I could not find enough relevant information in the indexed documents to answer that question reliably."
)


class LLMProvider(Protocol):
    """Provider contract for text generation."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Return a generated answer."""


@dataclass
class OpenAILLMProvider:
    """OpenAI-compatible chat completion provider."""

    api_key: str
    model: str

    def __post_init__(self) -> None:
        self._client = OpenAI(api_key=self.api_key)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content or ""


@dataclass
class LLMService:
    """Application-facing generation service."""

    provider: LLMProvider
    max_context_chars: int = 4000
    max_chunk_chars: int = 1200

    def answer(self, query: str, chunks: list[RetrievedChunk]) -> GeneratedAnswer:
        normalized_query = " ".join(query.split())
        if not normalized_query or not chunks:
            return GeneratedAnswer(answer=NO_CONTEXT_FALLBACK, citations=[], used_context=False)

        answer = self.provider.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=build_user_prompt(
                query=normalized_query,
                chunks=chunks,
                max_context_chars=self.max_context_chars,
                max_chunk_chars=self.max_chunk_chars,
            ),
        )
        return GeneratedAnswer(
            answer=answer.strip(),
            citations=extract_citations(chunks),
            used_context=True,
        )


def build_llm_service(
    settings: Settings | None = None,
    provider: LLMProvider | None = None,
) -> LLMService:
    if provider is not None:
        return LLMService(provider=provider)

    resolved_settings = settings or get_settings()
    if resolved_settings.llm_provider != "openai":
        raise ValueError(f"unsupported llm provider: {resolved_settings.llm_provider}")
    if not resolved_settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is required for the OpenAI LLM provider")

    return LLMService(
        provider=OpenAILLMProvider(
            api_key=resolved_settings.openai_api_key,
            model=resolved_settings.llm_model,
        ),
        max_context_chars=resolved_settings.prompt_max_context_chars,
        max_chunk_chars=resolved_settings.prompt_max_chunk_chars,
    )
