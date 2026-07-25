"""API request and response models."""

from pydantic import BaseModel, Field, field_validator


class IngestRequest(BaseModel):
    path: str = Field(..., description="Filesystem path containing supported source documents")


class IngestResponse(BaseModel):
    document_count: int
    chunk_count: int


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        normalized = " ".join(value.split())
        if not normalized:
            raise ValueError("question must not be empty")
        return normalized


class QueryResponse(BaseModel):
    answer: str
    citations: list[str]
    used_context: bool
