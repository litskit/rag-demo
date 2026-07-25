"""API request and response models."""

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    path: str = Field(..., description="Filesystem path containing supported source documents")


class IngestResponse(BaseModel):
    document_count: int
    chunk_count: int


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)


class QueryResponse(BaseModel):
    answer: str
    citations: list[str]
    used_context: bool
