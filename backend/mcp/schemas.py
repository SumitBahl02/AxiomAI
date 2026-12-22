from typing import Any
from pydantic import BaseModel, Field


class SearchKBInput(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)


class AskKBInput(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)


class RetrievalTraceInput(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)


class SearchResultItem(BaseModel):
    chunk_id: str
    content: str
    source: str = ""
    page: int | str | None = None
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    final_rank: int | None = None


class SearchKBResponse(BaseModel):
    query: str
    reranker_active: bool
    degraded_reason: str | None = None
    results: list[SearchResultItem] = Field(default_factory=list)


class AskKBResponse(BaseModel):
    question: str
    answer: str
    strategy: str
    sources: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
