from typing import Any
from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    """Structured representation of a retrieved and scored document chunk."""

    chunk_id: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    source: str = ""
    page: int | str | None = None
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    final_rank: int | None = None


class RetrievalTimings(BaseModel):
    """Execution latencies (ms) for each stage of the retrieval pipeline."""

    bm25_ms: float = 0.0
    dense_ms: float = 0.0
    rrf_ms: float = 0.0
    rerank_ms: float = 0.0
    total_ms: float = 0.0


class RetrievalTrace(BaseModel):
    """Detailed trace returned by the hybrid retrieval pipeline."""

    query: str
    bm25_candidates: list[RetrievedChunk] = Field(default_factory=list)
    dense_candidates: list[RetrievedChunk] = Field(default_factory=list)
    fused_candidates: list[RetrievedChunk] = Field(default_factory=list)
    reranked_candidates: list[RetrievedChunk] = Field(default_factory=list)
    final_chunks: list[RetrievedChunk] = Field(default_factory=list)
    reranker_active: bool = False
    degraded_reason: str | None = None
    timings: RetrievalTimings = Field(default_factory=RetrievalTimings)


class IndexStatus(BaseModel):
    """Health and configuration snapshot of the shared knowledge-base index."""

    indexed_chunks: int = 0
    bm25_indexed_chunks: int = 0
    chroma_available: bool = False
    bm25_available: bool = False
    embedding_model: str
    cross_encoder_model: str
    rrf_k: int = 60
    bm25_top_k: int = 25
    dense_top_k: int = 25
    rerank_top_k: int = 5
