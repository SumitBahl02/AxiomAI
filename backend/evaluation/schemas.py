from typing import Literal
from pydantic import BaseModel, Field


class EvalSample(BaseModel):
    """Schema for a single retrieval/generation evaluation sample."""

    sample_id: str
    query: str
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    reference_answer: str
    reference_contexts: list[str] = Field(default_factory=list)
    category: str = "general"
    difficulty: Literal["easy", "medium", "hard"] = "medium"


class QueryRetrievalMetrics(BaseModel):
    """Per-query deterministic retrieval evaluation metrics."""

    sample_id: str
    query: str
    k: int
    precision_at_k: float
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    context_precision: float
    context_recall: float
    latency_ms: float = 0.0
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    relevant_chunk_ids: list[str] = Field(default_factory=list)


class StrategyBenchmarkResult(BaseModel):
    """Macro-averaged comparison metrics for a single retrieval strategy."""

    strategy: str
    k: int
    num_samples: int
    skipped_unlabeled: int = 0
    avg_precision_at_k: float
    avg_recall_at_k: float
    avg_mrr: float
    avg_ndcg_at_k: float
    avg_context_precision: float
    avg_context_recall: float
    avg_latency_ms: float
    reranker_active_count: int = 0


class LLMJudgeResult(BaseModel):
    """Structured output from LLM-as-a-Judge faithfulness & completeness grading."""

    addresses_question: bool
    claims_supported: bool
    missing_information: bool
    unsupported_claims_present: bool
    score: float = Field(ge=0.0, le=1.0)
    reasoning: str
