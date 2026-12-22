import math
from typing import Iterable

from backend.evaluation.schemas import (
    EvalSample,
    QueryRetrievalMetrics,
    StrategyBenchmarkResult,
)


def _dedupe_preserve_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0 or not relevant_ids:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for cid in top_k if cid in relevant_ids)
    return hits / len(top_k)


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0 or not relevant_ids:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    hits = sum(1 for cid in top_k if cid in relevant_ids)
    return hits / len(relevant_ids)


def mean_reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    if not relevant_ids:
        return 0.0
    for rank, cid in enumerate(_dedupe_preserve_order(retrieved_ids), start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0 or not relevant_ids:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, cid in enumerate(top_k, start=1)
        if cid in relevant_ids
    )
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def context_precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Average precision over top-k retrieved chunks (ranking-weighted context precision)."""
    if k <= 0 or not relevant_ids:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    hits = 0
    precisions: list[float] = []
    for rank, cid in enumerate(top_k, start=1):
        if cid in relevant_ids:
            hits += 1
            precisions.append(hits / rank)
    if not precisions:
        return 0.0
    return sum(precisions) / min(len(relevant_ids), k)


def evaluate_query_retrieval(
    sample: EvalSample,
    retrieved_ids: list[str],
    k: int = 5,
    latency_ms: float = 0.0,
) -> QueryRetrievalMetrics | None:
    """
    Compute deterministic retrieval metrics for one sample.
    Returns None when relevant_chunk_ids is empty so unlabeled queries are never
    silently counted as successful.
    """
    relevant_set = set(sample.relevant_chunk_ids)
    if not relevant_set:
        return None

    return QueryRetrievalMetrics(
        sample_id=sample.sample_id,
        query=sample.query,
        k=k,
        precision_at_k=round(precision_at_k(retrieved_ids, relevant_set, k), 4),
        recall_at_k=round(recall_at_k(retrieved_ids, relevant_set, k), 4),
        mrr=round(mean_reciprocal_rank(retrieved_ids, relevant_set), 4),
        ndcg_at_k=round(ndcg_at_k(retrieved_ids, relevant_set, k), 4),
        context_precision=round(context_precision_at_k(retrieved_ids, relevant_set, k), 4),
        context_recall=round(recall_at_k(retrieved_ids, relevant_set, k), 4),
        latency_ms=round(latency_ms, 3),
        retrieved_chunk_ids=_dedupe_preserve_order(retrieved_ids)[:k],
        relevant_chunk_ids=sample.relevant_chunk_ids,
    )


def summarize_strategy_metrics(
    strategy: str,
    k: int,
    per_query: list[QueryRetrievalMetrics],
    skipped_unlabeled: int = 0,
    reranker_active_count: int = 0,
) -> StrategyBenchmarkResult:
    n = len(per_query)
    if n == 0:
        return StrategyBenchmarkResult(
            strategy=strategy,
            k=k,
            num_samples=0,
            skipped_unlabeled=skipped_unlabeled,
            avg_precision_at_k=0.0,
            avg_recall_at_k=0.0,
            avg_mrr=0.0,
            avg_ndcg_at_k=0.0,
            avg_context_precision=0.0,
            avg_context_recall=0.0,
            avg_latency_ms=0.0,
            reranker_active_count=reranker_active_count,
        )

    return StrategyBenchmarkResult(
        strategy=strategy,
        k=k,
        num_samples=n,
        skipped_unlabeled=skipped_unlabeled,
        avg_precision_at_k=round(sum(r.precision_at_k for r in per_query) / n, 4),
        avg_recall_at_k=round(sum(r.recall_at_k for r in per_query) / n, 4),
        avg_mrr=round(sum(r.mrr for r in per_query) / n, 4),
        avg_ndcg_at_k=round(sum(r.ndcg_at_k for r in per_query) / n, 4),
        avg_context_precision=round(sum(r.context_precision for r in per_query) / n, 4),
        avg_context_recall=round(sum(r.context_recall for r in per_query) / n, 4),
        avg_latency_ms=round(sum(r.latency_ms for r in per_query) / n, 3),
        reranker_active_count=reranker_active_count,
    )
