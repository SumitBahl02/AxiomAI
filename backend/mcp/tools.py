from typing import Any

from backend.app.models.retrieval import IndexStatus, RetrievalTrace
from backend.mcp.schemas import (
    AskKBInput,
    AskKBResponse,
    RetrievalTraceInput,
    SearchKBInput,
    SearchKBResponse,
    SearchResultItem,
)


def search_knowledge_base_impl(
    retriever: Any,
    query: str,
    top_k: int = 5,
) -> dict[str, Any]:
    """Validate inputs and execute Hybrid Retrieval (BM25 + Dense + RRF + CrossEncoder)."""
    validated = SearchKBInput(query=query.strip(), top_k=top_k)
    trace = retriever.retrieve_with_trace(query=validated.query, top_k=validated.top_k)
    items = [
        SearchResultItem(
            chunk_id=chunk.chunk_id,
            content=chunk.content,
            source=chunk.source,
            page=chunk.page,
            dense_rank=chunk.dense_rank,
            bm25_rank=chunk.bm25_rank,
            rrf_score=chunk.rrf_score,
            rerank_score=chunk.rerank_score,
            final_rank=chunk.final_rank,
        )
        for chunk in trace.final_chunks
    ]
    return SearchKBResponse(
        query=validated.query,
        reranker_active=trace.reranker_active,
        degraded_reason=trace.degraded_reason,
        results=items,
    ).model_dump()


def ask_knowledge_base_impl(
    adaptive_retriever: Any,
    question: str,
    top_k: int = 5,
) -> dict[str, Any]:
    """Validate question and run AdaptiveRetriever + AnswerGenerator."""
    validated = AskKBInput(question=question.strip(), top_k=top_k)
    result = adaptive_retriever.invoke_with_metadata(
        question=validated.question,
        top_k=validated.top_k,
    )
    return AskKBResponse(
        question=validated.question,
        answer=str(result["answer"]),
        strategy=str(result["strategy"]),
        sources=list(result.get("sources", [])),
        retrieved_chunk_ids=list(result.get("retrieved_chunk_ids", [])),
    ).model_dump()


def get_retrieval_trace_impl(
    retriever: Any,
    query: str,
    top_k: int = 5,
) -> dict[str, Any]:
    """Return full stage-by-stage retrieval trace (BM25, Dense, RRF, Reranker, timings)."""
    validated = RetrievalTraceInput(query=query.strip(), top_k=top_k)
    trace: RetrievalTrace = retriever.retrieve_with_trace(
        query=validated.query,
        top_k=validated.top_k,
    )
    return trace.model_dump()


def get_index_status_impl(retriever: Any) -> dict[str, Any]:
    """Return non-secret knowledge-base and retrieval configuration status."""
    status: IndexStatus = retriever.get_index_status()
    return status.model_dump()
