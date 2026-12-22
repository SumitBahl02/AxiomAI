import time

from langchain_core.documents import Document

from backend.app.config import settings
from backend.app.models.retrieval import (
    RetrievalTimings,
    RetrievalTrace,
    RetrievedChunk,
)
from backend.app.retrieval.bm25_retriever import BM25Retriever, compute_chunk_id
from backend.app.retrieval.reranker import CrossEncoderReranker
from backend.app.retrieval.rrf import reciprocal_rank_fusion
from backend.app.retrieval.vector_store import VectorStore


def _to_chunk(doc: Document, *, dense_score: float | None = None, dense_rank: int | None = None,
              bm25_score: float | None = None, bm25_rank: int | None = None) -> RetrievedChunk:
    meta = dict(doc.metadata or {})
    chunk_id = str(meta.get("chunk_id") or compute_chunk_id(doc))
    meta["chunk_id"] = chunk_id
    return RetrievedChunk(
        chunk_id=chunk_id,
        content=doc.page_content,
        metadata=meta,
        source=str(meta.get("source", "")),
        page=meta.get("page"),
        dense_score=dense_score,
        dense_rank=dense_rank,
        bm25_score=bm25_score,
        bm25_rank=bm25_rank,
    )


class HybridRetriever:
    """
    Two-stage Hybrid RAG retrieval pipeline:
        Query -> (BM25 + BGE Dense Retrieval) -> Reciprocal Rank Fusion -> CrossEncoder Reranking
    """

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_retriever: BM25Retriever,
        reranker: CrossEncoderReranker | None = None,
        bm25_top_k: int | None = None,
        dense_top_k: int | None = None,
        rrf_k: int | None = None,
    ):
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.reranker = reranker or CrossEncoderReranker()
        self.bm25_top_k = bm25_top_k or settings.bm25_top_k
        self.dense_top_k = dense_top_k or settings.dense_top_k
        self.rrf_k = settings.rrf_k if rrf_k is None else rrf_k

    def retrieve_with_trace(
        self,
        query: str,
        top_k: int | None = None,
        use_bm25: bool = True,
        use_dense: bool = True,
        use_reranker: bool = True,
    ) -> RetrievalTrace:
        final_top_k = top_k or settings.rerank_top_k
        t_start = time.perf_counter()

        bm25_raw: list[tuple[Document, float]] = []
        dense_raw: list[tuple[Document, float]] = []

        t0 = time.perf_counter()
        if use_bm25:
            bm25_raw = self.bm25_retriever.retrieve(query=query, top_k=self.bm25_top_k)
        bm25_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        if use_dense:
            dense_raw = self.vector_store.similarity_search_with_score(
                query=query,
                top_k=self.dense_top_k,
            )
        dense_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        fused = reciprocal_rank_fusion(
            dense_results=dense_raw,
            bm25_results=bm25_raw,
            rrf_k=self.rrf_k,
        )
        rrf_ms = (time.perf_counter() - t2) * 1000.0

        t3 = time.perf_counter()
        if use_reranker and fused:
            reranked, reranker_active, degraded_reason = self.reranker.rerank(
                query=query,
                candidates=fused,
                top_k=final_top_k,
            )
        else:
            reranked = [c.model_copy() for c in fused[:final_top_k]]
            for idx, chunk in enumerate(reranked, start=1):
                chunk.final_rank = idx
            reranker_active = False
            degraded_reason = None if not use_reranker else None
        rerank_ms = (time.perf_counter() - t3) * 1000.0

        total_ms = (time.perf_counter() - t_start) * 1000.0

        bm25_candidates = [
            _to_chunk(doc, bm25_score=float(score), bm25_rank=rank)
            for rank, (doc, score) in enumerate(bm25_raw, start=1)
        ]
        dense_candidates = [
            _to_chunk(doc, dense_score=float(dist), dense_rank=rank)
            for rank, (doc, dist) in enumerate(dense_raw, start=1)
        ]

        return RetrievalTrace(
            query=query,
            bm25_candidates=bm25_candidates,
            dense_candidates=dense_candidates,
            fused_candidates=fused,
            reranked_candidates=reranked,
            final_chunks=reranked,
            reranker_active=reranker_active,
            degraded_reason=degraded_reason,
            timings=RetrievalTimings(
                bm25_ms=round(bm25_ms, 3),
                dense_ms=round(dense_ms, 3),
                rrf_ms=round(rrf_ms, 3),
                rerank_ms=round(rerank_ms, 3),
                total_ms=round(total_ms, 3),
            ),
        )
