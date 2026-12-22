from langchain_core.documents import Document

from backend.app.models.retrieval import RetrievedChunk
from backend.app.retrieval.bm25_retriever import compute_chunk_id


def reciprocal_rank_fusion(
    dense_results: list[tuple[Document, float]],
    bm25_results: list[tuple[Document, float]],
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """
    Combine dense and lexical retrieval rankings using Reciprocal Rank Fusion:
        RRF(d) = sum(1 / (rrf_k + rank(d)))
    Operates strictly on 1-based ordinal rankings rather than raw scores.
    """
    if rrf_k < 0:
        raise ValueError("rrf_k must be non-negative.")

    merged: dict[str, RetrievedChunk] = {}

    def _get_or_init_chunk(doc: Document) -> RetrievedChunk:
        meta = dict(doc.metadata or {})
        chunk_id = str(meta.get("chunk_id") or compute_chunk_id(doc))
        meta["chunk_id"] = chunk_id
        if chunk_id not in merged:
            merged[chunk_id] = RetrievedChunk(
                chunk_id=chunk_id,
                content=doc.page_content,
                metadata=meta,
                source=str(meta.get("source", "")),
                page=meta.get("page"),
            )
        return merged[chunk_id]

    for rank, (doc, distance) in enumerate(dense_results, start=1):
        chunk = _get_or_init_chunk(doc)
        chunk.dense_rank = rank
        chunk.dense_score = float(distance)
        chunk.rrf_score += 1.0 / (rrf_k + rank)

    for rank, (doc, bm25_score) in enumerate(bm25_results, start=1):
        chunk = _get_or_init_chunk(doc)
        chunk.bm25_rank = rank
        chunk.bm25_score = float(bm25_score)
        chunk.rrf_score += 1.0 / (rrf_k + rank)

    fused = sorted(
        merged.values(),
        key=lambda c: (-c.rrf_score, c.chunk_id),
    )
    for idx, chunk in enumerate(fused, start=1):
        chunk.final_rank = idx
    return fused
