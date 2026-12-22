from langchain_core.documents import Document

from backend.app.retrieval.bm25_retriever import BM25Retriever, compute_chunk_id
from backend.app.retrieval.hybrid_retriever import HybridRetriever
from backend.app.retrieval.reranker import CrossEncoderReranker
from backend.app.retrieval.retriever import Retriever
from backend.app.retrieval.rrf import reciprocal_rank_fusion
from backend.app.retrieval.vector_store import VectorStore


class _KeywordEmbeddings:
    VOCAB = ("jee", "9042", "momentum", "torque", "bayes", "equilibrium", "chroma", "fallback")

    def _embed(self, text: str) -> list[float]:
        lower = text.lower()
        vec = [1.0 if token in lower else 0.0 for token in self.VOCAB]
        if sum(vec) == 0.0:
            vec[0] = 0.01
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class _FakeCrossEncoder:
    def __init__(self, preferred_substring: str):
        self.preferred_substring = preferred_substring

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [
            10.0 if self.preferred_substring in doc else 1.0
            for _, doc in pairs
        ]


def test_bm25_persistence_and_deduplication(tmp_path):
    index_file = tmp_path / "bm25.pkl"
    bm25 = BM25Retriever(index_path=index_file)

    docs = [
        Document(page_content="Exact policy token JEE-ADV-9042 controls seat freeze.", metadata={"source": "a.pdf", "page": 1}),
        Document(page_content="Angular momentum is conserved when external torque is zero.", metadata={"source": "b.pdf", "page": 2}),
    ]
    added_first = bm25.add_documents(docs)
    added_dup = bm25.add_documents(docs)

    assert added_first == 2
    assert added_dup == 0
    assert index_file.is_file()

    reloaded = BM25Retriever(index_path=index_file)
    assert reloaded.count == 2

    hits = reloaded.retrieve("JEE-ADV-9042", top_k=5)
    assert len(hits) == 1
    assert "JEE-ADV-9042" in hits[0][0].page_content


def test_reciprocal_rank_fusion_combines_ranks_and_deduplicates():
    doc_a = Document(page_content="Alpha passage", metadata={"chunk_id": "id_a", "source": "s1", "page": 1})
    doc_b = Document(page_content="Beta passage", metadata={"chunk_id": "id_b", "source": "s2", "page": 2})
    doc_c = Document(page_content="Gamma passage", metadata={"chunk_id": "id_c", "source": "s3", "page": 3})

    dense = [(doc_a, 0.2), (doc_b, 0.4)]
    bm25 = [(doc_b, 9.5), (doc_c, 4.1)]

    fused = reciprocal_rank_fusion(dense, bm25, rrf_k=60)
    assert [c.chunk_id for c in fused] == ["id_b", "id_a", "id_c"]
    assert fused[0].dense_rank == 2
    assert fused[0].bm25_rank == 1
    assert fused[0].rrf_score > fused[1].rrf_score


def test_cross_encoder_reranker_and_graceful_fallback():
    doc_1 = Document(page_content="General physics notes", metadata={"chunk_id": "c1", "source": "s1", "page": 1})
    doc_2 = Document(page_content="Detailed Bayes posterior derivation", metadata={"chunk_id": "c2", "source": "s2", "page": 2})
    fused = reciprocal_rank_fusion([(doc_1, 0.1), (doc_2, 0.3)], [(doc_1, 5.0)], rrf_k=60)

    reranker = CrossEncoderReranker(enabled=True, model=_FakeCrossEncoder("Bayes posterior"))
    reranked, active, reason = reranker.rerank("Bayes posterior", fused, top_k=2)

    assert active is True
    assert reason is None
    assert reranked[0].chunk_id == "c2"
    assert reranked[0].rerank_score == 10.0

    # Disabled reranker falls back cleanly to RRF order
    disabled = CrossEncoderReranker(enabled=False)
    fallback, active_fb, reason_fb = disabled.rerank("Bayes posterior", fused, top_k=2)
    assert active_fb is False
    assert reason_fb is not None
    assert fallback[0].chunk_id == "c1"


def test_shared_index_sync_and_hybrid_trace(tmp_path):
    store = VectorStore(
        persist_directory=str(tmp_path / "chroma"),
        collection_name="hybrid_test",
        embeddings=_KeywordEmbeddings(),
    )
    bm25 = BM25Retriever(index_path=tmp_path / "bm25.pkl")
    retriever = Retriever(
        vector_store=store,
        bm25_retriever=bm25,
        reranker=CrossEncoderReranker(enabled=False),
    )

    docs = [
        Document(page_content="Code JEE-ADV-9042 seat allocation freeze", metadata={"source": "policy.pdf", "page": 1}),
        Document(page_content="Bayes theorem posterior update", metadata={"source": "math.pdf", "page": 4}),
    ]
    for d in docs:
        d.metadata["chunk_id"] = compute_chunk_id(d)

    retriever.add_documents(docs)
    assert store.count() == 2
    assert bm25.count == 2

    # Simulate restart with empty BM25: auto-syncs from ChromaDB
    fresh_bm25 = BM25Retriever(index_path=tmp_path / "missing_bm25.pkl")
    restarted = Retriever(
        vector_store=store,
        bm25_retriever=fresh_bm25,
        reranker=CrossEncoderReranker(enabled=False),
    )
    assert restarted.bm25_retriever.count == 2

    trace = restarted.retrieve_with_trace("JEE-ADV-9042", top_k=2)
    assert trace.final_chunks
    assert "9042" in trace.final_chunks[0].content
    status = restarted.get_index_status()
    assert status.indexed_chunks == 2
    assert status.bm25_indexed_chunks == 2
