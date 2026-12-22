from langchain_core.documents import Document

from backend.app.config import settings
from backend.app.models.retrieval import IndexStatus, RetrievalTrace
from backend.app.retrieval.bm25_retriever import BM25Retriever
from backend.app.retrieval.decomposer import QuestionDecomposer
from backend.app.retrieval.hybrid_retriever import HybridRetriever
from backend.app.retrieval.reranker import CrossEncoderReranker
from backend.app.retrieval.vector_store import VectorStore


class Retriever:
    """Unified retrieval facade combining ChromaDB dense search, BM25, RRF, and reranking."""

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_retriever: BM25Retriever | None = None,
        reranker: CrossEncoderReranker | None = None,
        decomposer: QuestionDecomposer | None = None,
    ):
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever or BM25Retriever()
        self.reranker = reranker or CrossEncoderReranker()
        self.hybrid_retriever = HybridRetriever(
            vector_store=self.vector_store,
            bm25_retriever=self.bm25_retriever,
            reranker=self.reranker,
        )
        self._decomposer = decomposer

        # Rebuild BM25 automatically from existing ChromaDB corpus on startup if out of sync
        if self.bm25_retriever.count == 0 and self.vector_store.count() > 0:
            self.sync_bm25_from_vector_store()

    @property
    def decomposer(self) -> QuestionDecomposer:
        if self._decomposer is None:
            self._decomposer = QuestionDecomposer()
        return self._decomposer

    def add_documents(self, documents: list[Document]) -> int:
        """Index shared chunks into both ChromaDB and BM25."""
        if not documents:
            return 0
        self.vector_store.add_documents(documents)
        return self.bm25_retriever.add_documents(documents, persist=True)

    def sync_bm25_from_vector_store(self) -> int:
        """Rebuild the BM25 index from all documents currently stored in ChromaDB."""
        docs = self.vector_store.get_all_documents()
        return self.bm25_retriever.rebuild(docs, persist=True)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[Document]:
        """Backward-compatible retrieval returning ranked LangChain Documents."""
        trace = self.hybrid_retriever.retrieve_with_trace(query=query, top_k=top_k)
        return [
            Document(
                page_content=chunk.content,
                metadata={
                    **chunk.metadata,
                    "chunk_id": chunk.chunk_id,
                    "rrf_score": chunk.rrf_score,
                    "rerank_score": chunk.rerank_score,
                    "final_rank": chunk.final_rank,
                },
            )
            for chunk in trace.final_chunks
        ]

    def retrieve_with_trace(
        self,
        query: str,
        top_k: int = 5,
        use_bm25: bool = True,
        use_dense: bool = True,
        use_reranker: bool = True,
    ) -> RetrievalTrace:
        return self.hybrid_retriever.retrieve_with_trace(
            query=query,
            top_k=top_k,
            use_bm25=use_bm25,
            use_dense=use_dense,
            use_reranker=use_reranker,
        )

    def retrieve_with_score(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[tuple[Document, float]]:
        return self.vector_store.similarity_search_with_score(
            query=query,
            top_k=top_k,
        )

    def retrieve_decomposed(
        self,
        query: str,
        top_k: int = 5,
    ) -> dict[str, list[Document]]:
        sub_questions = self.decomposer.decompose(query)
        return {question: self.retrieve(question, top_k) for question in sub_questions}

    def get_index_status(self) -> IndexStatus:
        chroma_count = self.vector_store.count()
        bm25_count = self.bm25_retriever.count
        return IndexStatus(
            indexed_chunks=chroma_count,
            bm25_indexed_chunks=bm25_count,
            chroma_available=chroma_count > 0,
            bm25_available=bm25_count > 0,
            embedding_model=self.vector_store.embedding_model,
            cross_encoder_model=self.reranker.model_name,
            rrf_k=settings.rrf_k,
            bm25_top_k=settings.bm25_top_k,
            dense_top_k=settings.dense_top_k,
            rerank_top_k=settings.rerank_top_k,
        )
