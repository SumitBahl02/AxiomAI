from typing import Any

from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

from backend.app.config import settings
from backend.app.retrieval.bm25_retriever import compute_chunk_id


class VectorStore:
    """
    Wrapper around ChromaDB using BGE dense embeddings.

    Responsible for:
    1. Generating embeddings
    2. Storing documents with deterministic chunk_ids
    3. Retrieving dense semantic candidates
    """

    def __init__(
        self,
        persist_directory: str | None = None,
        collection_name: str = "adaptive_rag",
        embedding_model: str | None = None,
        embeddings: Any | None = None,
        vector_db: Any | None = None,
    ):
        self.embedding_model = embedding_model or settings.embedding_model
        self.persist_directory = persist_directory or settings.chroma_path
        self.collection_name = collection_name

        if vector_db is not None:
            self.embeddings = embeddings
            self.vector_db = vector_db
        else:
            self.embeddings = embeddings or HuggingFaceEmbeddings(
                model_name=self.embedding_model
            )
            self.vector_db = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.persist_directory,
            )

    def add_documents(self, documents: list[Document]) -> list[str]:
        """Normalize metadata with stable chunk_id and upsert into ChromaDB."""
        normalized: list[Document] = []
        ids: list[str] = []
        seen: set[str] = set()

        for doc in documents:
            if not doc.page_content or not doc.page_content.strip():
                continue
            meta = dict(doc.metadata or {})
            chunk_id = str(meta.get("chunk_id") or compute_chunk_id(doc))
            meta["chunk_id"] = chunk_id
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            normalized.append(Document(page_content=doc.page_content, metadata=meta))
            ids.append(chunk_id)

        if not normalized:
            return []

        self.vector_db.add_documents(normalized, ids=ids)
        return ids

    def similarity_search(self, query: str, top_k: int = 5) -> list[Document]:
        if self.count() == 0:
            return []
        return self.vector_db.similarity_search(query, k=top_k)

    def similarity_search_with_score(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[tuple[Document, float]]:
        if self.count() == 0:
            return []
        return self.vector_db.similarity_search_with_score(query, k=top_k)

    def get_all_documents(self) -> list[Document]:
        """Return all stored documents from ChromaDB for BM25 index synchronization."""
        if self.count() == 0:
            return []
        data = self.vector_db.get(include=["documents", "metadatas"])
        raw_docs = data.get("documents") or []
        raw_metas = data.get("metadatas") or [{} for _ in raw_docs]
        raw_ids = data.get("ids") or [None for _ in raw_docs]

        docs: list[Document] = []
        for doc_id, content, meta in zip(raw_ids, raw_docs, raw_metas):
            if not content:
                continue
            cleaned_meta = dict(meta or {})
            if doc_id and "chunk_id" not in cleaned_meta:
                cleaned_meta["chunk_id"] = str(doc_id)
            docs.append(Document(page_content=content, metadata=cleaned_meta))
        return docs

    def count(self) -> int:
        return int(self.vector_db._collection.count())
