import hashlib
import pickle
import re
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from backend.app.config import settings

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Normalize and tokenize text consistently for BM25 indexing and querying."""
    if not text:
        return []
    return _TOKEN_PATTERN.findall(text.lower())


def compute_chunk_id(doc: Document) -> str:
    """Return existing stable chunk_id or derive a deterministic SHA-1 ID."""
    existing = doc.metadata.get("chunk_id") if doc.metadata else None
    if existing:
        return str(existing)
    source = str((doc.metadata or {}).get("source", ""))
    page = str((doc.metadata or {}).get("page", ""))
    payload = f"{source}|{page}|{doc.page_content}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:16]


class BM25Retriever:
    """Lexical retriever backed by BM25Okapi over the shared document chunks."""

    def __init__(self, index_path: str | Path | None = None):
        self.index_path = Path(index_path) if index_path is not None else Path(settings.bm25_index_path)
        self._documents: list[Document] = []
        self._doc_ids: list[str] = []
        self._id_set: set[str] = set()
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        self.load()

    @property
    def count(self) -> int:
        return len(self._documents)

    def _rebuild_index(self) -> None:
        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus)
        else:
            self._bm25 = None

    def add_documents(self, documents: Iterable[Document], persist: bool = True) -> int:
        """Add new document chunks (deduplicating by stable chunk_id) and rebuild BM25."""
        added = 0
        for doc in documents:
            if not doc.page_content or not doc.page_content.strip():
                continue
            meta = dict(doc.metadata or {})
            chunk_id = meta.get("chunk_id") or compute_chunk_id(doc)
            chunk_id = str(chunk_id)
            meta["chunk_id"] = chunk_id

            if chunk_id in self._id_set:
                continue

            normalized_doc = Document(page_content=doc.page_content, metadata=meta)
            self._documents.append(normalized_doc)
            self._doc_ids.append(chunk_id)
            self._id_set.add(chunk_id)
            self._tokenized_corpus.append(tokenize(doc.page_content))
            added += 1

        if added > 0:
            self._rebuild_index()
            if persist:
                self.save()
        return added

    def rebuild(self, documents: Iterable[Document], persist: bool = True) -> int:
        """Replace the entire BM25 index from a collection of shared chunks."""
        self._documents = []
        self._doc_ids = []
        self._id_set = set()
        self._tokenized_corpus = []
        self._bm25 = None
        count = self.add_documents(documents, persist=persist)
        if count == 0 and persist:
            self.save()
        return count

    def retrieve(self, query: str, top_k: int = 25) -> list[tuple[Document, float]]:
        """Retrieve top_k lexical matches sorted by descending BM25 score."""
        if not self._bm25 or not self._documents or top_k <= 0:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        query_token_set = set(query_tokens)

        scores = self._bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda idx: (-float(scores[idx]), self._doc_ids[idx]),
        )

        results: list[tuple[Document, float]] = []
        for idx in ranked_indices:
            if not (query_token_set & set(self._tokenized_corpus[idx])):
                continue
            results.append((self._documents[idx], float(scores[idx])))
            if len(results) >= top_k:
                break
        return results

    def save(self) -> None:
        """Persist BM25 corpus and metadata to disk."""
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "documents": [
                {"page_content": d.page_content, "metadata": dict(d.metadata or {})}
                for d in self._documents
            ],
            "doc_ids": self._doc_ids,
        }
        with open(self.index_path, "wb") as f:
            pickle.dump(payload, f)

    def load(self) -> bool:
        """Load persisted BM25 corpus from disk if present."""
        if not self.index_path.is_file():
            return False
        try:
            with open(self.index_path, "rb") as f:
                payload = pickle.load(f)
            docs = [
                Document(page_content=item["page_content"], metadata=item.get("metadata", {}))
                for item in payload.get("documents", [])
            ]
            self._documents = []
            self._doc_ids = []
            self._id_set = set()
            self._tokenized_corpus = []
            self.add_documents(docs, persist=False)
            return True
        except Exception:
            self._documents = []
            self._doc_ids = []
            self._id_set = set()
            self._tokenized_corpus = []
            self._bm25 = None
            return False
