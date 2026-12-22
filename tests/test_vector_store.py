from langchain_core.documents import Document

from backend.app.retrieval.vector_store import VectorStore


class _DeterministicEmbeddings:
    def _embed(self, text: str) -> list[float]:
        lower = text.lower()
        return [
            1.0 if "time" in lower or "work" in lower else 0.0,
            1.0 if "probab" in lower else 0.0,
            1.0 if "geom" in lower else 0.0,
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_vector_store(tmp_path):
    store = VectorStore(
        persist_directory=str(tmp_path / "chroma"),
        collection_name="test_collection",
        embeddings=_DeterministicEmbeddings(),
    )

    documents = [
        Document(page_content="Time and Work", metadata={"source": "unit_test", "page": 1}),
        Document(page_content="Probability", metadata={"source": "unit_test", "page": 2}),
        Document(page_content="Geometry", metadata={"source": "unit_test", "page": 3}),
    ]

    store.add_documents(documents)

    assert store.count() == 3

    results = store.similarity_search("Work and Time", top_k=2)

    assert len(results) == 2
    assert any("Time" in doc.page_content for doc in results)
