from langchain_core.documents import Document

from backend.app.ingestion.chunker import TextChunker
from backend.app.ingestion.cleaner import TextCleaner
from backend.app.ingestion.loader import PDFLoader
from backend.app.retrieval.bm25_retriever import BM25Retriever, compute_chunk_id
from backend.app.retrieval.vector_store import VectorStore


class IngestionPipeline:
    """End-to-end pipeline for indexing a PDF into ChromaDB and BM25."""

    def __init__(
        self,
        vector_store: VectorStore | None = None,
        bm25_retriever: BM25Retriever | None = None,
    ):
        self.loader = PDFLoader
        self.cleaner = TextCleaner()
        self.chunker = TextChunker()
        self.vector_store = vector_store or VectorStore()
        self.bm25_retriever = bm25_retriever or BM25Retriever()

    def ingest(self, pdf_path: str) -> int:
        loader = self.loader(pdf_path)
        pages = loader.load()
        documents: list[Document] = []

        for page in pages:
            cleaned_text = self.cleaner.clean(page.text)
            chunks = self.chunker.chunk(cleaned_text)

            for chunk_idx, chunk in enumerate(chunks):
                doc = Document(
                    page_content=chunk.page_content,
                    metadata={
                        "page": page.page_number,
                        "source": pdf_path,
                        "chunk_index": chunk_idx,
                    },
                )
                doc.metadata["chunk_id"] = compute_chunk_id(doc)
                documents.append(doc)

        if not documents:
            return 0

        self.vector_store.add_documents(documents)
        self.bm25_retriever.add_documents(documents, persist=True)
        return len(documents)
