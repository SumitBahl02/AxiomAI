from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.app.config import settings
from backend.app.ingestion.loader import PDFLoader
from backend.app.retrieval.bm25_retriever import BM25Retriever, compute_chunk_id
from backend.app.retrieval.vector_store import VectorStore


class DocumentIngestor:
    """Ingests PDFs into both ChromaDB (dense) and BM25 (lexical) using shared chunk_ids."""

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_retriever: BM25Retriever | None = None,
    ):
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

    def ingest(self, pdf_path: str) -> int:
        pages = PDFLoader(pdf_path).load()
        documents: list[Document] = []

        for page in pages:
            chunks = self.splitter.split_text(page.text)
            for chunk_idx, chunk in enumerate(chunks):
                doc = Document(
                    page_content=chunk,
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
        if self.bm25_retriever is not None:
            self.bm25_retriever.add_documents(documents, persist=True)

        print(f"Indexed {len(documents)} chunks.")
        return len(documents)
