import json
import sys
from pathlib import Path

import anyio
from langchain_core.documents import Document
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from backend.app.retrieval.bm25_retriever import BM25Retriever
from backend.app.retrieval.reranker import CrossEncoderReranker
from backend.app.retrieval.retriever import Retriever
from backend.app.retrieval.vector_store import VectorStore
from backend.mcp.tools import (
    ask_knowledge_base_impl,
    get_index_status_impl,
    get_retrieval_trace_impl,
    search_knowledge_base_impl,
)


class _SimpleEmbeddings:
    def _embed(self, text: str) -> list[float]:
        lower = text.lower()
        return [
            1.0 if "thermo" in lower else 0.0,
            1.0 if "optics" in lower else 0.0,
            0.1,
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class _FakeAdaptiveRetriever:
    def invoke_with_metadata(self, question: str, top_k: int = 5):
        return {
            "raw_answer": f"Grounded answer for: {question}",
            "answer": f"Grounded answer for: {question}",
            "strategy": "DIRECT_RAG",
            "sources": [{"chunk_id": "c1", "source": "notes.pdf", "page": 1}],
            "retrieved_chunk_ids": ["c1"],
        }


def test_mcp_tool_impls_and_validation(tmp_path):
    store = VectorStore(
        persist_directory=str(tmp_path / "chroma"),
        collection_name="mcp_unit",
        embeddings=_SimpleEmbeddings(),
    )
    bm25 = BM25Retriever(index_path=tmp_path / "bm25.pkl")
    retriever = Retriever(
        vector_store=store,
        bm25_retriever=bm25,
        reranker=CrossEncoderReranker(enabled=False),
    )
    retriever.add_documents(
        [Document(page_content="Thermodynamics first law energy conservation", metadata={"source": "phys.pdf", "page": 7})]
    )

    search_out = search_knowledge_base_impl(retriever, query="thermo energy", top_k=3)
    assert search_out["results"]
    assert search_out["results"][0]["source"] == "phys.pdf"

    trace_out = get_retrieval_trace_impl(retriever, query="thermo energy", top_k=3)
    assert "timings" in trace_out

    status_out = get_index_status_impl(retriever)
    assert status_out["indexed_chunks"] == 1
    assert status_out["bm25_indexed_chunks"] == 1

    ask_out = ask_knowledge_base_impl(_FakeAdaptiveRetriever(), question="State first law", top_k=3)
    assert ask_out["strategy"] == "DIRECT_RAG"
    assert ask_out["retrieved_chunk_ids"] == ["c1"]


def test_mcp_stdio_client_end_to_end():
    repo_root = str(Path(__file__).resolve().parents[1])

    async def _run_client():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "backend.mcp.server"],
            cwd=repo_root,
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools_resp = await session.list_tools()
                tool_names = {t.name for t in tools_resp.tools}
                assert {
                    "search_knowledge_base",
                    "ask_knowledge_base",
                    "get_retrieval_trace",
                    "get_index_status",
                }.issubset(tool_names)

                resources_resp = await session.list_resources()
                uris = {str(r.uri) for r in resources_resp.resources}
                assert "axiomai://index/status" in uris
                assert "axiomai://retrieval/config" in uris

                status_call = await session.call_tool("get_index_status", {})
                assert not status_call.is_error
                payload = json.loads(status_call.content[0].text)
                assert "embedding_model" in payload

                trace_call = await session.call_tool("get_retrieval_trace", {"query": "entropy", "top_k": 3})
                assert not trace_call.is_error
                trace_payload = json.loads(trace_call.content[0].text)
                assert trace_payload["query"] == "entropy"

    anyio.run(_run_client)
