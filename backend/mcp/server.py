from typing import Any

from mcp.server.mcpserver import MCPServer

from backend.mcp.resources import (
    read_index_status_resource,
    read_retrieval_config_resource,
)
from backend.mcp.tools import (
    ask_knowledge_base_impl,
    get_index_status_impl,
    get_retrieval_trace_impl,
    search_knowledge_base_impl,
)


def create_mcp_server(retriever=None, adaptive_retriever=None) -> MCPServer:
    """
    Build the AxiomAI MCP Server reusing shared AxiomAI retrieval services.
    Only read-only knowledge-base search, QA, trace, and index status are exposed.
    """
    if retriever is None or adaptive_retriever is None:
        from backend.app import service

        retriever = retriever or service.retriever
        adaptive_retriever = adaptive_retriever or service.adaptive_retriever

    mcp = MCPServer(
        name="AxiomAI",
        instructions="Hybrid RAG knowledge-base search, retrieval tracing, and QA tools.",
    )

    @mcp.tool()
    def search_knowledge_base(query: str, top_k: int = 5) -> dict[str, Any]:
        """Search the AxiomAI Hybrid RAG index (BM25 + BGE Dense + RRF + CrossEncoder)."""
        return search_knowledge_base_impl(retriever, query=query, top_k=top_k)

    @mcp.tool()
    def ask_knowledge_base(question: str, top_k: int = 5) -> dict[str, Any]:
        """Answer a question using AxiomAI AdaptiveRetriever and grounded AnswerGenerator."""
        return ask_knowledge_base_impl(adaptive_retriever, question=question, top_k=top_k)

    @mcp.tool()
    def get_retrieval_trace(query: str, top_k: int = 5) -> dict[str, Any]:
        """Inspect BM25, dense, RRF, and cross-encoder candidates plus stage latencies."""
        return get_retrieval_trace_impl(retriever, query=query, top_k=top_k)

    @mcp.tool()
    def get_index_status() -> dict[str, Any]:
        """Inspect ChromaDB & BM25 index counts, models, and retrieval configuration."""
        return get_index_status_impl(retriever)

    @mcp.resource("axiomai://index/status", mime_type="application/json")
    def index_status_resource() -> str:
        """Read-only JSON snapshot of current ChromaDB & BM25 index status."""
        return read_index_status_resource(retriever)

    @mcp.resource("axiomai://retrieval/config", mime_type="application/json")
    def retrieval_config_resource() -> str:
        """Read-only JSON snapshot of non-secret Hybrid RAG parameters."""
        return read_retrieval_config_resource()

    return mcp


def main() -> None:
    server = create_mcp_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
