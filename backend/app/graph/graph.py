from langgraph.graph import END, START, StateGraph

from backend.app.graph.nodes import build_nodes
from backend.app.graph.state import RAGState


def build_rag_graph(adaptive_retriever):
    """Compile a LangGraph StateGraph over the AdaptiveRetriever pipeline."""
    nodes = build_nodes(adaptive_retriever)

    workflow = StateGraph(RAGState)
    workflow.add_node("construct_query", nodes["construct_query"])
    workflow.add_node("route_query", nodes["route_query"])
    workflow.add_node("python_node", nodes["python_node"])
    workflow.add_node("adaptive_rag_node", nodes["adaptive_rag_node"])

    workflow.add_edge(START, "construct_query")
    workflow.add_edge("construct_query", "route_query")
    workflow.add_conditional_edges(
        "route_query",
        nodes["route_branch"],
        {
            "python_node": "python_node",
            "adaptive_rag_node": "adaptive_rag_node",
        },
    )
    workflow.add_edge("python_node", END)
    workflow.add_edge("adaptive_rag_node", END)

    return workflow.compile()
