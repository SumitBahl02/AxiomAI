from types import SimpleNamespace
from fastapi.testclient import TestClient

from backend.app.graph.graph import build_rag_graph
from backend.app.models.query_bundle import QueryBundle
from backend.app.strategies import DIRECT_RAG, PYTHON


class _MockAdaptiveForGraph:
    def __init__(self, strategy: str):
        self.strategy = strategy
        self.calls = []

        class _QC:
            def __init__(self, outer):
                self.outer = outer

            def construct(self, question: str) -> QueryBundle:
                return QueryBundle(original_query=question, standalone_query=question)

        class _Router:
            def __init__(self, outer):
                self.outer = outer

            def route(self, bundle: QueryBundle) -> QueryBundle:
                bundle.strategy = self.outer.strategy
                return bundle

        class _Decomposer:
            def decompose(self, query: str) -> list[str]:
                return [query]

        self.query_constructor = _QC(self)
        self.router = _Router(self)
        self.decomposer = _Decomposer()
        self.answer_generator = SimpleNamespace(synthesize=lambda **kw: "synthesized")

    def execute_question(self, question: str, strategy: str, top_k: int = 5):
        self.calls.append((question, strategy))
        return f"answered:{strategy}"

    def save_conversation(self, question: str, answer):
        pass


def test_langgraph_state_graph_routing():
    rag_graph = build_rag_graph(_MockAdaptiveForGraph(DIRECT_RAG))
    out_rag = rag_graph.invoke({"question": "What is RRF?"})
    assert out_rag["route"] == DIRECT_RAG
    assert out_rag["answer"] == "answered:DIRECT_RAG"

    py_graph = build_rag_graph(_MockAdaptiveForGraph(PYTHON))
    out_py = py_graph.invoke({"question": "Calculate 2 + 2"})
    assert out_py["route"] == PYTHON
    assert out_py["answer"] == "answered:PYTHON"


def test_api_index_status_and_trace_endpoints():
    from backend.app.main import app

    client = TestClient(app)
    status_resp = client.get("/index/status")
    assert status_resp.status_code == 200
    assert "embedding_model" in status_resp.json()

    trace_resp = client.get("/retrieval/trace", params={"query": "entropy", "top_k": 3})
    assert trace_resp.status_code == 200
    assert trace_resp.json()["query"] == "entropy"
