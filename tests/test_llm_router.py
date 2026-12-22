import json

from langchain_core.runnables import RunnableLambda

from backend.app.models.query_bundle import QueryBundle
from backend.app.retrieval.router import QueryRouter
from backend.app.strategies import DIRECT_RAG, PYTHON


def _make_router_with_response(payload: dict) -> QueryRouter:
    router = QueryRouter.__new__(QueryRouter)
    router.chain = RunnableLambda(lambda _inputs: json.dumps(payload))
    return router


def test_query_router_direct_rag():
    router = _make_router_with_response(
        {"strategy": "DIRECT_RAG", "reason": "Conceptual lookup", "confidence": 0.95}
    )
    bundle = QueryBundle(original_query="What is TCP?", standalone_query="What is TCP?")
    routed = router.route(bundle)

    assert routed.strategy == DIRECT_RAG
    assert routed.confidence == 0.95


def test_query_router_python():
    router = _make_router_with_response(
        {"strategy": "PYTHON", "reason": "Requires plotting", "confidence": 0.92}
    )
    bundle = QueryBundle(
        original_query="Plot a histogram of marks",
        standalone_query="Plot a histogram of marks",
    )
    routed = router.route(bundle)

    assert routed.strategy == PYTHON
    assert routed.confidence == 0.92
