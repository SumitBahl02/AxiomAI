from backend.app.graph.state import RAGState
from backend.app.strategies import DIRECT_RAG, PYTHON


def build_nodes(adaptive_retriever):
    """Build LangGraph node callables bound to the shared AdaptiveRetriever services."""

    def construct_query_node(state: RAGState) -> RAGState:
        bundle = adaptive_retriever.query_constructor.construct(
            question=state["question"]
        )
        return {"query_bundle": bundle}

    def route_query_node(state: RAGState) -> RAGState:
        bundle = state["query_bundle"]
        routed = adaptive_retriever.router.route(bundle)
        return {"query_bundle": routed, "route": routed.strategy}

    def python_node(state: RAGState) -> RAGState:
        bundle = state["query_bundle"]
        top_k = state.get("top_k", 5)
        answer = adaptive_retriever.execute_question(
            question=bundle.standalone_query,
            strategy=PYTHON,
            top_k=top_k,
        )
        adaptive_retriever.save_conversation(
            question=bundle.original_query,
            answer=answer,
        )
        return {"answer": answer}

    def adaptive_rag_node(state: RAGState) -> RAGState:
        bundle = state["query_bundle"]
        top_k = state.get("top_k", 5)
        sub_questions = adaptive_retriever.decomposer.decompose(
            bundle.standalone_query
        )
        history = []
        for sub_question in sub_questions:
            answer = adaptive_retriever.execute_question(
                question=sub_question,
                strategy=DIRECT_RAG,
                top_k=top_k,
            )
            answer_text = answer.output if hasattr(answer, "output") else str(answer)
            history.append({"question": sub_question, "answer": answer_text})

        if len(history) == 1:
            final_answer = history[0]["answer"]
        else:
            sub_question_history = "\n\n".join(
                f"Question: {item['question']}\nAnswer: {item['answer']}"
                for item in history
            )
            final_answer = adaptive_retriever.answer_generator.synthesize(
                question=bundle.original_query,
                sub_question_history=sub_question_history,
            )

        adaptive_retriever.save_conversation(
            question=bundle.original_query,
            answer=final_answer,
        )
        return {"sub_questions": sub_questions, "answer": final_answer}

    def route_branch(state: RAGState) -> str:
        return "python_node" if state.get("route") == PYTHON else "adaptive_rag_node"

    return {
        "construct_query": construct_query_node,
        "route_query": route_query_node,
        "python_node": python_node,
        "adaptive_rag_node": adaptive_rag_node,
        "route_branch": route_branch,
    }
