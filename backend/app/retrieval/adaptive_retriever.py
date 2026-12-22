from typing import Any

from backend.app.config import settings
from backend.app.models.query_bundle import QueryBundle
from backend.app.retrieval.answer_generator import AnswerGenerator
from backend.app.retrieval.decomposer import QuestionDecomposer
from backend.app.retrieval.direct_retriever import DirectRetriever
from backend.app.retrieval.query_constructor import QueryConstructor
from backend.app.retrieval.router import QueryRouter
from backend.app.retrieval.web_retriever import WebRetriever
from backend.app.strategies import DIRECT_RAG, PYTHON
from backend.app.tools.python.python_agent import PythonAgent

SIMILARITY_THRESHOLD = settings.local_distance_threshold


class AdaptiveRetriever:
    """
    Coordinates the Adaptive Hybrid RAG pipeline:
    1. Construct a standalone query.
    2. Route between DIRECT_RAG and PYTHON.
    3. Gate local hybrid retrieval vs. web search fallback.
    4. Execute strategy and synthesize final grounded answer.
    5. Persist conversation history.
    """

    def __init__(
        self,
        query_constructor: QueryConstructor,
        decomposer: QuestionDecomposer,
        router: QueryRouter,
        direct_retriever: DirectRetriever,
        web_retriever: WebRetriever,
        python_agent: PythonAgent,
        answer_generator: AnswerGenerator,
        distance_threshold: float | None = None,
    ):
        self.query_constructor = query_constructor
        self.decomposer = decomposer
        self.router = router
        self.direct_retriever = direct_retriever
        self.web_retriever = web_retriever
        self.python_agent = python_agent
        self.answer_generator = answer_generator
        self.distance_threshold = (
            settings.local_distance_threshold
            if distance_threshold is None
            else distance_threshold
        )

    def should_use_local(self, query: str) -> bool:
        """
        Decide whether local hybrid retrieval is relevant or should fall back to web search.
        Uses dense vector distance gating plus lexical BM25 exact-term signal when available.
        """
        retriever = self.direct_retriever.retriever
        results = retriever.retrieve_with_score(query=query, top_k=3)

        if not results:
            bm25_hits = retriever.bm25_retriever.retrieve(query=query, top_k=3)
            return len(bm25_hits) > 0

        best_distance = min(distance for _, distance in results)
        if best_distance <= self.distance_threshold:
            return True

        # Allow local retrieval if hybrid BM25 + dense fusion finds shared evidence
        trace = retriever.retrieve_with_trace(query=query, top_k=3, use_reranker=False)
        both_matched = any(
            chunk.bm25_rank is not None and chunk.dense_rank is not None
            for chunk in trace.final_chunks
        )
        return both_matched and best_distance <= (self.distance_threshold + 0.15)

    def execute_question(
        self,
        question: str,
        strategy: str,
        top_k: int = 5,
    ):
        if strategy == PYTHON:
            return self.python_agent.invoke(question=question, top_k=top_k)

        if strategy == DIRECT_RAG:
            if self.should_use_local(question):
                return self.direct_retriever.invoke(question=question, top_k=top_k)
            return self.web_retriever.invoke(question=question)

        raise ValueError(f"Unsupported strategy: {strategy}")

    def save_conversation(self, question: str, answer: Any) -> None:
        memory = self.query_constructor.conversation_memory
        memory.add_user_message(question)

        if isinstance(answer, str):
            assistant_message = answer
        elif hasattr(answer, "output"):
            assistant_message = (
                answer.output.strip()
                if answer.output.strip()
                else "Python code executed successfully."
            )
        else:
            assistant_message = str(answer)

        memory.add_assistant_message(assistant_message)

    def invoke(
        self,
        question: str,
        uploaded_files: list[str] | None = None,
        top_k: int = 5,
    ):
        result = self.invoke_with_metadata(
            question=question,
            uploaded_files=uploaded_files,
            top_k=top_k,
        )
        return result["raw_answer"]

    def invoke_with_metadata(
        self,
        question: str,
        uploaded_files: list[str] | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        uploaded_files = uploaded_files or []
        bundle: QueryBundle = self.query_constructor.construct(question=question)
        bundle = self.router.route(bundle)

        if bundle.strategy == PYTHON:
            answer = self.execute_question(
                question=bundle.standalone_query,
                strategy=PYTHON,
                top_k=top_k,
            )
            self.save_conversation(question=bundle.original_query, answer=answer)
            answer_text = answer.output if hasattr(answer, "output") else str(answer)
            return {
                "raw_answer": answer,
                "answer": answer_text,
                "strategy": bundle.strategy,
                "sources": [],
                "retrieved_chunk_ids": [],
            }

        sub_questions = self.decomposer.decompose(bundle.standalone_query)
        history = []
        sources: list[dict[str, Any]] = []
        chunk_ids: list[str] = []

        for sub_question in sub_questions:
            use_local = self.should_use_local(sub_question)
            if use_local:
                trace = self.direct_retriever.retriever.retrieve_with_trace(
                    query=sub_question,
                    top_k=top_k,
                )
                for chunk in trace.final_chunks:
                    if chunk.chunk_id not in chunk_ids:
                        chunk_ids.append(chunk.chunk_id)
                        sources.append(
                            {
                                "chunk_id": chunk.chunk_id,
                                "source": chunk.source,
                                "page": chunk.page,
                                "rrf_score": chunk.rrf_score,
                                "rerank_score": chunk.rerank_score,
                            }
                        )
                answer = self.direct_retriever.invoke(question=sub_question, top_k=top_k)
            else:
                answer = self.web_retriever.invoke(question=sub_question)

            answer_text = answer.output if hasattr(answer, "output") else str(answer)
            history.append({"question": sub_question, "answer": answer_text})

        if len(history) == 1:
            final_answer = history[0]["answer"]
        else:
            sub_question_history = "\n\n".join(
                f"Question: {item['question']}\nAnswer: {item['answer']}"
                for item in history
            )
            final_answer = self.answer_generator.synthesize(
                question=bundle.original_query,
                sub_question_history=sub_question_history,
            )

        self.save_conversation(question=bundle.original_query, answer=final_answer)
        return {
            "raw_answer": final_answer,
            "answer": final_answer,
            "strategy": bundle.strategy or DIRECT_RAG,
            "sources": sources,
            "retrieved_chunk_ids": chunk_ids,
        }
