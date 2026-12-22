from typing import Any

from langchain_core.prompts import ChatPromptTemplate

from backend.evaluation.schemas import LLMJudgeResult


class LLMJudgeEvaluator:
    """Structured LLM-as-a-Judge evaluator for grounded answer grading."""

    def __init__(self, llm: Any):
        self.llm = llm
        self.prompt = ChatPromptTemplate.from_template(
            """You are grading a RAG assistant answer against the retrieved context.
Return a structured judgment on whether:
1. addresses_question: the answer directly addresses the user question.
2. claims_supported: claims in the answer are supported by the retrieved context.
3. missing_information: important information from the reference answer is missing.
4. unsupported_claims_present: any hallucinated or unsupported claims appear.
5. score: overall quality score from 0.0 to 1.0.
6. reasoning: concise justification.

Question: {question}
Retrieved Context:
{context}

Reference Answer: {reference_answer}
Model Answer: {answer}
"""
        )

    def evaluate(
        self,
        question: str,
        answer: str,
        contexts: list[str],
        reference_answer: str = "",
    ) -> LLMJudgeResult:
        structured_llm = self.llm.with_structured_output(LLMJudgeResult)
        chain = self.prompt | structured_llm
        return chain.invoke(
            {
                "question": question,
                "context": "\n\n".join(contexts),
                "reference_answer": reference_answer,
                "answer": answer,
            }
        )


def run_ragas_evaluation(
    samples: list[dict[str, Any]],
    llm: Any | None = None,
    embeddings: Any | None = None,
) -> dict[str, Any]:
    """
    Run optional RAGAS evaluation (faithfulness, context_precision, context_recall,
    answer_relevancy). Kept separate from unit tests because it invokes an LLM.
    """
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    dataset = Dataset.from_list(samples)
    kwargs: dict[str, Any] = {
        "metrics": [faithfulness, context_precision, context_recall, answer_relevancy],
    }
    if llm is not None:
        kwargs["llm"] = llm
    if embeddings is not None:
        kwargs["embeddings"] = embeddings

    result = evaluate(dataset, **kwargs)
    return dict(result)
