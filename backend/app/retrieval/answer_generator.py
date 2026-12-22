import os

from dotenv import load_dotenv

from backend.app.llm import get_llm
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()


class AnswerGenerator:
    """
    Generates answers for retrieved documents and
    synthesizes recursive retrieval results.
    """

    def __init__(self):

        self.llm = get_llm()

        # -------------------------------------------------
        # Prompt for answering a question
        # -------------------------------------------------

        self.answer_prompt = ChatPromptTemplate.from_template(
            """
You are a helpful AI assistant.

--------------------------------------------------

Retrieved Context

{context}

--------------------------------------------------

Previous Sub-question Answers

{sub_question_history}

--------------------------------------------------

Current Question

{question}

--------------------------------------------------

Instructions

- Use the retrieved context as the primary source of truth.
- Use previous sub-question answers only if they help answer
  the current question.
- Cite relevant sources inline using the provided source and page metadata when available.
- Do NOT use outside knowledge.
- If the answer cannot be found in the retrieved context,
  clearly state that the information is unavailable.
- Keep the answer factual, concise and well-structured.
"""
        )

        self.answer_chain = (
            self.answer_prompt
            | self.llm
            | StrOutputParser()
        )

        # -------------------------------------------------
        # Prompt for synthesizing recursive answers
        # -------------------------------------------------

        self.synthesis_prompt = ChatPromptTemplate.from_template(
            """
You are given answers to multiple sub-questions.

--------------------------------------------------

Original Question

{question}

--------------------------------------------------

Sub-question Answers

{sub_question_history}

--------------------------------------------------

Instructions

- Combine all answers into one coherent response.
- Remove redundant information.
- Preserve important details.
- Produce a natural, well-structured final answer.
"""
        )

        self.synthesis_chain = (
            self.synthesis_prompt
            | self.llm
            | StrOutputParser()
        )

    def generate(
        self,
        question: str,
        documents: list[Document],
        sub_question_history: str = "",
    ) -> str:
        formatted_chunks = []
        for idx, document in enumerate(documents, start=1):
            meta = document.metadata or {}
            source = meta.get("source")
            page = meta.get("page")
            if source and page is not None:
                header = f"[Source {idx}: {source}, Page {page}]"
            elif source:
                header = f"[Source {idx}: {source}]"
            else:
                header = f"[Source {idx}]"
            formatted_chunks.append(f"{header}\n{document.page_content}")

        context = "\n\n".join(formatted_chunks)

        return self.answer_chain.invoke(
            {
                "question": question,
                "context": context,
                "sub_question_history": sub_question_history,
            }
        )

    def synthesize(
        self,
        question: str,
        sub_question_history: str,
    ) -> str:

        return self.synthesis_chain.invoke(
            {
                "question": question,
                "sub_question_history": sub_question_history,
            }
        )