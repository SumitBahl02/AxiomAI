from typing import Any, TypedDict

from backend.app.models.query_bundle import QueryBundle


class RAGState(TypedDict, total=False):
    question: str
    uploaded_files: list[str]
    top_k: int
    query_bundle: QueryBundle | None
    route: str | None
    sub_questions: list[str]
    answer: Any
