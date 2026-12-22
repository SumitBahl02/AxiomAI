import logging
from typing import Any

from backend.app.config import settings
from backend.app.models.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """
    Second-stage cross-encoder reranker over fused RRF candidates.
    Loads the model lazily once and degrades gracefully to RRF order on failure.
    """

    def __init__(
        self,
        model_name: str | None = None,
        enabled: bool | None = None,
        model: Any | None = None,
    ):
        self.model_name = model_name or settings.cross_encoder_model
        self.enabled = settings.enable_reranker if enabled is None else enabled
        self._model: Any | None = model
        self._load_error: str | None = None

    def _get_model(self) -> Any | None:
        if not self.enabled:
            self._load_error = "Cross-encoder reranker disabled by configuration."
            return None
        if self._model is not None:
            return self._model
        if self._load_error is not None:
            return None

        try:
            import torch
            from sentence_transformers import CrossEncoder

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = CrossEncoder(self.model_name, device=device)
            return self._model
        except Exception as exc:
            self._load_error = f"Failed to load CrossEncoder '{self.model_name}': {exc}"
            logger.warning(self._load_error)
            return None

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> tuple[list[RetrievedChunk], bool, str | None]:
        """
        Rerank candidate chunks using (query, chunk.content) scores.
        Returns (reranked_chunks, reranker_active, degraded_reason).
        """
        if not candidates or top_k <= 0:
            return [], False, None

        model = self._get_model()
        if model is None:
            fallback = [c.model_copy() for c in candidates[:top_k]]
            for idx, chunk in enumerate(fallback, start=1):
                chunk.final_rank = idx
            return fallback, False, self._load_error

        try:
            pairs = [(query, c.content) for c in candidates]
            scores = model.predict(pairs)
            scored = []
            for chunk, score in zip(candidates, scores):
                updated = chunk.model_copy()
                updated.rerank_score = float(score)
                scored.append(updated)

            scored.sort(
                key=lambda c: (
                    -(c.rerank_score if c.rerank_score is not None else float("-inf")),
                    -c.rrf_score,
                    c.chunk_id,
                )
            )
            final = scored[:top_k]
            for idx, chunk in enumerate(final, start=1):
                chunk.final_rank = idx
            return final, True, None
        except Exception as exc:
            reason = f"CrossEncoder inference failed: {exc}"
            logger.warning(reason)
            fallback = [c.model_copy() for c in candidates[:top_k]]
            for idx, chunk in enumerate(fallback, start=1):
                chunk.final_rank = idx
            return fallback, False, reason
