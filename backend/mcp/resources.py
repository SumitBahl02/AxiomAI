import json

from backend.app.config import settings


def read_index_status_resource(retriever) -> str:
    """Return serialized IndexStatus JSON without exposing secrets."""
    return json.dumps(retriever.get_index_status().model_dump(), indent=2)


def read_retrieval_config_resource() -> str:
    """Return safe, non-secret retrieval configuration settings."""
    safe_config = {
        "embedding_model": settings.embedding_model,
        "cross_encoder_model": settings.cross_encoder_model,
        "bm25_top_k": settings.bm25_top_k,
        "dense_top_k": settings.dense_top_k,
        "rrf_k": settings.rrf_k,
        "rerank_top_k": settings.rerank_top_k,
        "enable_reranker": settings.enable_reranker,
        "local_distance_threshold": settings.local_distance_threshold,
    }
    return json.dumps(safe_config, indent=2)
