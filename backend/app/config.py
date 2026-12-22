from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_BACKEND_ENV = Path(__file__).resolve().parents[1] / ".env"


class Settings(BaseSettings):
    """Application configuration driven by environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(_BACKEND_ENV),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")
    tavily_api_key: str | None = Field(default=None, alias="TAVILY_API_KEY")

    chat_model: str = Field(default="gpt-4.1-mini", alias="CHAT_MODEL")
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5", alias="EMBEDDING_MODEL")
    cross_encoder_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        alias="CROSS_ENCODER_MODEL",
    )

    chunk_size: int = Field(default=700, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=150, alias="CHUNK_OVERLAP")

    top_k: int = Field(default=5, alias="TOP_K")
    bm25_top_k: int = Field(default=25, alias="BM25_TOP_K")
    dense_top_k: int = Field(default=25, alias="DENSE_TOP_K")
    rrf_k: int = Field(default=60, alias="RRF_K")
    rerank_top_k: int = Field(default=5, alias="RERANK_TOP_K")
    enable_reranker: bool = Field(default=True, alias="ENABLE_RERANKER")
    local_distance_threshold: float = Field(default=0.6, alias="LOCAL_DISTANCE_THRESHOLD")

    data_path: str = Field(default="data", alias="DATA_PATH")
    chroma_path: str = Field(default="data/chroma", alias="CHROMA_PATH")
    bm25_index_path: str = Field(default="data/bm25_index.pkl", alias="BM25_INDEX_PATH")


settings = Settings()

# Backward-compatible module-level exports
OPENAI_API_KEY = settings.openai_api_key
CHAT_MODEL = settings.chat_model
EMBEDDING_MODEL = settings.embedding_model
CROSS_ENCODER_MODEL = settings.cross_encoder_model
CHUNK_SIZE = settings.chunk_size
CHUNK_OVERLAP = settings.chunk_overlap
TOP_K = settings.top_k
BM25_TOP_K = settings.bm25_top_k
DENSE_TOP_K = settings.dense_top_k
RRF_K = settings.rrf_k
RERANK_TOP_K = settings.rerank_top_k
ENABLE_RERANKER = settings.enable_reranker
LOCAL_DISTANCE_THRESHOLD = settings.local_distance_threshold
DATA_PATH = settings.data_path
CHROMA_PATH = settings.chroma_path
BM25_INDEX_PATH = settings.bm25_index_path
