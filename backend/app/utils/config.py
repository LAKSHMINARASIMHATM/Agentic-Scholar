"""
AgenticScholar — Configuration
Loads all settings from .env file using pydantic-settings.
Searches current directory AND parent directory for .env
(handles running from backend/ while .env is in project root).
"""
from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


def _find_env_file() -> str:
    """Find .env file: current dir → parent dir → grandparent dir."""
    for candidate in [
        Path(".env"),
        Path("../.env"),
        Path("../../.env"),
    ]:
        resolved = candidate.resolve()
        if resolved.exists():
            return str(resolved)
    return ".env"  # fallback


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_find_env_file(),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    llm_provider: str = "groq"
    groq_api_key: str = ""
    groq_model: str = "llama-3.1-8b-instant"

    # Embeddings
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Retrieval
    top_k_dense: int = 20
    top_k_sparse: int = 20
    top_k_rerank: int = 5
    rrf_k: int = 60

    # ChromaDB
    chroma_persist_dir: str = "./data/chroma_db"
    chroma_collection: str = "agentic_scholar"

    # BM25
    bm25_index_path: str = "./data/bm25_index/bm25.pkl"

    # Papers
    papers_dir: str = "./data/papers"
    max_papers_per_topic: int = 50

    # Server
    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    frontend_url: str = "http://localhost:3000"


@lru_cache
def get_settings() -> Settings:
    return Settings()

