"""All settings in one place. Values come from environment variables or a .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    # LLM (Groq)
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"

    # Paths
    data_dir: Path = PROJECT_ROOT / "data"
    reports_dir: Path = PROJECT_ROOT / "data" / "reports"
    reference_dir: Path = PROJECT_ROOT / "data" / "reference"
    qdrant_path: Path = PROJECT_ROOT / "data" / "qdrant"
    models_dir: Path = PROJECT_ROOT / "data" / "models"
    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'data' / 'investor_rag.db').as_posix()}"
    collection_name: str = "annual_reports"

    # Models (all run locally on CPU via FastEmbed / tokenizers)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    tokenizer_model: str = "BAAI/bge-small-en-v1.5"

    # Chunking
    chunk_max_tokens: int = 400
    chunk_min_tokens: int = 50
    text_overlap_tokens: int = 50
    header_block_max_tokens: int = 150

    # Retrieval
    retrieve_candidates: int = 20
    top_k: int = 5

    # Chat
    chat_history_turns: int = 3


@lru_cache
def get_settings() -> Settings:
    return Settings()
