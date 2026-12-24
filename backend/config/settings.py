"""Application configuration loaded from environment variables and .env."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import os

from dotenv import load_dotenv

# Project root is two levels above this file: project/backend/config/settings.py.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    """Central place for model, data, retrieval and memory settings."""

    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    chroma_persist_directory: Path = PROJECT_ROOT / os.getenv(
        "CHROMA_PERSIST_DIRECTORY", "data/chroma_db"
    )
    chroma_collection_name: str = os.getenv(
        "CHROMA_COLLECTION_NAME", "website_rag"
    )
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    retriever_k: int = int(os.getenv("RETRIEVER_K", "4"))
    max_history_tokens: int = int(os.getenv("MAX_HISTORY_TOKENS", "1200"))

    def validate(self) -> None:
        """Fail early with a clear message for invalid local configuration."""
        if not self.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY is missing. Add your Groq API key to the project .env file."
            )
        if self.chunk_size <= 0:
            raise ValueError("CHUNK_SIZE must be greater than zero.")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE.")
        if self.retriever_k <= 0:
            raise ValueError("RETRIEVER_K must be greater than zero.")
        if self.max_history_tokens <= 0:
            raise ValueError("MAX_HISTORY_TOKENS must be greater than zero.")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return one immutable settings instance for the application process."""
    return Settings()
