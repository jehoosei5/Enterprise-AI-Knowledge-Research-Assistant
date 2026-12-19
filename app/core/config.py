from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration comes from environment variables or the .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Database
    database_url: str = "postgresql://app:app@localhost:5432/knowledge"

    # Which provider answers questions
    chat_provider: Literal["groq", "azure"] = "groq"

    # Groq
    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"

    # If the main chat model fails (rate limit, outage, bad output), try the other provider
    chat_fallback: bool = True
    llm_timeout_seconds: float = 60.0

    # Azure OpenAI (chat and embeddings)
    azure_openai_endpoint: str | None = None
    azure_openai_api_key: SecretStr | None = None
    azure_openai_api_version: str = "2025-04-01-preview"
    azure_openai_chat_deployment: str | None = None
    azure_openai_embedding_deployment: str | None = None

    # Must match the vector(...) size in the database migration
    embedding_dimensions: int = 1536
    embedding_batch_size: int = 64

    # Ingestion and retrieval
    chunk_size_tokens: int = 600
    chunk_overlap_tokens: int = 90
    top_k: int = 5
    max_question_chars: int = 2000
    max_evidence_retries: int = 2 
    max_regenerations: int = 2
    retrieval_min_score: float = 0.25

    log_level: str = "INFO"

    @property
    def sqlalchemy_url(self) -> str:
        """Alembic and SQLAlchemy need the psycopg driver named explicitly."""
        url = self.database_url
        if url.startswith("postgresql://"):
            return url.replace("postgresql://", "postgresql+psycopg://", 1)
        return url


@lru_cache
def get_settings() -> Settings:
    return Settings()
