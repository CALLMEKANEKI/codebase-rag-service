from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        populate_by_name=True,
    )

    rag_api_key: str = Field(default="", alias="RAG_API_KEY")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")
    llm_provider: str = Field(default="openrouter", alias="LLM_PROVIDER")
    llm_max_output_tokens: int = Field(default=6000, alias="LLM_MAX_OUTPUT_TOKENS")
    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")
    openrouter_models: str = Field(default="openrouter/free", alias="OPENROUTER_MODELS")
    openrouter_site_url: str = Field(default="", alias="OPENROUTER_SITE_URL")
    openrouter_app_name: str = Field(
        default="Codebase RAG Service", alias="OPENROUTER_APP_NAME"
    )
    embedding_provider: str = Field(default="local", alias="EMBEDDING_PROVIDER")
    openrouter_embedding_model: str = Field(
        default="qwen/qwen3-embedding-8b", alias="OPENROUTER_EMBEDDING_MODEL"
    )
    openrouter_embedding_dimension: int = Field(
        default=4096, alias="OPENROUTER_EMBEDDING_DIMENSION"
    )
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="EMBEDDING_MODEL",
    )
    embedding_device: str = Field(default="auto", alias="EMBEDDING_DEVICE")
    reranker_provider: str = Field(default="local", alias="RERANKER_PROVIDER")
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        alias="RERANKER_MODEL",
    )
    openrouter_reranker_model: str = Field(
        default="mongodb/rerank-2.5-lite",
        alias="OPENROUTER_RERANKER_MODEL",
    )
    openrouter_reranker_timeout_seconds: float = Field(
        default=10.0,
        alias="OPENROUTER_RERANKER_TIMEOUT_SECONDS",
    )
    qdrant_path: Path = Field(default=Path("storage/qdrant"), alias="QDRANT_PATH")
    embedding_cache_path: Path = Field(
        default=Path("storage/embedding_cache.sqlite"),
        alias="EMBEDDING_CACHE_PATH",
    )
    index_storage_path: Path = Field(
        default=Path("storage/indexes"),
        alias="INDEX_STORAGE_PATH",
    )
    index_registry_path: Path = Field(
        default=Path("storage/index_registry.sqlite"),
        alias="INDEX_REGISTRY_PATH",
    )
    llm_timeout_ms: int = Field(default=60_000, alias="LLM_TIMEOUT_MS")

    @field_validator("llm_max_output_tokens")
    @classmethod
    def validate_llm_max_output_tokens(cls, value: int) -> int:
        if value < 1:
            raise ValueError("LLM_MAX_OUTPUT_TOKENS must be positive")
        return value

    @property
    def openrouter_model_list(self) -> list[str]:
        return [
            model.strip()
            for model in self.openrouter_models.split(",")
            if model.strip()
        ]


@lru_cache
def get_settings() -> Settings:
    return Settings()
