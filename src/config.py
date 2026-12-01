"""Typed application settings loaded from .env.

All relative paths resolve from the repository root so the project works when
invoked from any working directory (e.g. a scheduled n8n shell task).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ProviderName = Literal["openai", "gemini", "ollama", "groq"]


class Settings(BaseSettings):
    """Configuration shared by ingestion, retrieval, analysis and API layers."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Corpus and local persistence
    corpus_dir: Path = Path("docs")
    vector_dir: Path = Path(".store/chroma")
    meta_db: Path = Path(".store/metadata.sqlite")
    bm25_index: Path = Path(".store/bm25.pkl")

    # Configurable LLM / embedding providers
    llm_provider: ProviderName = "openai"
    embedding_provider: ProviderName = "openai"
    llm_model: str = ""
    embedding_model: str = ""
    embedding_dim: int = 384
    openai_api_key: str | None = None
    gemini_api_key: str | None = None
    groq_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434"
    groq_base_url: str = "https://api.groq.com/openai/v1"

    # Retrieval
    chunk_size: int = 1000
    top_k: int = 20
    stratum_min_quota: int = 5

    # Report delivery. The engine never sends email; n8n owns delivery.
    engine_public_url: str = ""
    n8n_webhook_url: str = ""
    n8n_webhook_token: str | None = None
    default_report_recipient: str = ""

    # Corpus family discovery
    corpus_file_families: str = "apps,play,google,export,uc,reddit,youtube,ir"

    @model_validator(mode="after")
    def _resolve_paths(self) -> "Settings":
        for name in ("corpus_dir", "vector_dir", "meta_db", "bm25_index"):
            value = getattr(self, name)
            if not value.is_absolute():
                setattr(self, name, PROJECT_ROOT / value)
        return self

    @property
    def file_families(self) -> tuple[str, ...]:
        """Configured corpus families, trimmed and de-duplicated."""
        return tuple(
            dict.fromkeys(
                part.strip()
                for part in self.corpus_file_families.split(",")
                if part.strip()
            )
        )

    def ensure_store_dirs(self) -> None:
        """Create local store directories before indexing (Phase 2)."""
        self.vector_dir.mkdir(parents=True, exist_ok=True)
        self.meta_db.parent.mkdir(parents=True, exist_ok=True)
        self.bm25_index.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings instance."""
    return Settings()


settings = get_settings()
