from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_env: Literal["development", "staging", "production"] = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    # LLM & Embeddings
    llm_model: str = "openai:gpt-4o"
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536
    embedding_api_base: str = "https://api.openai.com/v1"

    # Ingestion APIs
    deepgram_api_key: str = ""
    semantic_scholar_api_key: str = ""
    arxiv_query: str = "cat:q-fin.* OR cat:stat.ML"
    arxiv_max_results: int = Field(default=15, ge=1, le=100)
    min_citation_velocity: float = Field(default=0.0, ge=0.0)
    paper_cron_expression: str = "0 6 * * *"

    # Audio Capture
    audio_sample_rate: int = 16000
    audio_channels: int = 1
    audio_default_record_seconds: int = 30

    # Hot Layer (PostgreSQL + pgvector)
    postgres_dsn: str = "postgresql://postgres:postgres@localhost:5432/macro_copilot"
    pgvector_hnsw_m: int = 16
    pgvector_hnsw_ef_construction: int = 64
    pgvector_hnsw_ef_search: int = 64

    # Cold Lakehouse Layer (PyIceberg)
    iceberg_catalog_name: str = "macro_copilot"
    iceberg_namespace: str = "quant"
    iceberg_catalog_uri: str = "sqlite:///./data/iceberg/catalog.db"
    iceberg_warehouse_uri: str = "file:///./data/iceberg/warehouse"
    data_dir: Path = Path("./data")

    def ensure_directories(self) -> None:
        """Create local data, PDF, audio, and Iceberg catalog directories if absent."""
        for sub in ("pdfs", "audio", "iceberg", "iceberg/warehouse"):
            (self.data_dir / sub).mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Return a configured Settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
