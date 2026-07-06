"""Nexus Search AI - Application configuration."""

from functools import lru_cache
from typing import List

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Nexus Search AI"
    app_version: str = "1.0.0"
    environment: str = "development"
    debug: bool = False

    database_url: str = "postgresql+asyncpg://nexus:nexus_secret@localhost:5432/nexus_search"
    redis_url: str = "redis://localhost:6379/0"
    opensearch_url: str = "http://localhost:9200"
    qdrant_url: str = "http://localhost:6333"
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"

    clerk_secret_key: str = ""
    clerk_publishable_key: str = ""

    embedding_model: str = "all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    embedding_dimension: int = 384

    cors_origins: str = "http://localhost:3000"
    frontend_url: str = ""

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "nexus_graph_secret"

    admin_user_ids: str = ""
    api_key: str = ""

    search_cache_ttl: int = 300
    suggestion_cache_ttl: int = 60
    default_page_size: int = 20
    max_page_size: int = 100
    rrf_k: int = 60

    opensearch_index: str = "nexus_articles"
    qdrant_collection: str = "nexus_chunks"

    @field_validator("database_url", mode="before")
    @classmethod
    def normalize_database_url(cls, value: str) -> str:
        """Normalize Postgres URLs from Neon, Render, Railway for async SQLAlchemy."""
        if not isinstance(value, str):
            return value
        if value.startswith("postgresql://"):
            value = value.replace("postgresql://", "postgresql+asyncpg://", 1)
        # Neon pooler URLs often include channel_binding — asyncpg does not support it
        value = (
            value.replace("channel_binding=require&", "")
            .replace("&channel_binding=require", "")
            .replace("?channel_binding=require", "")
        )
        if value.endswith("?"):
            value = value[:-1]
        return value

    @property
    def database_requires_ssl(self) -> bool:
        return "neon.tech" in self.database_url or "sslmode=require" in self.database_url

    @property
    def cors_origin_list(self) -> List[str]:
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        if self.frontend_url:
            url = self.frontend_url.rstrip("/")
            if url not in origins:
                origins.append(url)
        return origins


@lru_cache
def get_settings() -> Settings:
    return Settings()
