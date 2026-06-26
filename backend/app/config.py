from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(slots=True)
class Settings:
    app_name: str = "Confluence RAG Chatbot"
    environment: str = "development"
    log_level: str = "INFO"

    confluence_url: str | None = None
    confluence_username: str | None = None
    confluence_api_token: str | None = None
    confluence_spaces: str = ""

    ai_provider: str = "nvidia"
    ai_base_url: str = "https://integrate.api.nvidia.com/v1"
    ai_api_key: str | None = None
    ai_embed_model: str = "nvidia/llama-nemotron-embed-1b-v2"
    ai_llm_model: str = "meta/llama-3.3-70b-instruct"
    ai_embedding_truncate: str = "END"
    ai_rerank_enabled: bool = False
    ai_rerank_model: str = "nvidia/nv-rerankqa-mistral-4b-v3"
    ai_rerank_top_k: int = 20

    database_url: str = "postgresql://postgres:postgres@localhost:5432/rag_chatbot"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "confluence_chunks"

    retrieval_top_k: int = 20
    generation_top_k: int = 5
    min_relevance_score: float = 0.01
    chunking_version: str = "chunking:v1"
    hybrid_dense_weight: float = 1.0
    hybrid_keyword_weight: float = 1.0
    
    # Advanced chunking settings
    chunk_size: int = 1600
    chunk_overlap: int = 200
    min_chunk_size: int = 150
    preserve_heading_context: bool = True
    
    # Sparse vector settings
    enable_sparse_vectors: bool = True
    sparse_vector_method: str = "qdrant"  # "qdrant" or "bm25"

    redis_url: str | None = None

    cors_origins: str = ""
    dev_cors_origins: tuple[str, ...] = (
        "http://localhost:4200",
        "http://127.0.0.1:4200",
    )

    @property
    def confluence_space_list(self) -> list[str]:
        return [space.strip() for space in self.confluence_spaces.split(",") if space.strip()]

    @property
    def cors_origin_list(self) -> list[str]:
        configured = [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]
        if configured:
            return configured
        if self.environment.lower() == "production":
            return []
        return list(self.dev_cors_origins)


@lru_cache
def get_settings() -> Settings:
    dotenv = _load_dotenv(Path(".env"))
    return Settings(
        app_name=_env("APP_NAME", dotenv, "Confluence RAG Chatbot"),
        environment=_env("ENVIRONMENT", dotenv, "development"),
        log_level=_env("LOG_LEVEL", dotenv, "INFO"),
        confluence_url=_env("CONFLUENCE_URL", dotenv),
        confluence_username=_env("CONFLUENCE_USERNAME", dotenv),
        confluence_api_token=_env("CONFLUENCE_API_TOKEN", dotenv),
        confluence_spaces=_env("CONFLUENCE_SPACES", dotenv, ""),
        ai_provider=_env("AI_PROVIDER", dotenv, "nvidia"),
        ai_base_url=_first_env(
            ["AI_BASE_URL", "NVIDIA_BASE_URL", "AI_CHAPTER_ENDPOINT"],
            dotenv,
            "https://integrate.api.nvidia.com/v1",
        ),
        ai_api_key=_first_env(["AI_API_KEY", "NVIDIA_API_KEY", "AI_CHAPTER_API_KEY"], dotenv),
        ai_embed_model=_first_env(
            ["AI_EMBED_MODEL", "NVIDIA_EMBED_MODEL", "AI_CHAPTER_EMBED_MODEL"],
            dotenv,
            "nvidia/llama-nemotron-embed-1b-v2",
        ),
        ai_llm_model=_first_env(
            ["AI_LLM_MODEL", "NVIDIA_LLM_MODEL", "AI_CHAPTER_LLM_MODEL"],
            dotenv,
            "meta/llama-3.3-70b-instruct",
        ),
        ai_embedding_truncate=_env("AI_EMBEDDING_TRUNCATE", dotenv, "END"),
        ai_rerank_enabled=_env_bool("AI_RERANK_ENABLED", dotenv, False),
        ai_rerank_model=_first_env(["AI_RERANK_MODEL", "NVIDIA_RERANK_MODEL"], dotenv, "nvidia/nv-rerankqa-mistral-4b-v3"),
        ai_rerank_top_k=_env_int("AI_RERANK_TOP_K", dotenv, 20, minimum=1, maximum=100),
        database_url=_env("DATABASE_URL", dotenv, "postgresql://postgres:postgres@localhost:5432/rag_chatbot"),
        qdrant_url=_env("QDRANT_URL", dotenv, "http://localhost:6333"),
        qdrant_collection=_env("QDRANT_COLLECTION", dotenv, "confluence_chunks"),
        retrieval_top_k=_env_int("RETRIEVAL_TOP_K", dotenv, 20, minimum=1, maximum=100),
        generation_top_k=_env_int("GENERATION_TOP_K", dotenv, 5, minimum=1, maximum=20),
        min_relevance_score=_env_float("MIN_RELEVANCE_SCORE", dotenv, 0.01, minimum=0),
        chunking_version=_env("CHUNKING_VERSION", dotenv, "chunking:v1"),
        hybrid_dense_weight=_env_float("HYBRID_DENSE_WEIGHT", dotenv, 1.0, minimum=0),
        hybrid_keyword_weight=_env_float("HYBRID_KEYWORD_WEIGHT", dotenv, 1.0, minimum=0),
        chunk_size=_env_int("CHUNK_SIZE", dotenv, 1600, minimum=500, maximum=4000),
        chunk_overlap=_env_int("CHUNK_OVERLAP", dotenv, 200, minimum=50, maximum=800),
        min_chunk_size=_env_int("MIN_CHUNK_SIZE", dotenv, 150, minimum=50, maximum=500),
        preserve_heading_context=_env_bool("PRESERVE_HEADING_CONTEXT", dotenv, True),
        enable_sparse_vectors=_env_bool("ENABLE_SPARSE_VECTORS", dotenv, True),
        sparse_vector_method=_env("SPARSE_VECTOR_METHOD", dotenv, "qdrant"),
        redis_url=_env("REDIS_URL", dotenv),
        cors_origins=_env("CORS_ORIGINS", dotenv, ""),
    )


def _load_dotenv(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}

    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _env(name: str, dotenv: dict[str, str], default: str | None = None) -> str | None:
    return os.getenv(name) or dotenv.get(name) or default


def _first_env(names: list[str], dotenv: dict[str, str], default: str | None = None) -> str | None:
    for name in names:
        value = _env(name, dotenv)
        if value:
            return value
    return default


def _env_bool(name: str, dotenv: dict[str, str], default: bool) -> bool:
    raw = _env(name, dotenv)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, dotenv: dict[str, str], default: int, *, minimum: int, maximum: int) -> int:
    raw = _env(name, dotenv)
    if raw is None:
        return default
    value = int(raw)
    if value < minimum or value > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")
    return value


def _env_float(name: str, dotenv: dict[str, str], default: float, *, minimum: float) -> float:
    raw = _env(name, dotenv)
    if raw is None:
        return default
    value = float(raw)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


