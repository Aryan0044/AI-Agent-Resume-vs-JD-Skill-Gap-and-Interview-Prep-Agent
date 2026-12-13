"""Centralized configuration for Ollama 4B LLM, Embeddings, and Langfuse Observability."""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen3:4b")
    ollama_embed_model: str = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_num_ctx: int = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
    ollama_temperature: float = float(os.getenv("OLLAMA_TEMPERATURE", "0.0"))

    recursion_limit: int = int(os.getenv("AGENT_RECURSION_LIMIT", "6"))
    max_tools: int = int(os.getenv("AGENT_MAX_TOOLS", "4"))

    langfuse_public_key: str = os.getenv("LANGFUSE_PUBLIC_KEY", "")
    langfuse_secret_key: str = os.getenv("LANGFUSE_SECRET_KEY", "")
    langfuse_host: str = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
    langfuse_enabled: bool = os.getenv("LANGFUSE_ENABLED", "true").lower() == "true"
    langfuse_env: str = os.getenv("LANGFUSE_ENV", "development")

    data_dir: Path = (PROJECT_ROOT / os.getenv("DATA_DIR", "data")).resolve()
    prep_sheet_dir: Path = (PROJECT_ROOT / os.getenv("PREP_SHEET_DIR", "data/prep_sheets")).resolve()


settings = Settings()


def get_llm(temperature: float | None = None) -> ChatOllama:
    """Return configured local ~4B Ollama chat model with num_ctx=8192."""
    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        num_ctx=settings.ollama_num_ctx,
        temperature=settings.ollama_temperature if temperature is None else temperature,
        reasoning=False,
    )


def get_embeddings() -> OllamaEmbeddings:
    """Return local nomic-embed-text embeddings via Ollama."""
    return OllamaEmbeddings(
        model=settings.ollama_embed_model,
        base_url=settings.ollama_base_url,
    )


def create_langfuse_handler(
    session_id: str | None = None,
    user_id: str = "student-demo",
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> tuple[Any | None, str]:
    """Create a Langfuse CallbackHandler with session_id and metadata tags.

    Gracefully handles both Langfuse v2 and v3 SDKs and returns (None, session_id)
    when Langfuse credentials are not configured so local dry runs still work.
    """
    sid = session_id or f"gap-session-{uuid.uuid4().hex[:8]}"
    if not settings.langfuse_enabled or not settings.langfuse_public_key or not settings.langfuse_secret_key:
        return None, sid

    if settings.langfuse_public_key.startswith("pk-lf-your-"):
        return None, sid

    base_tags = ["resume-jd-gap-agent", f"model:{settings.ollama_model}", settings.langfuse_env]
    if tags:
        base_tags.extend(tags)

    base_metadata = {
        "orchestration": "sequential-plan-and-execute",
        "num_ctx": settings.ollama_num_ctx,
        "recursion_limit": settings.recursion_limit,
        **(metadata or {}),
    }

    # Try Langfuse v2 callback path first, then v3 langchain path
    try:
        from langfuse.callback import CallbackHandler  # type: ignore

        handler = CallbackHandler(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
            session_id=sid,
            user_id=user_id,
            tags=base_tags,
            metadata=base_metadata,
        )
        return handler, sid
    except ImportError:
        try:
            from langfuse.langchain import CallbackHandler  # type: ignore

            handler = CallbackHandler()
            return handler, sid
        except ImportError:
            return None, sid


def get_langfuse_client() -> Any | None:
    """Return raw Langfuse client for Dataset logging and Prompt Management."""
    if not settings.langfuse_enabled or not settings.langfuse_public_key or not settings.langfuse_secret_key:
        return None
    if settings.langfuse_public_key.startswith("pk-lf-your-"):
        return None
    try:
        from langfuse import Langfuse

        return Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
    except Exception:
        return None
