from __future__ import annotations

from app.core.config import settings
from app.llm.base import LLMClient
from app.llm.hf_client import HuggingFaceClient
from app.llm.ollama_client import OllamaClient


def get_llm_client() -> LLMClient:
    provider = settings.llm_provider.lower().strip()

    if provider == "ollama":
        return OllamaClient()

    if provider == "huggingface":
        return HuggingFaceClient()

    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider}")
