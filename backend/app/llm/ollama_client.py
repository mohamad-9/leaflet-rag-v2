from __future__ import annotations

from llama_index.llms.ollama import Ollama

from app.core.config import settings
from app.llm.base import LLMClient


class OllamaClient(LLMClient):
    def __init__(self) -> None:
        self._llm = Ollama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            request_timeout=120.0,
        )

    def generate(self, prompt: str) -> str:
        resp = self._llm.complete(prompt)
        # llama-index returns a response object; str(resp) usually works,
        # but response.text is the clean content.
        return getattr(resp, "text", str(resp)).strip()
