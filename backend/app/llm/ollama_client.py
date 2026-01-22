from __future__ import annotations

from llama_index.llms.ollama import Ollama

from app.core.config import settings
from app.llm.base import LLMClient


class OllamaClient(LLMClient):
    def __init__(self) -> None:
        # Debug: show what FastAPI THINKS the config is
        print("[OllamaClient] base_url =", settings.ollama_base_url)
        print("[OllamaClient] model    =", settings.ollama_model)

        self._llm = Ollama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            request_timeout=300.0,  # ✅ increase timeout (5 minutes)
        )

    def generate(self, prompt: str) -> str:
        try:
            resp = self._llm.complete(prompt)
            return getattr(resp, "text", str(resp)).strip()
        except Exception as e:
            # Debug: print real error in server terminal
            print("[OllamaClient] ERROR:", repr(e))
            raise RuntimeError("Ollama LLM generation failed") from e
        
