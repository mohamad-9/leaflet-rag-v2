from __future__ import annotations

import httpx

from app.core.config import settings
from app.llm.base import LLMClient


class HuggingFaceClient(LLMClient):
    """
    Minimal HF Inference API client.
    We'll refine this later when you choose an exact HF model endpoint behavior.
    """

    def generate(self, prompt: str) -> str:
        if not settings.hf_api_token or not settings.hf_model_id:
            raise RuntimeError("HF_API_TOKEN and HF_MODEL_ID must be set when LLM_PROVIDER=huggingface")

        url = f"https://api-inference.huggingface.co/models/{settings.hf_model_id}"
        headers = {"Authorization": f"Bearer {settings.hf_api_token}"}

        payload = {
            "inputs": prompt,
            "parameters": {"max_new_tokens": 300, "temperature": 0.2},
        }

        with httpx.Client(timeout=60.0) as client:
            r = client.post(url, json=payload, headers=headers)
            r.raise_for_status()
            data = r.json()

        # HF output format varies by model; common format is list[{"generated_text": "..."}]
        if isinstance(data, list) and data and isinstance(data[0], dict) and "generated_text" in data[0]:
            return str(data[0]["generated_text"]).strip()

        return str(data).strip()
