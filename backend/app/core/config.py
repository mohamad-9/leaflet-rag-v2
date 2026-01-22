from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Typed settings for leaflet-rag-v2.

    Mental model:
    - This class reads environment variables (and backend/.env).
    - It converts them into Python types (int, str, etc.).
    - If something is missing or invalid, we find out early.
    """

    # Database
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/leaflet_rag_v2"

    # LLM routing
    llm_provider: str = "ollama"  # ollama | huggingface
    # Ollama
    ollama_model: str = "llama3.1"
    ollama_base_url: str = "http://127.0.0.1:11434"


    



    # Hugging Face
    hf_model_id: str = ""
    hf_api_token: str = ""

    # RAG knobs
    rag_chunk_size: int = 800
    rag_chunk_overlap: int = 120
    rag_top_k: int = 4

    # Tell pydantic-settings where to load .env from
    model_config = SettingsConfigDict(
        env_file=".env",          # <-- backend/.env (because we run from backend/)
        env_prefix="",            # no prefix, so DATABASE_URL maps directly
        case_sensitive=False,     # allow DATABASE_URL or database_url
        extra="ignore",
    )


settings = Settings()
