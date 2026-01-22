from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict

# pylint: disable=too-few-public-methods
class Settings(BaseSettings): # type: ignore[misc]
    """
    Typed settings for leaflet-rag-v2.

    Mental model:
    - This class reads environment variables (and backend/.env).
    - It converts them into Python types (int, str, etc.).
    - If something is missing or invalid, we find out early.
    """

    # Database
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/leaflet_rag_v2" # SQLAlchemy connection string

    # LLM routing
    llm_provider: str = "ollama"  # ollama | huggingface
    # Ollama
    ollama_model: str = "llama3.1" # Ollama model name
    ollama_base_url: str = "http://127.0.0.1:11434" # Ollama API base URL

    #Ollama clude settings (if using Ollama Cloud)
    ollama_cloud_api_key: str = "" # Your Ollama Cloud API key, if needed
    ollama_cloud_base_url: str = "https://api.ollama.com" # Ollama Cloud API base URL
    
    





    



    # Hugging Face
    hf_model_id: str = "" # e.g., "meta-llama/Llama-3-7B-Instruct-GGML"
    hf_api_token: str = ""# Your Hugging Face API token, if needed

    # RAG knobs
    rag_chunk_size: int = 800 # in characters
    rag_chunk_overlap: int = 120 # in characters
    rag_top_k: int = 4 # number of top relevant documents to retrieve

    # RAG INN-specific settings
    rag_min_score: float = 0.55 # Minimum similarity score to consider a document relevant
    inn_pdf_path: str = "data/inn/INN_scientific_names_reference_v1.pdf" # Path to the INN PDF file
    inn_index_dir: str = "storage/inn"# Directory to store the INN vector index
    ollama_embed_model: str = "nomic-embed-text"# Ollama embedding model name

    # Tell pydantic-settings where to load .env from
    model_config = SettingsConfigDict(
        env_file=".env",          # <-- backend/.env (because we run from backend/)
        env_prefix="",            # no prefix, so DATABASE_URL maps directly
        case_sensitive=False,     # allow DATABASE_URL or database_url
        extra="ignore",
    )


settings = Settings() # type: ignore[assignment]
"""The global settings object for leaflet-rag-v2."""
# Usage:
#   from app.core.config import settings
#   db_url = settings.database_url  
#   chunk_size = settings.rag_chunk_size
#   etc.
# Note: settings are frozen after first access.
# This ensures consistent behavior throughout the app lifecycle.
# If you change environment variables, restart the app to pick up changes.
# See https://pydantic.dev/latest/usage/settings/
# for more details.
# pylint: enable=too-few-public-methods
# End of file

