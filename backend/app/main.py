from fastapi import FastAPI

from app.core.config import settings

app = FastAPI(title="leaflet-rag-v2", version="0.1.0")


@app.get("/health")
def health():
    return {"status": "ok", "project": "leaflet-rag-v2"}


@app.get("/config")
def read_config():
    """
    Safe config view for debugging.

    We DO NOT return secrets like HF_API_TOKEN.
    """
    return {
        "llm_provider": settings.llm_provider,
        "ollama_model": settings.ollama_model,
        "hf_model_id": settings.hf_model_id,
        "rag_chunk_size": settings.rag_chunk_size,
        "rag_chunk_overlap": settings.rag_chunk_overlap,
        "rag_top_k": settings.rag_top_k,
        "database_url_hint": settings.database_url.split("@")[-1],  # hide user/pass
    }
