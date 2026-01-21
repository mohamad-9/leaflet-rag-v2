from fastapi import FastAPI, Depends
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.deps import get_db
from app.db.init_db import init_db
from app.models.chat import ChatSession

app = FastAPI(title="leaflet-rag-v2", version="0.1.0")


@app.on_event("startup")
def on_startup():
    init_db()


@app.get("/health")
def health():
    return {"status": "ok", "project": "leaflet-rag-v2"}


@app.get("/config")
def read_config():
    return {
        "llm_provider": settings.llm_provider,
        "ollama_model": settings.ollama_model,
        "hf_model_id": settings.hf_model_id,
        "rag_chunk_size": settings.rag_chunk_size,
        "rag_chunk_overlap": settings.rag_chunk_overlap,
        "rag_top_k": settings.rag_top_k,
        "database_url_hint": settings.database_url.split("@")[-1],
    }


@app.post("/sessions")
def create_session(db: Session = Depends(get_db)):
    s = ChatSession()
    db.add(s)
    db.commit()
    db.refresh(s)
    return {"session_id": s.id, "turn_count": s.turn_count}


@app.get("/sessions/{session_id}")
def get_session(session_id: str, db: Session = Depends(get_db)):
    s = db.get(ChatSession, session_id)
    if s is None:
        return {"error": "session not found"}

    return {
        "session_id": s.id,
        "created_at": s.created_at.isoformat(),
        "turn_count": s.turn_count,
        "leaflet_document_id": s.leaflet_document_id,
    }
