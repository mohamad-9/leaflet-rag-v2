from fastapi import FastAPI, Depends
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.deps import get_db
from app.db.init_db import init_db
from app.models.chat import ChatSession, ChatMessage
from app.schemas.chat import MessageCreate

MAX_TURNS = 10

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


@app.get("/sessions/{session_id}/messages")
def list_messages(session_id: str, db: Session = Depends(get_db)):
    s = db.get(ChatSession, session_id)
    if s is None:
        return {"error": "session not found"}

    msgs = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.asc())
        .all()
    )

    return {
        "session_id": session_id,
        "turn_count": s.turn_count,
        "messages": [
            {
                "id": m.id,
                "role": m.role,
                "content": m.content,
                "created_at": m.created_at.isoformat(),
            }
            for m in msgs
        ],
    }


@app.post("/sessions/{session_id}/messages")
def send_message(session_id: str, payload: MessageCreate, db: Session = Depends(get_db)):
    s = db.get(ChatSession, session_id)
    if s is None:
        return {"error": "session not found"}

    # ✅ Turn limit enforcement
    if s.turn_count >= MAX_TURNS:
        return {
            "session_id": session_id,
            "turn_count": s.turn_count,
            "assistant_message": "You have reached the maximum of 10 questions for this session. Please upload a new leaflet to start a new session.",
            "note": "Educational only — not medical advice.",
        }

    user_text = payload.message.strip()
    if not user_text:
        return {"error": "message cannot be empty"}

    # 1) Save user message
    db.add(ChatMessage(session_id=session_id, role="user", content=user_text))
    db.commit()

    # 2) Placeholder assistant reply (we replace with RAG later)
    assistant_text = (
        "I’m ready for RAG in the next steps. For now, I stored your message successfully.\n\n"
        "Educational only — not medical advice."
    )

    # 3) Save assistant message
    db.add(ChatMessage(session_id=session_id, role="assistant", content=assistant_text))

    # 4) Increment turn_count (one Q/A cycle)
    s.turn_count += 1

    db.commit()
    db.refresh(s)

    return {
        "session_id": session_id,
        "turn_count": s.turn_count,
        "assistant_message": assistant_text,
        "note": "Educational only — not medical advice.",
    }
