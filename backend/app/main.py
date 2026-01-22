from fastapi import FastAPI, Depends
from sqlalchemy.orm import Session


from app.rag.inn_index import build_inn_index, query_inn
from app.schemas.inn import INNBuildRequest, INNQueryRequest


from app.core.config import settings
from app.db.deps import get_db
from app.db.init_db import init_db
from app.models.chat import ChatSession, ChatMessage
from app.schemas.chat import MessageCreate
from app.llm.factory import get_llm_client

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

@app.post("/inn/build")
def inn_build(payload: INNBuildRequest):
    msg = build_inn_index(force_rebuild=payload.force_rebuild)
    return {"status": "ok", "message": msg}


@app.post("/inn/query")
def inn_query(payload: INNQueryRequest):
    """
    INN Dictionary RAG:
    - Retrieve evidence from the INN index
    - Use LLM to answer using ONLY that evidence
    - Return citations
    """
    result = query_inn(payload.question)

    # If retrieval found nothing, return not-found
    if not result.citations:
        return {
            "answer": "I couldn’t find that in the provided sources.",
            "citations": [],
            "note": "Educational only — not medical advice.",
        }

    # Build an evidence-only prompt
    citations_block = "\n".join(
        [f"- chunk_id={c.chunk_id}, page={c.page}, score={c.score}" for c in result.citations]
    )

    prompt = (
        "You are an educational assistant.\n"
        "You MUST answer using ONLY the EVIDENCE below.\n"
        "If the evidence does not contain the answer, say exactly:\n"
        "\"I couldn’t find that in the provided sources.\"\n"
        "Always end with: \"Educational only — not medical advice.\"\n\n"
        "EVIDENCE:\n"
        f"{result.answer}\n\n"
        "CITATIONS (for reference):\n"
        f"{citations_block}\n\n"
        "QUESTION:\n"
        f"{payload.question}\n\n"
        "ASSISTANT:"
    )

    # Use your existing provider switch (Ollama now)
    try:
        llm = get_llm_client()
        answer = llm.generate(prompt)
    except Exception:
        answer = "I couldn’t find that in the provided sources.\n\nEducational only — not medical advice."

    if "Educational only — not medical advice." not in answer:
        answer = answer.rstrip() + "\n\nEducational only — not medical advice."

    return {
        "answer": answer,
        "citations": [c.__dict__ for c in result.citations],
        "note": "Educational only — not medical advice.",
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
            "assistant_message": (
                "You have reached the maximum of 10 questions for this session. "
                "Please upload a new leaflet to start a new session."
            ),
            "note": "Educational only — not medical advice.",
        }

    user_text = payload.message.strip()
    if not user_text:
        return {"error": "message cannot be empty"}

    # 1) Save user message
    db.add(ChatMessage(session_id=session_id, role="user", content=user_text))
    db.commit()

    # 2) Build a simple prompt using recent chat context (last 6 messages)
    recent = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.desc())
        .limit(6)
        .all()
    )
    recent = list(reversed(recent))

    conversation = "\n".join([f"{m.role.upper()}: {m.content}" for m in recent])

    system_rules = (
        "You are an educational assistant for medication leaflet Q&A.\n"
        "Rules:\n"
        "- If info is not in provided sources, say: \"I couldn’t find that in the provided sources.\"\n"
        "- Do NOT give medical advice.\n"
        "- Keep answers clear and short.\n"
        "- Always end with: \"Educational only — not medical advice.\"\n"
        "\n"
        "NOTE: Retrieval/citations will be added in the next steps.\n"
    )

    prompt = f"{system_rules}\nConversation so far:\n{conversation}\n\nASSISTANT:"

    # 3) Generate assistant text via selected LLM, fallback safely if it fails
    try:
        llm = get_llm_client()
        assistant_text = llm.generate(prompt)
    except Exception:
        assistant_text = (
            "LLM is not available right now (Ollama not running or config issue). "
            "Your message was saved successfully.\n\nEducational only — not medical advice."
        )

    # Ensure disclaimer is always present
    if "Educational only — not medical advice." not in assistant_text:
        assistant_text = assistant_text.rstrip() + "\n\nEducational only — not medical advice."

    # 4) Save assistant message
    db.add(ChatMessage(session_id=session_id, role="assistant", content=assistant_text))

    # 5) Increment turn_count (one Q/A cycle)
    s.turn_count += 1

    db.commit()
    db.refresh(s)

    return {
        "session_id": session_id,
        "turn_count": s.turn_count,
        "assistant_message": assistant_text,
        "note": "Educational only — not medical advice.",
    }
