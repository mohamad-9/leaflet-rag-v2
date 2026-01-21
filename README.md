# leaflet-rag-v2 — Leaflet RAG v2 (FastAPI + LlamaIndex + Postgres)

Educational only — not medical advice.

## Repo structure
- backend/  FastAPI + LlamaIndex + DB
- frontend/ Simple chat UI

## Backend quickstart (Step 1)
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
