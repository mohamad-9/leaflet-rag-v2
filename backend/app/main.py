from fastapi import FastAPI

app = FastAPI(title="leaflet-rag-v2", version="0.1.0")


@app.get("/health")
def health():
    return {"status": "ok", "project": "leaflet-rag-v2"}
