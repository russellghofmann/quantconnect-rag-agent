from fastapi import FastAPI
from .settings import Settings

app = FastAPI(title="RAG + Constrained Agent Prototype")
settings = Settings()

@app.get("/healthz")
def healthz():
    return {"ok": True, "env": settings.env}
