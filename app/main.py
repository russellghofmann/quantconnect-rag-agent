from fastapi import FastAPI
from .settings import Settings

app = FastAPI(title="RAG + Constrained Agent Prototype")
settings = Settings()

@app.get("/healthz")
def healthz():
    return {"ok": True, "env": settings.env}

from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel

from .settings import Settings
from .retrieve import retrieve

app = FastAPI(title="RAG + Constrained Agent Prototype")
settings = Settings()


class RetrieveRequest(BaseModel):
    query: str
    k: int = 5
    min_score: float = 0.0


@app.get("/healthz")
def healthz():
    return {"ok": True, "env": settings.env}


@@app.post("/retrieve")
def retrieve_endpoint(req: RetrieveRequest):
    chunks = retrieve(
        query=req.query,
        persist_dir=Path(settings.chroma_persist_dir),
        collection_name=settings.chroma_collection,
        embedding_model=settings.embedding_model,
        k=req.k,
    )

    kept = []
    for c in chunks:
        if c.score < req.min_score:
            continue

        kept.append(
            {
                "chunk_id": c.chunk_id,
                "score": c.score,
                "page": c.metadata.get("page"),
                "source": c.metadata.get("source"),
                "chunk_index": c.metadata.get("chunk_index"),
                "text": c.text,
            }
        )

    return {
        "query": req.query,
        "k": req.k,
        "min_score": req.min_score,
        "returned": len(kept),
        "results": kept,
    }
@app.get("/stats")
def stats():
    from pathlib import Path
    from .retrieve import get_collection

    col = get_collection(Path(settings.chroma_persist_dir), settings.chroma_collection)
    # Chroma supports count()
    return {"collection": settings.chroma_collection, "count": col.count()}
