from __future__ import annotations

import time
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from .settings import Settings
from .retrieve import retrieve, get_collection

# These imports are for the LLM-backed /answer endpoint
from .llm import OpenAICompatClient
from .prompt import format_context, build_messages
from .grounding import has_citation


app = FastAPI(title="RAG + Constrained Agent Prototype")
settings = Settings()


class RetrieveRequest(BaseModel):
    query: str
    k: int = 5
    min_score: float = 0.0


class AnswerRequest(BaseModel):
    query: str
    k: int = 5
    min_score: float = 0.0
    max_tokens: int = 512


@app.get("/healthz")
def healthz():
    return {"ok": True, "env": settings.env}


@app.get("/stats")
def stats():
    col = get_collection(Path(settings.chroma_persist_dir), settings.chroma_collection)
    return {"collection": settings.chroma_collection, "count": col.count()}


@app.post("/retrieve")
def retrieve_endpoint(req: RetrieveRequest):
    # Fetch more than k, then filter down for stable thresholding
    k_fetch = min(req.k * 3, 50)

    chunks = retrieve(
        query=req.query,
        persist_dir=Path(settings.chroma_persist_dir),
        collection_name=settings.chroma_collection,
        embedding_model=settings.embedding_model,
        k=k_fetch,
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

    kept = kept[: req.k]

    return {
        "query": req.query,
        "k": req.k,
        "min_score": req.min_score,
        "returned": len(kept),
        "results": kept,
    }


@app.post("/answer")
def answer_endpoint(req: AnswerRequest):
    t0 = time.perf_counter()

    # Retrieve
    k_fetch = min(req.k * 3, 50)
    raw = retrieve(
        query=req.query,
        persist_dir=Path(settings.chroma_persist_dir),
        collection_name=settings.chroma_collection,
        embedding_model=settings.embedding_model,
        k=k_fetch,
    )

    kept = []
    for c in raw:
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
    kept = kept[: req.k]

    t_retrieve = time.perf_counter()

    if not kept:
        return {
            "answer": (
                "I don't have enough evidence in the provided docs to answer that. "
                "Can you rephrase or mention the exact QuantConnect class/API you’re using?"
            ),
            "citations": [],
            "metrics": {
                "latency_ms": {
                    "retrieve": (t_retrieve - t0) * 1000.0,
                    "total": (t_retrieve - t0) * 1000.0,
                }
            },
        }

    # Build grounded prompt
    context = format_context(kept)
    messages = build_messages(req.query, context)

    # Call LLM (OpenAI-compatible endpoint)
    client = OpenAICompatClient(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout_s=settings.llm_timeout_s,
    )

    llm_resp = client.chat(
        model=settings.llm_model,
        messages=messages,
        temperature=0.0,
        max_tokens=req.max_tokens,
    )

    t_llm = time.perf_counter()

    answer_text = llm_resp.text.strip()

    # Fail-closed grounding: must include citations
    if not has_citation(answer_text):
        return {
            "answer": (
                "I don't have enough evidence in the provided docs to answer that without guessing. "
                "Here are the most relevant excerpts I found."
            ),
            "citations": kept,
            "metrics": {
                "latency_ms": {
                    "retrieve": (t_retrieve - t0) * 1000.0,
                    "generate": (t_llm - t_retrieve) * 1000.0,
                    "total": (t_llm - t0) * 1000.0,
                },
                "tokens": {
                    "prompt": llm_resp.usage.prompt_tokens,
                    "completion": llm_resp.usage.completion_tokens,
                    "total": llm_resp.usage.total_tokens,
                },
            },
        }

    return {
        "answer": answer_text,
        "citations": kept,
        "metrics": {
            "latency_ms": {
                "retrieve": (t_retrieve - t0) * 1000.0,
                "generate": (t_llm - t_retrieve) * 1000.0,
                "total": (t_llm - t0) * 1000.0,
            },
            "tokens": {
                "prompt": llm_resp.usage.prompt_tokens,
                "completion": llm_resp.usage.completion_tokens,
                "total": llm_resp.usage.total_tokens,
            },
        },
    }
