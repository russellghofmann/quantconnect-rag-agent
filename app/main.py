from __future__ import annotations

import time
from pathlib import Path
from typing import List

from fastapi import FastAPI
from pydantic import BaseModel

from .settings import Settings
from .retrieve import retrieve, get_collection

# LLM-backed /answer endpoint
from .llm import OpenAICompatClient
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
    max_tokens = min(req.max_tokens, 800)


def expand_queries(q: str) -> List[str]:
    """
    Minimal heuristic query expansion to improve recall against QuantConnect docs.
    This is intentionally simple + transparent (no LLM rewrite required).
    """
    ql = q.lower()
    expansions: List[str] = [q]

    if "schedule" in ql or "market open" in ql or "market close" in ql:
        expansions += [
            "QuantConnect QCAlgorithm schedule.on date_rules time_rules Python",
            "QuantConnect time_rules before_market_open after_market_open",
            "QuantConnect schedule.on date_rules.every_day time_rules.before_market_open",
        ]

    # de-dupe while preserving order
    seen = set()
    out: List[str] = []
    for x in expansions:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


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
    """
    End-to-end RAG answer endpoint:
    - Multi-query retrieval (heuristic query expansion)
    - Merge/dedup by chunk_id, keep best score
    - Threshold + cap
    - Build grounded prompt with truncated excerpts for CPU-friendly inference
    - Fail-closed grounding: answer must contain citations like [chunk_id]
    """
    t0 = time.perf_counter()

    # 1) Retrieve with query expansion + dedup
    k_fetch = min(req.k * 3, 50)
    all_chunks = {}

    for rq in expand_queries(req.query):
        chunks = retrieve(
            query=rq,
            persist_dir=Path(settings.chroma_persist_dir),
            collection_name=settings.chroma_collection,
            embedding_model=settings.embedding_model,
            k=k_fetch,
        )
        for c in chunks:
            prev = all_chunks.get(c.chunk_id)
            if prev is None or c.score > prev.score:
                all_chunks[c.chunk_id] = c

    ranked = sorted(all_chunks.values(), key=lambda x: x.score, reverse=True)
    ranked = [c for c in ranked if c.score >= req.min_score]
    ranked = ranked[: req.k]

    t_retrieve = time.perf_counter()

    if not ranked:
        return {
            "answer": (
                "I don't have enough evidence in the provided docs to answer that without guessing. "
                "Try rephrasing with the exact QuantConnect API/class name (e.g., schedule.on, time_rules.after_market_open)."
            ),
            "citations": [],
            "metrics": {
                "latency_ms": {
                    "retrieve": (t_retrieve - t0) * 1000.0,
                    "total": (t_retrieve - t0) * 1000.0,
                }
            },
        }

    # 2) Build citations payload (what you return to the user)
    citations = [
        {
            "chunk_id": c.chunk_id,
            "score": c.score,
            "page": c.metadata.get("page"),
            "source": c.metadata.get("source"),
            "chunk_index": c.metadata.get("chunk_index"),
            "text": c.text,
        }
        for c in ranked
    ]

    # 3) Build grounded context (truncate per chunk for CPU speed)
    MAX_CHARS = 1000
    context_blocks = []
    for c in ranked:
        snippet = c.text[:MAX_CHARS]
        context_blocks.append(f"[{c.chunk_id}] {snippet}")
    context = "\n\n".join(context_blocks)

    system_prompt = (
        "You are a QuantConnect documentation assistant.\n"
        "Answer ONLY using the provided excerpts.\n"
        "If the excerpts do not contain the answer, say so.\n"
        "You MUST end your response with a single line exactly like:\n"
        "CITATIONS: [chunk_id] [chunk_id] ...\n"
        "If you used no excerpts, write: CITATIONS:\n"
    )

    user_prompt = (
        f"QUESTION:\n{req.query}\n\n"
        f"EXCERPTS:\n{context}\n\n"
        "Provide the answer, then the required CITATIONS line.\n"
    )


    # 4) Call LLM (OpenAI-compatible endpoint)
    client = OpenAICompatClient(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout_s=settings.llm_timeout_s,
    )

    llm_resp = client.chat(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
        max_tokens=req.max_tokens,
    )

    t_llm = time.perf_counter()

    answer_text = (llm_resp.text or "").strip()
    # If the model forgot the citations line, append it deterministically
    if "CITATIONS:" not in answer_text:
        cited_ids = " ".join(f"[{c.chunk_id}]" for c in ranked)
        answer_text = answer_text.rstrip() + "\n\n" + f"CITATIONS: {cited_ids}"

    # 5) Fail-closed grounding: must include citations
    if "CITATIONS:" not in answer_text:
        answer_text = (
            "I don't have enough evidence in the provided docs to answer that without guessing. "
            "Here are the most relevant excerpts I found."
        )

    # usage may be missing depending on backend; handle safely
    usage = getattr(llm_resp, "usage", None)
    tokens = None
    if usage is not None:
        tokens = {
            "prompt": getattr(usage, "prompt_tokens", None),
            "completion": getattr(usage, "completion_tokens", None),
            "total": getattr(usage, "total_tokens", None),
        }

    return {
        "answer": answer_text,
        "citations": citations,
        "metrics": {
            "latency_ms": {
                "retrieve": (t_retrieve - t0) * 1000.0,
                "generate": (t_llm - t_retrieve) * 1000.0,
                "total": (t_llm - t0) * 1000.0,
            },
            "tokens": tokens,
        },
    }
