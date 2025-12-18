from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    score: float
    metadata: dict[str, Any]


def get_collection(persist_dir: Path, name: str) -> Any:
    client = chromadb.PersistentClient(path=str(persist_dir))
    return client.get_or_create_collection(name=name)


def get_embedder(model_name: str = "BAAI/bge-small-en-v1.5") -> SentenceTransformer:
    return SentenceTransformer(model_name)


def retrieve(
    query: str,
    persist_dir: Path,
    collection_name: str = "quantconnect_docs",
    embedding_model: str = "BAAI/bge-small-en-v1.5",
    k: int = 5,
) -> list[RetrievedChunk]:
    persist_dir = persist_dir.resolve()
    collection = get_collection(persist_dir, collection_name)
    embedder = get_embedder(embedding_model)

    qvec = embedder.encode([query], normalize_embeddings=True).tolist()[0]

    res = collection.query(
        query_embeddings=[qvec],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    out: list[RetrievedChunk] = []
    for chunk_id, text, meta, dist in zip(ids, docs, metas, dists):
        # Chroma returns "distance" (lower is better). Convert to a friendly score.
        score = 1.0 / (1.0 + float(dist))
        out.append(RetrievedChunk(chunk_id=chunk_id, text=text, score=score, metadata=meta))

    return out
