from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

from pypdf import PdfReader


def extract_pdf_pages(pdf_path: Path) -> Iterator[dict]:
    """
    Yields one dict per page:
    {
        "page_number": int,
        "text": str
    }
    """
    reader = PdfReader(str(pdf_path))

    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if not text:
            continue

        yield {"page_number": i + 1, "text": text}


def clean_text(text: str) -> str:
    # Remove common PDF artifacts (soft hyphens)
    text = text.replace("\u00ad", "")

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def chunk_page(text: str, max_chars: int = 2000, overlap: int = 200) -> list[str]:
    if max_chars <= 0:
        raise ValueError("max_chars must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= max_chars:
        raise ValueError("overlap must be < max_chars to ensure progress")

    chunks: list[str] = []
    start = 0

    while start < len(text):
        end = min(start + max_chars, len(text))
        chunks.append(text[start:end])

        if end == len(text):
            break

        start = end - overlap

    return chunks

def preview_ingestion(pdf_path: Path, max_pages: int = 3) -> None:
    for page in extract_pdf_pages(pdf_path):
        cleaned = clean_text(page["text"])
        chunks = chunk_page(cleaned)

        print(f"\n--- Page {page['page_number']} ---")
        print(f"Chunks: {len(chunks)}")
        print(chunks[0][:500])

        if page["page_number"] >= max_pages:
            break

import hashlib

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

import chromadb

def get_chroma_collection(persist_dir: Path, name: str = "quantconnect_docs"):
    client = chromadb.PersistentClient(path=str(persist_dir))
    return client.get_or_create_collection(name=name)

from sentence_transformers import SentenceTransformer

def get_embedder(model_name: str = "BAAI/bge-small-en-v1.5") -> SentenceTransformer:
    return SentenceTransformer(model_name)

import json

def load_checkpoint(path: Path) -> int:
    if not path.exists():
        return 0
    data = json.loads(path.read_text(encoding="utf-8"))
    return int(data.get("last_page", 0))

def save_checkpoint(path: Path, last_page: int) -> None:
    path.write_text(json.dumps({"last_page": last_page}, indent=2), encoding="utf-8")

from tqdm import tqdm

def ingest_pdf_to_chroma(
    pdf_path: Path,
    persist_dir: Path,
    collection_name: str = "quantconnect_docs",
    embedding_model: str = "BAAI/bge-small-en-v1.5",
    max_chars: int = 2000,
    overlap: int = 200,
    batch_size: int = 64,
) -> None:
    pdf_path = pdf_path.resolve()
    persist_dir = persist_dir.resolve()
    persist_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = persist_dir / "ingest_checkpoint.json"
    last_done_page = load_checkpoint(checkpoint_path)

    doc_id = sha256_file(pdf_path)
    collection = get_chroma_collection(persist_dir, name=collection_name)
    embedder = get_embedder(embedding_model)

    # buffers for batching
    ids: list[str] = []
    docs: list[str] = []
    metas: list[dict] = []

    pages_iter = extract_pdf_pages(pdf_path)
    for page in tqdm(pages_iter, desc="Ingesting pages"):
        page_num = page["page_number"]
        if page_num <= last_done_page:
            continue

        cleaned = clean_text(page["text"])
        chunks = chunk_page(cleaned, max_chars=max_chars, overlap=overlap)

        for chunk_index, chunk_text in enumerate(chunks):
            chunk_id = f"{doc_id}:p{page_num}:c{chunk_index}"
            ids.append(chunk_id)
            docs.append(chunk_text)
            metas.append({
                "source": str(pdf_path),
                "doc_id": doc_id,
                "page": page_num,
                "chunk_index": chunk_index,
            })

            if len(ids) >= batch_size:
                vectors = embedder.encode(docs, normalize_embeddings=True).tolist()
                collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=vectors)
                ids.clear(); docs.clear(); metas.clear()

        # checkpoint at page granularity (safe + fast)
        save_checkpoint(checkpoint_path, page_num)

    # flush remainder
    if ids:
        vectors = embedder.encode(docs, normalize_embeddings=True).tolist()
        collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=vectors)
        ids.clear(); docs.clear(); metas.clear()

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--persist-dir", type=Path, default=Path("./chroma"))
    parser.add_argument("--collection", type=str, default="quantconnect_docs")
    parser.add_argument("--model", type=str, default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--max-chars", type=int, default=2000)
    parser.add_argument("--overlap", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    ingest_pdf_to_chroma(
        pdf_path=args.pdf,
        persist_dir=args.persist_dir,
        collection_name=args.collection,
        embedding_model=args.model,
        max_chars=args.max_chars,
        overlap=args.overlap,
        batch_size=args.batch_size,
    )
