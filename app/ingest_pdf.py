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
