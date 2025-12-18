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
        text = page.extract_text() or ""
        text = text.strip()

        if not text:
            continue

        yield {
            "page_number": i + 1,
            "text": text
        }

import re

def clean_text(text: str) -> str:
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    # Remove common PDF artifacts (soft hyphens)
    text = text.replace("\u00ad", "")

    return text.strip()

def chunk_page(
    text: str,
    max_chars: int = 2000,
    overlap: int = 200
):
    chunks = []
    start = 0

    while start < len(text):
        end = start + max_chars
        chunk = text[start:end]
        chunks.append(chunk)

        start = end - overlap
        if start < 0:
            start = 0

    return chunks
