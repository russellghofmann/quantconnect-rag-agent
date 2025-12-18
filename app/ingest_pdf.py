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
