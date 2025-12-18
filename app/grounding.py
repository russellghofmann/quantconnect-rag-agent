import re

CITATION_RE = re.compile(r"\[QC p\d+ c\d+\]")

def has_citation(text: str) -> bool:
    return CITATION_RE.search(text) is not None
