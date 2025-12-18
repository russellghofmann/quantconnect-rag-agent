from __future__ import annotations

def format_context(chunks: list[dict], max_chars_total: int = 12000) -> str:
    # chunks entries should include page, chunk_index, text
    parts = []
    used = 0

    for c in chunks:
        tag = f"[QC p{c['page']} c{c['chunk_index']}]"
        block = f"{tag}\n{c['text']}\n"
        if used + len(block) > max_chars_total:
            break
        parts.append(block)
        used += len(block)

    return "\n".join(parts)


SYSTEM_PROMPT = """You are a QuantConnect documentation assistant.
Rules:
- Answer ONLY using the provided context.
- If the context does not contain enough information, say: "I don't have enough evidence in the provided docs to answer that." Then ask a specific follow-up question.
- Every factual claim MUST include a citation tag exactly like [QC p#### c#] taken from the context.
- Prefer QuantConnect LEAN Python APIs (QCAlgorithm, self.Schedule / self.schedule, date_rules, time_rules) if multiple frameworks appear.
"""

def build_messages(question: str, context: str) -> list[dict]:
    user = f"""Question:
{question}

Context (use only this):
{context}
"""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
