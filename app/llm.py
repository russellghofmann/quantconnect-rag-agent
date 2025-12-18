from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import httpx


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class ChatResult:
    text: str
    usage: Usage


class OpenAICompatClient:
    def __init__(self, base_url: str, api_key: str | None = None, timeout_s: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> ChatResult:
        url = f"{self.base_url}/v1/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        with httpx.Client(timeout=self.timeout_s) as client:
            r = client.post(url, headers=headers, json=payload)

        # If llama.cpp returns an error, surface it clearly
        if r.status_code >= 400:
            raise RuntimeError(f"LLM error {r.status_code}: {r.text}")

        data = r.json()

        # Text extraction: handle both message.content and legacy text
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"LLM response missing choices: {data}")

        c0 = choices[0]
        msg = c0.get("message") or {}
        text = msg.get("content")
        if text is None:
            # some servers use choices[].text
            text = c0.get("text")
        if text is None:
            raise RuntimeError(f"LLM response missing content/text: {data}")

        # Usage is optional in llama.cpp; default to zeros
        usage_obj = data.get("usage") or {}
        usage = Usage(
            prompt_tokens=int(usage_obj.get("prompt_tokens") or 0),
            completion_tokens=int(usage_obj.get("completion_tokens") or 0),
            total_tokens=int(usage_obj.get("total_tokens") or 0),
        )

        return ChatResult(text=str(text), usage=usage)
