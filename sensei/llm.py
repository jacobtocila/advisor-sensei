"""Minimal async client for Ollama's /api/chat with tool calling."""
from __future__ import annotations

import httpx

DEFAULT_URL = "http://localhost:11434/api/chat"


class LLMError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, model: str, url: str = DEFAULT_URL, think: bool = False,
                 temperature: float = 0.3, timeout: float = 120.0, num_ctx: int = 8192):
        self.model = model
        self.url = url
        self.think = think
        self.temperature = temperature
        self.timeout = timeout
        self.num_ctx = num_ctx  # Ollama defaults to a small context; tool results need room

    async def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """Send one chat request. Returns Ollama's assistant message dict:
        {"role": "assistant", "content": str, "thinking"?: str, "tool_calls"?: [...]}
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": self.think,
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx},
        }
        if tools:
            payload["tools"] = tools
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(self.url, json=payload)
        except httpx.HTTPError as e:
            raise LLMError(f"could not reach Ollama at {self.url} ({e.__class__.__name__}). "
                           "Is `ollama serve` running?") from e
        if resp.status_code != 200:
            raise LLMError(f"Ollama returned {resp.status_code}: {resp.text[:300]}")
        return resp.json().get("message", {}) or {}
