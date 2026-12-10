"""Pluggable OpenAI-compatible LLM client (env-only config, mandatory PII-redacted input)."""

from __future__ import annotations

from typing import List, Optional
import httpx

from .pii import redact_pii


class PluggableLLMClient:
    """Calls any OpenAI-compatible /v1/chat/completions endpoint when configured; offline $0 mode otherwise."""

    def __init__(
        self,
        base_url: str = "",
        api_key: str = "",
        model: str = "deepseek-chat",
        timeout_sec: float = 20.0,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_sec = timeout_sec
        self._transport = transport

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url and self.api_key)

    def build_messages(self, query: str, context_blocks: List[str]) -> List[dict]:
        """Defense-in-depth: re-run PII redaction before assembling outbound LLM payload."""
        safe_query, _ = redact_pii(query)
        safe_blocks = [redact_pii(b)[0] for b in context_blocks]
        system_prompt = (
            "You are a private enterprise policy assistant. Answer strictly from the provided "
            "context blocks and preserve exact [doc §section] citations. Never invent figures."
        )
        user_prompt = (
            "Context:\n"
            + "\n\n".join(safe_blocks)
            + f"\n\nQuestion:\n{safe_query}\n\nRespond concisely with exact citations."
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def synthesize_answer(self, query: str, context_blocks: List[str]) -> str:
        if not self.is_configured:
            raise RuntimeError("LLM client is not configured (offline extractive mode active)")
        messages = self.build_messages(query, context_blocks)
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": messages,
        }
        with httpx.Client(timeout=self.timeout_sec, transport=self._transport) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return str(data["choices"][0]["message"]["content"]).strip()
