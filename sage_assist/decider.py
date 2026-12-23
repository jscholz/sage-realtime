"""Chat completions. Messages use OpenAI text and image parts."""
import asyncio
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class Completion:
    text: str
    plain_retry: bool = False
    tool_calls: tuple[dict, ...] = ()


class Decider(Protocol):
    async def complete(self, messages: Sequence[dict], *, schema: dict | None = None,
                       options: dict | None = None, timeout_s: float | None = None) -> Completion:
        """Return the assistant's text, optionally constrained by a JSON schema."""
        ...


@dataclass
class OpenAICompatibleDecider:
    base_url: str
    model: str
    api_key: str | None = field(default=None, repr=False)
    extra: dict | None = None
    api_key_env: str | None = None

    def __post_init__(self):
        if self.api_key_env is not None:
            self.api_key = os.getenv(self.api_key_env)
            if not self.api_key:
                raise ValueError(f"Missing LLM key in environment variable {self.api_key_env!r}")

    async def complete(self, messages: Sequence[dict], *, schema: dict | None = None,
                       options: dict | None = None, timeout_s: float | None = None) -> Completion:
        import httpx

        url = self.base_url.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        body = {**(self.extra or {}), **(options or {}), "model": self.model, "messages": list(messages)}
        if schema:
            body["response_format"] = dict(type="json_schema", json_schema=dict(name="answer", strict=True, schema=schema))
        timeout = timeout_s if timeout_s is not None else 120
        async with asyncio.timeout(timeout), httpx.AsyncClient(headers=headers, timeout=timeout) as client:
            response = await client.post(url, json=body)
            retry = response.status_code == 400 and bool(schema)
            if retry:
                body.pop("response_format")
                body.pop("temperature", None)
                response = await client.post(url, json=body)
            response.raise_for_status()
            message = response.json()["choices"][0]["message"]
            return Completion((message.get("content") or "").strip(), retry, tuple(message.get("tool_calls") or ()))
