"""Generic OpenAI-compatible inference client.

Works with any endpoint that speaks OpenAI's `chat-completions` JSON spec.

Example base_urls:
    vLLM local:       http://localhost:8000/v1
    vLLM via ngrok:   https://xxxx.ngrok-free.app/v1
    LiteLLM proxy:    http://localhost:4000/v1
    OpenAI:           https://api.openai.com/v1
    Gemini (OpenAI):  https://generativelanguage.googleapis.com/v1beta/openai
    Together AI:      https://api.together.xyz/v1

Pass `api_key` explicitly, or rely on these env vars (matched by host):
    OPENAI_API_KEY        for api.openai.com
    GEMINI_API_KEY        for generativelanguage.googleapis.com
    TOGETHER_API_KEY      for api.together.xyz
    ANTHROPIC_API_KEY     for api.anthropic.com

For self-hosted vLLM / SGLang the api_key is sent but ignored — a dummy
value is used automatically if no key is configured.
"""

from __future__ import annotations

import os
import time

import httpx

_ENV_KEY_BY_HOST = {
    "api.openai.com": "OPENAI_API_KEY",
    "generativelanguage.googleapis.com": "GEMINI_API_KEY",
    "api.together.xyz": "TOGETHER_API_KEY",
    "api.anthropic.com": "ANTHROPIC_API_KEY",
}


def _infer_api_key(base_url: str) -> str:
    for host, env_var in _ENV_KEY_BY_HOST.items():
        if host in base_url:
            key = os.environ.get(env_var)
            if not key:
                raise RuntimeError(
                    f"base_url targets {host} but {env_var} is not set in env"
                )
            return key
    return "dummy"  # self-hosted backends don't check


class OpenAICompatClient:
    """Implements `eval.harness.InferenceClient` protocol against any OpenAI-compat HTTP endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_s: float = 60.0,
        max_tokens: int = 200,
        temperature: float = 0.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        # Gemini's OpenAI-compat surface does not honour `seed` at time of writing (2026 Q2).
        self._supports_seed = "generativelanguage.googleapis.com" not in self.base_url

        resolved_key = api_key if api_key is not None else _infer_api_key(self.base_url)
        self._client = httpx.AsyncClient(
            timeout=timeout_s,
            headers={"Authorization": f"Bearer {resolved_key}"},
        )

    async def generate(self, prompt: str, seed: int) -> tuple[str, float]:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self._supports_seed:
            payload["seed"] = seed

        t0 = time.perf_counter()
        resp = await self._client.post(f"{self.base_url}/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        latency_ms = (time.perf_counter() - t0) * 1000
        return data["choices"][0]["message"]["content"], latency_ms

    async def aclose(self) -> None:
        await self._client.aclose()
