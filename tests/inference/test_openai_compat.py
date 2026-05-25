"""Tests for inference/clients/openai_compat.py."""

from __future__ import annotations

import os

import httpx
import pytest

from inference.clients.openai_compat import OpenAICompatClient, _infer_api_key


def test_infer_api_key_self_hosted_returns_dummy():
    assert _infer_api_key("http://localhost:8000/v1") == "dummy"
    assert _infer_api_key("https://my-ngrok.ngrok-free.app/v1") == "dummy"


def test_infer_api_key_openai_requires_env(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        _infer_api_key("https://api.openai.com/v1")


def test_infer_api_key_openai_uses_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert _infer_api_key("https://api.openai.com/v1") == "sk-test"


def test_infer_api_key_gemini_uses_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AI-test")
    assert _infer_api_key("https://generativelanguage.googleapis.com/v1beta/openai") == "AI-test"


def test_client_init_self_hosted_no_key_needed():
    c = OpenAICompatClient(base_url="http://localhost:8000/v1", model="llama")
    assert c.model == "llama"
    assert c._supports_seed is True


def test_client_init_strips_trailing_slash():
    c = OpenAICompatClient(base_url="http://localhost:8000/v1/", model="llama")
    assert c.base_url == "http://localhost:8000/v1"


def test_client_gemini_disables_seed():
    c = OpenAICompatClient(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-2.5-flash",
        api_key="dummy",
    )
    assert c._supports_seed is False


def test_client_explicit_api_key_overrides_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    c = OpenAICompatClient(
        base_url="https://api.openai.com/v1",
        model="gpt-4o-mini",
        api_key="explicit-key",
    )
    # Authorization header should reflect the explicit key.
    auth = c._client.headers.get("authorization")
    assert "explicit-key" in auth


@pytest.mark.asyncio
async def test_generate_against_mock_endpoint():
    """End-to-end smoke test against a mock httpx transport."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = {
            "choices": [
                {"message": {"role": "assistant", "content": "echo response"}, "index": 0}
            ]
        }
        return httpx.Response(200, json=body)

    c = OpenAICompatClient(base_url="http://localhost:8000/v1", model="llama")
    # Swap the http client out for one with a mock transport.
    await c._client.aclose()
    c._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        headers={"Authorization": "Bearer dummy"},
    )
    try:
        response, latency = await c.generate("hi", seed=0)
        assert response == "echo response"
        assert latency > 0
    finally:
        await c.aclose()


@pytest.mark.asyncio
async def test_generate_propagates_seed_for_vllm():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "ok"}, "index": 0}]},
        )

    c = OpenAICompatClient(base_url="http://localhost:8000/v1", model="llama")
    await c._client.aclose()
    c._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        await c.generate("hi", seed=7)
        assert captured["body"]["seed"] == 7
    finally:
        await c.aclose()


@pytest.mark.asyncio
async def test_generate_omits_seed_for_gemini():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "ok"}, "index": 0}]},
        )

    c = OpenAICompatClient(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-2.5-flash",
        api_key="dummy",
    )
    await c._client.aclose()
    c._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        await c.generate("hi", seed=7)
        assert "seed" not in captured["body"]
    finally:
        await c.aclose()


@pytest.mark.asyncio
async def test_generate_defensive_on_null_content():
    """Gemini's OpenAI-compat surface may return content=None for safety blocks."""

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": None}, "index": 0}]},
        )

    c = OpenAICompatClient(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-2.5-flash",
        api_key="dummy",
    )
    await c._client.aclose()
    c._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        content, _ = await c.generate("hi", seed=0)
        assert content == ""
    finally:
        await c.aclose()


@pytest.mark.asyncio
async def test_generate_defensive_on_missing_message():
    """Empty choices / missing message must not crash the client."""

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{}]})

    c = OpenAICompatClient(base_url="http://localhost:8000/v1", model="llama")
    await c._client.aclose()
    c._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        content, _ = await c.generate("hi", seed=0)
        assert content == ""
    finally:
        await c.aclose()


@pytest.mark.asyncio
async def test_client_supports_async_context_manager():
    async with OpenAICompatClient(base_url="http://localhost:8000/v1", model="llama") as c:
        assert c.model == "llama"


def test_hostname_substring_collision_does_not_disable_seed():
    """A misconfigured proxy with 'generativelanguage.googleapis.com' in its path
    must NOT incorrectly disable seed support — hostname matching only."""
    c = OpenAICompatClient(
        base_url="http://my-proxy.example.com/proxy/generativelanguage.googleapis.com/v1",
        model="llama",
    )
    assert c._supports_seed is True


def test_hostname_match_handles_subdomain():
    """Subdomains of openai.com should still trigger env-key lookup."""
    import pytest as _pytest
    with _pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        OpenAICompatClient(base_url="https://eu.api.openai.com/v1", model="gpt-4o")
