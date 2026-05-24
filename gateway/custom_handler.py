"""LiteLLM custom proxy handler.

Adds:
- Pre-call: tag each request with `prefix_hash` so observability can correlate
  by shared-prefix bucket. Replica selection itself happens at LiteLLM router
  level (configured in litellm_config.yaml).
- Post-call: record category metadata for cost / quality dashboards.

Optional ragq quality gate is gated on `RAGQ_QUALITY_GATE=1` env so we can
turn it on once ragq Phase 7 publishes its Python wheel.

See docs/decisions/ADR-008 (router policy) and ADR-009 (cache strategy) — TODO.
"""

from __future__ import annotations

import os

from gateway.prefix_router import select_upstream

# LiteLLM's CustomLogger is the documented integration point.
# https://docs.litellm.ai/docs/proxy/call_hooks
try:
    from litellm.integrations.custom_logger import CustomLogger  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover — allows tests / docs without litellm installed
    class CustomLogger:  # type: ignore[no-redef]
        async def async_pre_call_hook(self, *args, **kwargs):  # noqa: D401, ANN
            return kwargs.get("data")

        async def async_post_call_success_hook(self, *args, **kwargs):  # noqa: D401, ANN
            return kwargs.get("response")


# Logical replicas — in production these would be distinct upstream URLs.
# For the W3-4 single-Colab setup we have one replica; the hash is still useful
# for observability (so we can see prefix distribution).
DEFAULT_REPLICAS = os.environ.get(
    "LLAMA_SERVE_REPLICAS",
    "colab-a",
).split(",")


class LlamaServeProxyHandler(CustomLogger):
    """Pre/post hooks for the LlamaServe gateway."""

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        try:
            messages = data.get("messages", [])
            if messages:
                prompt = str(messages[-1].get("content", ""))
                metadata = data.setdefault("metadata", {})
                metadata["prefix_hash"] = select_upstream(prompt, DEFAULT_REPLICAS)
        except Exception:
            # Routing metadata is best-effort; never fail the request because of it.
            pass
        return data

    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        # Optional ragq quality gate.
        if os.environ.get("RAGQ_QUALITY_GATE") == "1":
            await _maybe_ragq_gate(data, response)
        return response


async def _maybe_ragq_gate(data, response) -> None:
    """Hook for ragq runtime quality scoring. Disabled by default until ragq ships pypi."""
    # from ragq import score_response  # ragq Phase 7 deliverable
    # score = score_response(
    #     prompt=data["messages"][-1]["content"],
    #     response=response.choices[0].message.content,
    # )
    # if score < float(os.environ.get("RAGQ_QUALITY_THRESHOLD", "0.6")):
    #     raise Exception("quality_below_threshold")
    return None


# LiteLLM expects a single module-level instance to be referenced from config.
proxy_handler = LlamaServeProxyHandler()
