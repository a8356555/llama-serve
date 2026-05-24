"""Prefix-aware hash routing.

Goal: route requests sharing a common prompt prefix to the same upstream
replica so vLLM's `--enable-prefix-caching` actually hits in KV cache.

Algorithm: SHA-256 of the first PREFIX_CHARS characters of the prompt, modulo
the number of replicas. Deterministic, stateless, cheap.

References:
- PagedAttention paper §3 (prefix sharing)
- docs/notes/01-paged-attention.md §"Prefix sharing"
"""

from __future__ import annotations

import hashlib

PREFIX_CHARS = 800  # ~200 tokens at the 4-char/token approximation


def select_upstream(prompt: str, replicas: list[str]) -> str:
    """Pick a replica deterministically based on prompt prefix."""
    if not replicas:
        raise ValueError("no replicas configured")
    if len(replicas) == 1:
        return replicas[0]
    prefix = prompt[:PREFIX_CHARS]
    h = int(hashlib.sha256(prefix.encode("utf-8")).hexdigest(), 16)
    return replicas[h % len(replicas)]
