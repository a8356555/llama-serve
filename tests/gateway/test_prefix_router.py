"""Tests for gateway/prefix_router.py."""

from __future__ import annotations

import pytest

from gateway.prefix_router import select_upstream


def test_select_upstream_empty_replicas_raises():
    with pytest.raises(ValueError, match="no replicas"):
        select_upstream("any prompt", [])


def test_select_upstream_single_replica_returns_it():
    assert select_upstream("any prompt", ["only-one"]) == "only-one"


def test_select_upstream_deterministic():
    replicas = ["a", "b", "c"]
    out1 = select_upstream("identical prompt content", replicas)
    out2 = select_upstream("identical prompt content", replicas)
    assert out1 == out2


def test_select_upstream_shared_prefix_routes_same():
    """Two requests with the same 800-char prefix must route together."""
    common = "SYSTEM PROMPT " + ("x" * 1000)
    p1 = common + " user query one"
    p2 = common + " user query TWO (different suffix)"
    replicas = ["r1", "r2", "r3", "r4"]
    assert select_upstream(p1, replicas) == select_upstream(p2, replicas)


def test_select_upstream_different_prefix_can_route_differently():
    """Different prefixes should distribute across replicas (probabilistically)."""
    replicas = ["r1", "r2", "r3", "r4"]
    seen = set()
    for i in range(100):
        prompt = f"completely different prefix number {i} " + ("x" * 800)
        seen.add(select_upstream(prompt, replicas))
    # Hash is well-distributed; over 100 trials we should hit > 1 replica.
    assert len(seen) > 1
