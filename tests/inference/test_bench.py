"""Tests for inference/bench/sglang_vs_vllm.py."""

from __future__ import annotations

import math

import pytest

from inference.bench.sglang_vs_vllm import (
    BenchResult,
    WorkloadConfig,
    _bootstrap_ci,
    _percentile,
    aggregate,
    build_workload,
)


# ---------------- build_workload ----------------


def test_build_workload_a_random_short_size():
    cfg = WorkloadConfig(name="a_random_short", n_requests=50, concurrency=4, seed=1)
    reqs = build_workload(cfg)
    assert len(reqs) == 50
    assert all(r.metadata["workload"] == "a" for r in reqs)
    assert all("Please summarize" in r.prompt for r in reqs)


def test_build_workload_a_deterministic_with_seed():
    cfg1 = WorkloadConfig(name="a_random_short", n_requests=10, concurrency=1, seed=42)
    cfg2 = WorkloadConfig(name="a_random_short", n_requests=10, concurrency=1, seed=42)
    r1 = build_workload(cfg1)
    r2 = build_workload(cfg2)
    assert [r.prompt for r in r1] == [r.prompt for r in r2]


def test_build_workload_a_differs_across_seeds():
    a = build_workload(WorkloadConfig(name="a_random_short", n_requests=10, concurrency=1, seed=1))
    b = build_workload(WorkloadConfig(name="a_random_short", n_requests=10, concurrency=1, seed=2))
    assert [r.prompt for r in a] != [r.prompt for r in b]


def test_build_workload_b_shared_prefix_actually_shared():
    cfg = WorkloadConfig(name="b_shared_prefix", n_requests=20, concurrency=4, seed=1)
    reqs = build_workload(cfg)
    assert len(reqs) == 20
    common_prefix_len = 800  # ~200 tokens of shared system + rag doc
    first_prefix = reqs[0].prompt[:common_prefix_len]
    for r in reqs[1:]:
        assert r.prompt[:common_prefix_len] == first_prefix, "B-workload prefix not shared"


def test_build_workload_c_multi_turn_structure():
    cfg = WorkloadConfig(name="c_multi_turn", n_requests=20, concurrency=4, seed=1)
    reqs = build_workload(cfg)
    assert len(reqs) == 20
    # 5 convos x 4 turns
    by_conv: dict[int, list] = {}
    for r in reqs:
        by_conv.setdefault(r.metadata["conv"], []).append(r.metadata["turn"])
    for conv, turns in by_conv.items():
        assert turns == [0, 1, 2, 3], f"conv {conv} has wrong turn order {turns}"


def test_build_workload_unknown_raises():
    with pytest.raises(ValueError, match="Unknown workload"):
        build_workload(WorkloadConfig(name="z_unknown", n_requests=1, concurrency=1, seed=0))  # type: ignore[arg-type]


# ---------------- _percentile + _bootstrap_ci ----------------


def test_percentile_basic():
    assert _percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50) == 30.0
    assert _percentile([10.0, 20.0, 30.0, 40.0, 50.0], 99) == 50.0


def test_percentile_empty_returns_nan():
    assert math.isnan(_percentile([], 50))


def test_bootstrap_ci_deterministic_with_seed():
    vals = [1.0, 2.0, 3.0, 4.0, 5.0] * 10
    a = _bootstrap_ci(vals, lambda s: sum(s) / len(s), seed=7)
    b = _bootstrap_ci(vals, lambda s: sum(s) / len(s), seed=7)
    assert a == b


def test_bootstrap_ci_brackets_mean():
    vals = [3.0] * 50  # zero variance → CI collapses to point
    lo, hi = _bootstrap_ci(vals, lambda s: sum(s) / len(s))
    assert lo == 3.0 and hi == 3.0


# ---------------- aggregate ----------------


def _result(ttft: float, itl: float = 10.0, tokens: int = 50, total: float = 1000.0,
            err: str | None = None) -> BenchResult:
    return BenchResult(
        request_id="x",
        ttft_ms=ttft,
        itl_median_ms=itl,
        output_tokens=tokens,
        total_latency_ms=total,
        error=err,
    )


def test_aggregate_empty():
    summary = aggregate([], wall_clock_s=10.0)
    assert summary["n_total"] == 0
    assert summary["n_success"] == 0
    assert math.isnan(summary["ttft_ms"]["median"])


def test_aggregate_basic_metrics():
    results = [_result(100.0), _result(200.0), _result(300.0), _result(400.0), _result(500.0)]
    summary = aggregate(results, wall_clock_s=10.0)
    assert summary["n_total"] == 5
    assert summary["n_success"] == 5
    assert summary["n_errors"] == 0
    assert summary["ttft_ms"]["median"] == 300.0
    assert summary["throughput"]["requests_per_s"] == 0.5
    assert summary["throughput"]["tokens_per_s"] == 25.0


def test_aggregate_filters_errors():
    results = [
        _result(100.0),
        _result(float("nan"), err="ConnectError: boom"),
        _result(200.0),
    ]
    summary = aggregate(results, wall_clock_s=2.0)
    assert summary["n_total"] == 3
    assert summary["n_success"] == 2
    assert summary["n_errors"] == 1
    assert summary["success_rate"] == pytest.approx(2 / 3)


def test_aggregate_pools_reseeds():
    primary = [_result(100.0), _result(200.0)]
    reseed1 = [_result(110.0), _result(210.0)]
    reseed2 = [_result(120.0), _result(220.0)]
    summary = aggregate(primary, wall_clock_s=2.0, reseeds=[reseed1, reseed2])
    assert summary["n_total"] == 6
    assert summary["n_success"] == 6
