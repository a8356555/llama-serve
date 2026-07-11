"""Tests for inference/bench/sglang_vs_vllm.py."""

from __future__ import annotations

import json
import math

import httpx
import pytest

from inference.bench.sglang_vs_vllm import (
    BenchResult,
    WorkloadConfig,
    _bootstrap_ci,
    _one_streaming_request,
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
    common_prefix_len = 800
    first_prefix = reqs[0].prompt[:common_prefix_len]
    for r in reqs[1:]:
        assert r.prompt[:common_prefix_len] == first_prefix, "B-workload prefix not shared"


def test_build_workload_d_2k_prefix_actually_shared():
    cfg = WorkloadConfig(name="d_shared_prefix_2k", n_requests=20, concurrency=4, seed=1)
    reqs = build_workload(cfg)
    assert len(reqs) == 20
    assert all(r.metadata["workload"] == "d" for r in reqs)
    # ~2000 shared tokens -> at least ~6000 shared chars; check a generous prefix.
    common_prefix_len = 5000
    first_prefix = reqs[0].prompt[:common_prefix_len]
    for r in reqs[1:]:
        assert r.prompt[:common_prefix_len] == first_prefix, "D-workload prefix not shared"


def test_build_workload_d_2k_prefix_longer_than_b_500():
    """The headline 2k workload must have a materially longer shared prefix than
    the 500-tok sensitivity workload — otherwise it isn't the thing it claims."""
    d = build_workload(WorkloadConfig(name="d_shared_prefix_2k", n_requests=4, concurrency=1, seed=1))
    b = build_workload(WorkloadConfig(name="b_shared_prefix", n_requests=4, concurrency=1, seed=1))
    # Compare shared-prefix length by common prefix across the workload's own requests.
    def shared_len(reqs):
        p0 = reqs[0].prompt
        n = len(p0)
        for r in reqs[1:]:
            i = 0
            while i < n and i < len(r.prompt) and r.prompt[i] == p0[i]:
                i += 1
            n = min(n, i)
        return n
    assert shared_len(d) > 2 * shared_len(b), "2k prefix not clearly longer than 500-tok"


def test_build_workload_c_multi_turn_structure():
    cfg = WorkloadConfig(name="c_multi_turn", n_requests=20, concurrency=4, seed=1)
    reqs = build_workload(cfg)
    assert len(reqs) == 20
    by_conv: dict[int, list] = {}
    for r in reqs:
        by_conv.setdefault(r.metadata["conv"], []).append(r.metadata["turn"])
    for conv, turns in by_conv.items():
        assert turns == [0, 1, 2, 3], f"conv {conv} has wrong turn order {turns}"


def test_build_workload_c_history_actually_grows():
    """Workload C should produce monotonically-longer prompts within a conversation."""
    cfg = WorkloadConfig(name="c_multi_turn", n_requests=4, concurrency=1, seed=1)
    reqs = build_workload(cfg)
    lens = [len(r.prompt) for r in reqs]
    # Each subsequent turn carries the previous history + new user message, so length grows.
    for i in range(1, len(lens)):
        assert lens[i] > lens[i - 1], f"turn {i} not longer than {i-1}: {lens}"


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
    vals = [3.0] * 50
    lo, hi = _bootstrap_ci(vals, lambda s: sum(s) / len(s))
    assert lo == 3.0 and hi == 3.0


# ---------------- aggregate ----------------


def _result(
    ttft: float,
    deltas: tuple[float, ...] = (10.0, 10.0, 10.0),
    tokens: int = 50,
    total: float = 1000.0,
    err: str | None = None,
) -> BenchResult:
    return BenchResult(
        request_id="x",
        ttft_ms=ttft,
        token_deltas_ms=deltas,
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
        _result(float("nan"), deltas=(), err="ConnectError: boom"),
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
    summary = aggregate(
        primary, wall_clock_s=2.0, reseeds=[reseed1, reseed2],
        reseed_wall_clocks=[2.0, 2.0],
    )
    assert summary["n_total"] == 6
    assert summary["n_success"] == 6


def test_aggregate_reseed_throughput_uses_summed_wallclock():
    """Pooled token count must divide by the SUMMED wall-clock, not the primary.

    3 sequential runs of 100 tokens over 2s each: honest throughput is
    300 tokens / 6s = 50 tok/s. The old bug divided 300 / 2 = 150 (verifier #2)."""
    primary = [_result(100.0, tokens=100, total=2000.0)]
    r1 = [_result(110.0, tokens=100, total=2000.0)]
    r2 = [_result(120.0, tokens=100, total=2000.0)]
    summary = aggregate(
        primary, wall_clock_s=2.0, reseeds=[r1, r2], reseed_wall_clocks=[2.0, 2.0]
    )
    assert summary["throughput"]["tokens_per_s"] == pytest.approx(50.0)
    assert summary["throughput"]["tokens_per_s"] != pytest.approx(150.0)
    # Request throughput has the same denominator: 3 requests / 6s = 0.5.
    assert summary["throughput"]["requests_per_s"] == pytest.approx(0.5)
    assert summary["wall_clock_s"] == pytest.approx(6.0)


def test_aggregate_reseeds_require_wall_clocks():
    """Passing reseeds without their wall-clocks must fail loud, not silently
    inflate throughput (guards the fix against regression)."""
    with pytest.raises(ValueError, match="reseed_wall_clocks"):
        aggregate([_result(100.0)], wall_clock_s=2.0, reseeds=[[_result(110.0)]])


def test_aggregate_itl_pools_all_token_deltas():
    """ITL percentiles must reflect the population of token deltas, not a median-of-medians."""
    results = [
        _result(100.0, deltas=(5.0, 5.0, 5.0)),       # 3 deltas
        _result(200.0, deltas=(50.0, 50.0, 50.0)),    # 3 deltas at higher latency
    ]
    summary = aggregate(results, wall_clock_s=2.0)
    # Pooled = [5,5,5,50,50,50] → median 27.5 (or 5 or 50 by nearest-rank, NOT 27.5 with our impl).
    # Verify the count is right and the distribution isn't collapsed.
    assert summary["itl_ms"]["n_token_deltas"] == 6
    # Median over the pooled 6 values; with our nearest-rank impl this is value[2] or value[3].
    assert summary["itl_ms"]["median"] in {5.0, 50.0}
    assert summary["itl_ms"]["p95"] == 50.0


# ---------------- streaming path (H1 fix) ----------------


def _sse_handler(chunks: list[dict]):
    """Return a MockTransport handler that emits the given chunks as an SSE stream."""
    body = b""
    for c in chunks:
        body += b"data: " + json.dumps(c).encode() + b"\n\n"
    body += b"data: [DONE]\n\n"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=body,
            headers={"Content-Type": "text/event-stream"},
        )

    return handler


@pytest.mark.asyncio
async def test_streaming_request_parses_sse():
    chunks = [
        {"choices": [{"delta": {"content": "Hello"}}]},
        {"choices": [{"delta": {"content": " world"}}]},
        {"choices": [{"delta": {"content": "!"}}]},
    ]
    transport = httpx.MockTransport(_sse_handler(chunks))
    async with httpx.AsyncClient(transport=transport) as client:
        from inference.bench.sglang_vs_vllm import BenchRequest

        req = BenchRequest(id="t1", prompt="hi", max_tokens=10, metadata={})
        result = await _one_streaming_request(client, "http://fake", req, "model-x")

    assert result.error is None
    assert result.output_tokens == 3
    assert result.ttft_ms == result.ttft_ms  # not NaN
    assert len(result.token_deltas_ms) == 2  # 3 tokens → 2 inter-token deltas


@pytest.mark.asyncio
async def test_streaming_request_handles_done_terminator():
    chunks = [{"choices": [{"delta": {"content": "ok"}}]}]
    transport = httpx.MockTransport(_sse_handler(chunks))
    async with httpx.AsyncClient(transport=transport) as client:
        from inference.bench.sglang_vs_vllm import BenchRequest

        req = BenchRequest(id="t1", prompt="hi", max_tokens=10, metadata={})
        result = await _one_streaming_request(client, "http://fake", req, "model-x")

    assert result.output_tokens == 1
    assert result.error is None


@pytest.mark.asyncio
async def test_streaming_request_skips_malformed_lines():
    """SSE lines that aren't valid JSON must be skipped, not crash the request."""
    body = (
        b"data: {malformed json\n\n"
        b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
        b"data: [DONE]\n\n"
    )

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body, headers={"Content-Type": "text/event-stream"})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        from inference.bench.sglang_vs_vllm import BenchRequest

        req = BenchRequest(id="t1", prompt="hi", max_tokens=10, metadata={})
        result = await _one_streaming_request(client, "http://fake", req, "model-x")

    assert result.output_tokens == 1
    assert result.error is None


@pytest.mark.asyncio
async def test_streaming_request_captures_http_error():
    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        from inference.bench.sglang_vs_vllm import BenchRequest

        req = BenchRequest(id="t1", prompt="hi", max_tokens=10, metadata={})
        result = await _one_streaming_request(client, "http://fake", req, "model-x")

    assert result.error is not None
    assert result.ttft_ms != result.ttft_ms  # NaN


@pytest.mark.asyncio
async def test_streaming_request_sanitises_url_from_error():
    """Error messages must not echo the base_url (could leak query-string secrets)."""
    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "fail"})

    transport = httpx.MockTransport(handler)
    secret_url = "http://internal.example.com/api?token=hunter2"
    async with httpx.AsyncClient(transport=transport) as client:
        from inference.bench.sglang_vs_vllm import BenchRequest

        req = BenchRequest(id="t1", prompt="hi", max_tokens=10, metadata={})
        result = await _one_streaming_request(client, secret_url, req, "model-x")

    assert result.error is not None
    assert secret_url not in result.error
    assert "hunter2" not in result.error
