"""Tests for the Phase 1 concurrency-sweep harness.

The load-bearing tests here are the *timing* tests: a mock SSE server injects a
known first-token delay and known inter-token delays, and we assert the harness
recovers them. These specifically guard the two ways this code silently lies:

  1. TTFT timing-start bug — measuring from first token instead of request send
     would report TTFT ~= 0. We inject a 120ms head delay and require TTFT >= 90ms.
  2. Streaming token-count / TPOT bug — miscounting tokens or mis-pairing deltas
     would corrupt TPOT. We inject 40ms gaps and require TPOT to land near 40ms.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path

import httpx
import pytest

from inference.bench.csv_io import CSV_FIELDS, RunMeta, append_points, point_to_row
from inference.bench.plot_sweep import load_sweep, series_for_metric
from inference.bench.sglang_vs_vllm import (
    BenchRequest,
    BenchResult,
    WorkloadConfig,
    _one_streaming_request,
    build_workload,
    run_workload,
)
from inference.bench.sweep import (
    KnobConfig,
    SweepPoint,
    n_requests_for_level,
    run_sweep,
    summarize_point,
    tpot_per_request_ms,
    tpot_percentiles,
)

# ---------------------------------------------------------------------------
# A mock SSE server with controllable timing.
# ---------------------------------------------------------------------------


class _DelayedSSEStream(httpx.AsyncByteStream):
    """Emits SSE frames with a head delay before the first, then inter delays.

    Lets a test assert the harness recovers a known TTFT (head delay) and known
    TPOT (inter delay) — impossible with a plain MockTransport that returns the
    whole body at once.
    """

    def __init__(
        self,
        n_tokens: int,
        pre_delay_s: float,
        inter_delay_s: float,
        role_frame: bool = False,
        finish_frame: bool = False,
    ) -> None:
        self._n_tokens = n_tokens
        self._pre = pre_delay_s
        self._inter = inter_delay_s
        self._role_frame = role_frame
        self._finish_frame = finish_frame

    async def __aiter__(self):
        # Real vLLM streams an opening frame carrying delta.role="assistant" with
        # no content, before any token. TTFT must NOT start on it.
        if self._role_frame:
            yield b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
        for i in range(self._n_tokens):
            await asyncio.sleep(self._pre if i == 0 else self._inter)
            chunk = {"choices": [{"delta": {"content": f"t{i}"}}]}
            yield b"data: " + json.dumps(chunk).encode() + b"\n\n"
        # ...and a closing frame with finish_reason and no content. Not a token.
        if self._finish_frame:
            yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        yield b"data: [DONE]\n\n"

    async def aclose(self) -> None:
        return None


def _delayed_transport(
    n_tokens: int,
    pre_delay_s: float,
    inter_delay_s: float,
    role_frame: bool = False,
    finish_frame: bool = False,
) -> httpx.MockTransport:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_DelayedSSEStream(
                n_tokens, pre_delay_s, inter_delay_s, role_frame, finish_frame
            ),
            headers={"Content-Type": "text/event-stream"},
        )

    return httpx.MockTransport(handler)


class _ConcurrencyTrackingStream(httpx.AsyncByteStream):
    """Records peak simultaneous in-flight streams via a shared state dict.

    Increments a live counter on first iteration, holds the connection open long
    enough that peers overlap, then releases on aclose (when the request context
    exits — the consumer breaks on [DONE] before the generator is exhausted).
    Lets a test assert a concurrency tier's peak in-flight actually reaches the
    tier value (verifier finding #1: the measurement target itself must be tested).
    """

    def __init__(self, state: dict, hold_s: float = 0.05) -> None:
        self._state = state
        self._hold = hold_s
        self._entered = False

    async def __aiter__(self):
        self._state["active"] += 1
        self._entered = True
        self._state["peak"] = max(self._state["peak"], self._state["active"])
        await asyncio.sleep(self._hold)
        yield b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n'
        yield b"data: [DONE]\n\n"

    async def aclose(self) -> None:
        if self._entered:
            self._state["active"] -= 1
            self._entered = False


def _concurrency_transport(state: dict, hold_s: float = 0.05) -> httpx.MockTransport:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_ConcurrencyTrackingStream(state, hold_s),
            headers={"Content-Type": "text/event-stream"},
        )

    return httpx.MockTransport(handler)


# ---------------------------------------------------------------------------
# Timing recovery — the anti-fraud core.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ttft_measured_from_request_send_not_first_token():
    """A 120ms head delay must show up in TTFT. If TTFT were timed from the first
    token, it would be ~0 and this assertion would fail."""
    transport = _delayed_transport(n_tokens=3, pre_delay_s=0.12, inter_delay_s=0.04)
    async with httpx.AsyncClient(transport=transport) as client:
        req = BenchRequest(id="t", prompt="hi", max_tokens=10, metadata={})
        result = await _one_streaming_request(client, "http://mock", req, "m")

    assert result.error is None
    assert result.output_tokens == 3
    assert result.ttft_ms >= 90.0, f"TTFT {result.ttft_ms} too small — start point wrong?"
    assert result.ttft_ms < 500.0


@pytest.mark.asyncio
async def test_tpot_recovers_known_inter_token_delay():
    """Three tokens 40ms apart -> two 40ms deltas -> TPOT ~= 40ms."""
    transport = _delayed_transport(n_tokens=3, pre_delay_s=0.02, inter_delay_s=0.04)
    async with httpx.AsyncClient(transport=transport) as client:
        req = BenchRequest(id="t", prompt="hi", max_tokens=10, metadata={})
        result = await _one_streaming_request(client, "http://mock", req, "m")

    assert len(result.token_deltas_ms) == 2  # 3 tokens -> 2 gaps
    tpot = tpot_per_request_ms(result)
    assert 25.0 <= tpot <= 120.0, f"TPOT {tpot} not near injected 40ms"


@pytest.mark.asyncio
async def test_ttft_ignores_role_and_finish_frames():
    """A role frame arrives immediately (t~0); the first content token after
    100ms. TTFT must land on the content token, and role/finish frames must not
    be counted as output tokens (verifier finding #4)."""
    transport = _delayed_transport(
        n_tokens=3, pre_delay_s=0.10, inter_delay_s=0.02,
        role_frame=True, finish_frame=True,
    )
    async with httpx.AsyncClient(transport=transport) as client:
        req = BenchRequest(id="t", prompt="hi", max_tokens=10, metadata={})
        result = await _one_streaming_request(client, "http://mock", req, "m")

    assert result.error is None
    assert result.output_tokens == 3, "role/finish frames counted as tokens"
    assert result.ttft_ms >= 80.0, f"TTFT {result.ttft_ms} landed on the role frame, not content"


# ---------------------------------------------------------------------------
# Peak in-flight concurrency — the dimension the first review missed.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("concurrency", [1, 4, 8])
async def test_run_workload_peak_in_flight_reaches_tier(concurrency):
    """The measurement target itself: at tier C, peak simultaneous in-flight
    requests must actually reach C. With too few requests it silently caps below
    C (the c=256 bug). n_requests_for_level guarantees enough measured requests."""
    state = {"active": 0, "peak": 0}
    transport = _concurrency_transport(state, hold_s=0.05)
    n = n_requests_for_level(base_n_requests=1, concurrency=concurrency, warmup_requests=0)
    cfg = WorkloadConfig(
        name="a_random_short", n_requests=n, concurrency=concurrency,
        seed=0, warmup_requests=0, output_tokens=10,
    )
    reqs = build_workload(cfg)
    results, _ = await run_workload("vllm", "http://mock", cfg, reqs, "m", transport=transport)

    assert state["peak"] == concurrency, f"peak in-flight {state['peak']} != tier {concurrency}"
    assert state["active"] == 0, "connections not all released"
    assert all(r.error is None for r in results)


def test_n_requests_for_level_saturates_top_tier():
    # c=256 must yield >= 4*256 = 1024 *measured* requests (after warmup).
    n = n_requests_for_level(base_n_requests=200, concurrency=256, warmup_requests=20)
    assert n - 20 >= 4 * 256
    assert n == 1024 + 20
    # Small tiers keep the base floor for p99 statistical power.
    assert n_requests_for_level(200, 1, 20) == 200 + 20
    assert n_requests_for_level(200, 4, 20) == 200 + 20


@pytest.mark.asyncio
async def test_run_sweep_scales_n_requests_per_level():
    """SweepPoint.n_requests must record the scaled per-level count, not the floor,
    so the CSV honestly reflects how many requests each tier ran."""
    transport = _delayed_transport(n_tokens=1, pre_delay_s=0.0, inter_delay_s=0.0)
    points = await run_sweep(
        engine="vllm", base_url="http://mock", model="m", knob=KnobConfig(label="x"),
        workload="a_random_short", n_requests=50, concurrency_levels=(4, 64),
        warmup_requests=0, output_tokens=5, transport=transport,
    )
    by_c = {p.concurrency: p for p in points}
    assert by_c[4].n_requests == 50           # max(50, 4*4) = 50
    assert by_c[64].n_requests == 4 * 64      # max(50, 256) = 256
    assert by_c[64].n_success == 4 * 64       # every scaled request actually ran


# ---------------------------------------------------------------------------
# TPOT unit math.
# ---------------------------------------------------------------------------


def _res(deltas: tuple[float, ...], err: str | None = None) -> BenchResult:
    return BenchResult(
        request_id="x",
        ttft_ms=float("nan") if err else 50.0,
        token_deltas_ms=deltas,
        output_tokens=len(deltas) + 1 if deltas else (0 if err else 1),
        total_latency_ms=100.0,
        error=err,
    )


def test_tpot_per_request_is_mean_of_deltas():
    assert tpot_per_request_ms(_res((10.0, 20.0, 30.0))) == pytest.approx(20.0)


def test_tpot_nan_for_errored_or_single_token():
    assert math.isnan(tpot_per_request_ms(_res((), err="boom")))
    assert math.isnan(tpot_per_request_ms(_res(())))  # 1 token, no deltas


def test_tpot_percentiles_drops_nan_requests():
    results = [_res((10.0, 10.0)), _res((30.0, 30.0)), _res((), err="boom"), _res(())]
    p50, p99 = tpot_percentiles(results)
    # Only the two valid requests (TPOT 10 and 30) count; NaN ones excluded.
    assert p50 in {10.0, 30.0}
    assert p99 == 30.0


def test_tpot_percentiles_all_nan_returns_nan():
    p50, p99 = tpot_percentiles([_res((), err="boom")])
    assert math.isnan(p50) and math.isnan(p99)


# ---------------------------------------------------------------------------
# Sweep end-to-end against the mock server.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_sweep_one_point_per_concurrency_level():
    transport = _delayed_transport(n_tokens=3, pre_delay_s=0.0, inter_delay_s=0.0)
    knob = KnobConfig(label="batching_on")
    points = await run_sweep(
        engine="vllm",
        base_url="http://mock",
        model="m",
        knob=knob,
        workload="a_random_short",
        n_requests=8,
        concurrency_levels=(1, 2, 4),
        warmup_requests=0,
        output_tokens=10,
        transport=transport,
    )

    assert [p.concurrency for p in points] == [1, 2, 4]
    for p in points:
        # Per-level scaling: measured == scaled n_requests, all succeed.
        assert p.n_success == p.n_requests
        assert p.n_errors == 0
        assert p.knob.label == "batching_on"
        # 3 tokens per response -> TTFT recorded, TPOT computable, throughput > 0.
        assert not math.isnan(p.ttft_p50_ms)
        assert p.throughput_tok_s > 0


@pytest.mark.asyncio
async def test_run_sweep_surfaces_server_errors():
    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "down"})

    points = await run_sweep(
        engine="vllm",
        base_url="http://mock",
        model="m",
        knob=KnobConfig(label="x"),
        workload="a_random_short",
        n_requests=4,
        concurrency_levels=(2,),
        warmup_requests=0,
        transport=httpx.MockTransport(handler),
    )
    assert points[0].n_errors == points[0].n_requests
    assert points[0].success_rate == 0.0
    assert math.isnan(points[0].ttft_p50_ms)


# ---------------------------------------------------------------------------
# CSV persistence.
# ---------------------------------------------------------------------------


def _point(label: str, concurrency: int, tpot: float = 12.0) -> SweepPoint:
    return summarize_point(
        knob=KnobConfig(label=label, prefix_cache="off"),
        engine="vllm",
        model="m",
        workload="b_shared_prefix",
        concurrency=concurrency,
        n_requests=10,
        results=[
            BenchResult("a", 100.0, (tpot, tpot), 3, 300.0, None),
            BenchResult("b", 120.0, (tpot, tpot), 3, 320.0, None),
        ],
        wall_clock_s=2.0,
    )


def test_append_points_writes_header_once(tmp_path: Path):
    csv_path = tmp_path / "sweep.csv"
    meta = RunMeta(run_ts="2026-07-11T00:00:00+00:00", gpu="L4", git_sha="abc123")
    append_points(csv_path, [_point("batching_on", 1)], meta)
    append_points(csv_path, [_point("batching_off", 1)], meta)

    lines = csv_path.read_text().splitlines()
    header_count = sum(1 for ln in lines if ln.startswith("run_ts,"))
    assert header_count == 1
    assert lines[0].split(",") == list(CSV_FIELDS)
    # 1 header + 2 data rows.
    assert len(lines) == 3


def test_csv_round_trips_through_pandas(tmp_path: Path):
    csv_path = tmp_path / "sweep.csv"
    meta = RunMeta(run_ts="2026-07-11T00:00:00+00:00", gpu="L4", git_sha="abc123")
    append_points(
        csv_path,
        [_point("batching_on", 1), _point("batching_on", 4), _point("batching_off", 1)],
        meta,
    )
    df = load_sweep(csv_path)
    assert set(df["knob_label"]) == {"batching_on", "batching_off"}
    series = series_for_metric(df, "throughput_tok_s")
    # batching_on has concurrency 1 and 4, sorted ascending.
    assert [c for c, _ in series["batching_on"]] == [1, 4]


def test_point_to_row_emits_blank_for_nan():
    """NaN metrics must serialise as "" so the CSV never carries the literal nan."""
    point = summarize_point(
        knob=KnobConfig(label="x"),
        engine="vllm",
        model="m",
        workload="a_random_short",
        concurrency=1,
        n_requests=1,
        results=[BenchResult("a", float("nan"), (), 0, 10.0, "boom")],
        wall_clock_s=1.0,
    )
    row = point_to_row(point, RunMeta(run_ts="t", gpu="L4"))
    assert row["ttft_p50_ms"] == ""
    assert row["tpot_p50_ms"] == ""


def test_series_for_metric_drops_nan_values(tmp_path: Path):
    csv_path = tmp_path / "sweep.csv"
    meta = RunMeta(run_ts="t", gpu="L4")
    good = _point("x", 1)
    nan_point = summarize_point(
        knob=KnobConfig(label="x"),
        engine="vllm",
        model="m",
        workload="a_random_short",
        concurrency=4,
        n_requests=1,
        results=[BenchResult("a", float("nan"), (), 0, 10.0, "boom")],
        wall_clock_s=1.0,
    )
    append_points(csv_path, [good, nan_point], meta)
    df = load_sweep(csv_path)
    series = series_for_metric(df, "tpot_p50_ms")
    # concurrency=4 had a NaN TPOT and must be absent; only concurrency=1 remains.
    assert [c for c, _ in series["x"]] == [1]


def test_load_sweep_rejects_missing_columns(tmp_path: Path):
    bad = tmp_path / "bad.csv"
    bad.write_text("foo,bar\n1,2\n")
    with pytest.raises(ValueError, match="missing required columns"):
        load_sweep(bad)
