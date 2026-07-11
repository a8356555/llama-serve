"""Phase 1 concurrency-sweep harness.

Answers the README proposition's first two numbers — **TTFT and TPOT** — as a
function of concurrency (1 / 4 / 16 / 64 / 256), for one server configuration at
a time. Three server-side knobs are compared by running the *same* sweep against
differently-launched vLLM servers and tagging each row:

    1. continuous batching  on / off   (vLLM --max-num-seqs > 1 vs = 1)
    2. prefix caching        on / off   (vLLM --enable-prefix-caching)
    3. quantization          fp16 / awq / gptq

The harness itself is server-agnostic: it drives an OpenAI-compatible streaming
endpoint and records what it measures. It does NOT launch vLLM or set the knobs
— that happens in `scripts/run_phase1_sweep.sh` on the GPU box. Each sweep run
appends rows to a CSV keyed by the knob config, so a later plotting pass
(`plot_sweep.py`) can draw the on/off comparison curves.

Measurement definitions (full methodology: `docs/phases/phase-1-plan.md`):

    TTFT  — wall-clock from request send to first streamed content token.
    TPOT  — mean inter-token latency of one request = mean(token_deltas_ms).
            Equivalent to (t_last_token - t_first_token) / (n_output_tokens - 1).
            Percentiles are taken over the per-request TPOT population.

Streaming measurement primitives (`_one_streaming_request`, `build_workload`,
`aggregate`, `run_workload`) are reused from `sglang_vs_vllm.py` — this module
adds the concurrency loop, TPOT, and the tagged-row shape.
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx

from inference.bench.sglang_vs_vllm import (
    BenchResult,
    EngineName,
    WorkloadConfig,
    WorkloadName,
    _percentile,
    aggregate,
    build_workload,
    run_workload,
)

# Concurrency ladder (ADR-004 §1, ratified by Alan 2026-07-11). Powers of 4 from
# single-request latency (1) through batching saturation and into the queue-
# collapse regime (256) where the p99 blow-up lives — that regime is itself the
# most valuable segment to measure. If 256 times out on real GPU, the timeout is
# recorded as a finding (errored requests are counted, not silently dropped).
DEFAULT_CONCURRENCY_LEVELS: tuple[int, ...] = (1, 4, 16, 64, 256)

# A concurrency level only produces its claimed load if there are meaningfully
# more *measured* requests than in-flight slots — otherwise peak in-flight is
# capped by the request count, not the semaphore, and the level is fictitious
# (verifier finding #1: default n=200, warmup 20 → 180 measured never fills 256).
# Each level is scaled so measured >= SATURATION_FACTOR * concurrency.
SATURATION_FACTOR: int = 4


def n_requests_for_level(
    base_n_requests: int,
    concurrency: int,
    warmup_requests: int,
    saturation_factor: int = SATURATION_FACTOR,
) -> int:
    """Total requests (incl. warmup) so measured >= saturation_factor * concurrency.

    `base_n_requests` is a floor: small levels keep it (statistical power for p99),
    large levels scale up so peak in-flight can actually reach `concurrency`.
    """
    measured_floor = max(base_n_requests, saturation_factor * concurrency)
    return measured_floor + warmup_requests


@dataclass(frozen=True)
class KnobConfig:
    """Which server-side knob combination produced a sweep row.

    The harness cannot verify these (they are set at vLLM launch time); they are
    provenance labels the operator asserts. `label` is a short human tag used as
    the series name in plots, e.g. "batching_on", "prefix_off", "awq".
    """

    label: str
    batching: str = "on"        # "on" | "off"
    prefix_cache: str = "on"    # "on" | "off"
    quantization: str = "fp16"  # "fp16" | "awq" | "gptq"


@dataclass(frozen=True)
class SweepPoint:
    """One (knob, concurrency) measurement — becomes one CSV row."""

    knob: KnobConfig
    engine: str
    model: str
    workload: str
    concurrency: int
    n_requests: int
    n_success: int
    n_errors: int
    success_rate: float
    ttft_p50_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p99_ms: float
    throughput_tok_s: float
    throughput_req_s: float
    wall_clock_s: float


def tpot_per_request_ms(result: BenchResult) -> float:
    """Mean inter-token latency of a single request, in ms.

    Returns NaN when there are no inter-token deltas (0 or 1 output token, or an
    errored request) — such requests carry no TPOT signal and are excluded from
    percentiles rather than counted as 0.
    """
    if result.error is not None or not result.token_deltas_ms:
        return float("nan")
    return sum(result.token_deltas_ms) / len(result.token_deltas_ms)


def tpot_percentiles(results: list[BenchResult]) -> tuple[float, float]:
    """(p50, p99) of per-request TPOT over requests that produced ≥2 tokens."""
    vals = [
        t
        for t in (tpot_per_request_ms(r) for r in results)
        if t == t  # drop NaN
    ]
    return _percentile(vals, 50), _percentile(vals, 99)


def summarize_point(
    knob: KnobConfig,
    engine: str,
    model: str,
    workload: str,
    concurrency: int,
    n_requests: int,
    results: list[BenchResult],
    wall_clock_s: float,
) -> SweepPoint:
    """Fold one concurrency level's raw results into a SweepPoint."""
    agg = aggregate(results, wall_clock_s)
    tpot_p50, tpot_p99 = tpot_percentiles(results)
    return SweepPoint(
        knob=knob,
        engine=engine,
        model=model,
        workload=workload,
        concurrency=concurrency,
        n_requests=n_requests,
        n_success=agg["n_success"],
        n_errors=agg["n_errors"],
        success_rate=agg["success_rate"],
        ttft_p50_ms=agg["ttft_ms"]["median"],
        ttft_p99_ms=agg["ttft_ms"]["p99"],
        tpot_p50_ms=tpot_p50,
        tpot_p99_ms=tpot_p99,
        throughput_tok_s=agg["throughput"]["tokens_per_s"],
        throughput_req_s=agg["throughput"]["requests_per_s"],
        wall_clock_s=wall_clock_s,
    )


async def run_sweep(
    engine: EngineName,
    base_url: str,
    model: str,
    knob: KnobConfig,
    workload: WorkloadName = "d_shared_prefix_2k",
    n_requests: int = 200,
    concurrency_levels: tuple[int, ...] = DEFAULT_CONCURRENCY_LEVELS,
    warmup_requests: int = 20,
    output_tokens: int = 100,
    seed: int = 0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[SweepPoint]:
    """Run one workload at each concurrency level; return one SweepPoint each.

    Each level rebuilds the workload with the same seed so prompt content is held
    constant across the sweep — concurrency is the only variable. The request
    count is scaled *per level* (`n_requests_for_level`) so high-concurrency tiers
    have enough measured requests to actually reach their in-flight target;
    `n_requests` is the floor. `knob` is attached unchanged to every row as
    provenance. `transport` is forwarded to `run_workload` as a test seam.
    """
    points: list[SweepPoint] = []
    for concurrency in concurrency_levels:
        level_n_requests = n_requests_for_level(n_requests, concurrency, warmup_requests)
        cfg = WorkloadConfig(
            name=workload,
            n_requests=level_n_requests,
            concurrency=concurrency,
            seed=seed,
            warmup_requests=warmup_requests,
            output_tokens=output_tokens,
        )
        requests = build_workload(cfg)
        results, wall_clock_s = await run_workload(
            engine=engine,
            base_url=base_url,
            cfg=cfg,
            requests=requests,
            model=model,
            transport=transport,
        )
        points.append(
            summarize_point(
                knob=knob,
                engine=engine,
                model=model,
                workload=workload,
                concurrency=concurrency,
                n_requests=level_n_requests,
                results=results,
                wall_clock_s=wall_clock_s,
            )
        )
    return points
