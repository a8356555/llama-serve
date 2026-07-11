"""W2 Task 13 — SGLang vs vLLM head-to-head benchmark.

Implements the spec in docs/notes/04-w2-sglang-benchmark-spec.md.

Four workloads:
    A. random_short      — random 50-200 tok prompts, no shared structure.
    B. shared_prefix     — fixed 400-tok system + 100-tok retrieval + 50-tok query suffix.
    C. multi_turn        — 50 convos x 4 turns, shared 200-tok system prompt growing per turn.
    D. shared_prefix_2k  — ~2000-tok shared prefix (headline Phase 1 workload; B is the
                           500-tok sensitivity check). See ADR-004 §2.

Metrics emitted: TTFT median/p95/p99 + bootstrap CI, ITL median, output tokens,
total wall-clock, request throughput, success rate. Per-engine, per-workload.
"""

from __future__ import annotations

import asyncio
import json
import random
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import httpx

WorkloadName = Literal[
    "a_random_short", "b_shared_prefix", "c_multi_turn", "d_shared_prefix_2k"
]
EngineName = Literal["vllm", "sglang"]


@dataclass(frozen=True)
class BenchRequest:
    id: str
    prompt: str
    max_tokens: int
    metadata: dict


@dataclass(frozen=True)
class BenchResult:
    request_id: str
    ttft_ms: float
    # Per-token deltas in ms (token_i.t - token_{i-1}.t). Pooled across all
    # successful requests in aggregate() to compute population-level
    # ITL p50/p95/p99 — *not* a median-of-medians, which is statistically wrong.
    token_deltas_ms: tuple[float, ...]
    output_tokens: int
    total_latency_ms: float
    error: str | None


@dataclass(frozen=True)
class WorkloadConfig:
    name: WorkloadName
    n_requests: int
    concurrency: int
    seed: int
    warmup_requests: int = 20
    output_tokens: int = 100
    max_context: int = 4096


# ----------------------------------------------------------------------------
# Workload generation
# ----------------------------------------------------------------------------

# Token-to-char approximation; safe upper bound for English.
def _tokens_to_chars(n_tokens: int) -> int:
    return n_tokens * 4


_NOUNS = ["cat", "system", "model", "request", "engine", "cache", "GPU",
          "memory", "token", "prefix", "scheduler", "kernel", "batch"]
_VERBS = ["analyzes", "processes", "stores", "evicts", "loads", "schedules",
          "computes", "fetches", "preempts", "swaps"]


def _random_textual_prompt(rng: random.Random, target_tokens: int) -> str:
    target_chars = _tokens_to_chars(target_tokens)
    parts: list[str] = []
    while sum(len(p) + 1 for p in parts) < target_chars:
        parts.append(
            f"The {rng.choice(_NOUNS)} {rng.choice(_VERBS)} the {rng.choice(_NOUNS)}."
        )
    text = " ".join(parts)
    return text[:target_chars] + " Please summarize in one sentence."


def _deterministic_filler(seed_text: str, target_tokens: int) -> str:
    """Expand a seed string deterministically to roughly `target_tokens`."""
    rng = random.Random(seed_text)
    return _random_textual_prompt(rng, target_tokens)


_SHARED_SYSTEM_B = (
    "You are a helpful assistant that answers questions about LLM serving. "
    + _deterministic_filler("system_b", 380)
)
_SHARED_RAG_DOC_B = "Retrieved document: " + _deterministic_filler("rag_doc_b", 95)
_SHARED_SYSTEM_C = (
    "You are a helpful assistant. " + _deterministic_filler("system_c", 195)
)
# Headline Phase 1 prefix (~2000 shared tokens): production system prompts / RAG
# contexts are typically 1-4k, and a 3B model's prefill is cheap enough that a
# 500-tok prefix's cache effect can drown in noise (ADR-004 §2, ratified).
_SHARED_SYSTEM_2K = (
    "You are a helpful assistant that answers questions about LLM serving. "
    + _deterministic_filler("system_2k", 1900)
)
_SHARED_RAG_DOC_2K = "Retrieved document: " + _deterministic_filler("rag_doc_2k", 95)


def build_workload(cfg: WorkloadConfig) -> list[BenchRequest]:
    """Generate `cfg.n_requests` requests for the given workload."""
    rng = random.Random(cfg.seed)
    requests: list[BenchRequest] = []

    if cfg.name == "a_random_short":
        for i in range(cfg.n_requests):
            prompt_tokens = rng.randint(50, 200)
            prompt = _random_textual_prompt(rng, prompt_tokens)
            requests.append(BenchRequest(
                id=f"a-{i:04d}",
                prompt=prompt,
                max_tokens=cfg.output_tokens,
                metadata={"workload": "a", "approx_prompt_tokens": prompt_tokens},
            ))

    elif cfg.name == "b_shared_prefix":
        for i in range(cfg.n_requests):
            suffix = _random_textual_prompt(rng, 50)
            prompt = f"{_SHARED_SYSTEM_B}\n\n{_SHARED_RAG_DOC_B}\n\nQuestion: {suffix}"
            requests.append(BenchRequest(
                id=f"b-{i:04d}",
                prompt=prompt,
                max_tokens=cfg.output_tokens,
                metadata={"workload": "b", "approx_shared_tokens": 500},
            ))

    elif cfg.name == "d_shared_prefix_2k":
        for i in range(cfg.n_requests):
            suffix = _random_textual_prompt(rng, 50)
            prompt = f"{_SHARED_SYSTEM_2K}\n\n{_SHARED_RAG_DOC_2K}\n\nQuestion: {suffix}"
            requests.append(BenchRequest(
                id=f"d-{i:04d}",
                prompt=prompt,
                max_tokens=cfg.output_tokens,
                metadata={"workload": "d", "approx_shared_tokens": 2000},
            ))

    elif cfg.name == "c_multi_turn":
        n_convos = max(1, cfg.n_requests // 4)
        for conv in range(n_convos):
            history = _SHARED_SYSTEM_C
            for turn in range(4):
                user_msg = _random_textual_prompt(rng, 100)
                prompt = f"{history}\n\nUser: {user_msg}\nAssistant:"
                requests.append(BenchRequest(
                    id=f"c-{conv:03d}-t{turn}",
                    prompt=prompt,
                    max_tokens=cfg.output_tokens,
                    metadata={"workload": "c", "conv": conv, "turn": turn},
                ))
                # Generate a real ~100-token assistant reply so multi-turn KV
                # cache actually grows per turn (not a literal placeholder).
                fake_reply = _random_textual_prompt(rng, 100)
                history = f"{prompt} {fake_reply}"
    else:
        raise ValueError(f"Unknown workload: {cfg.name}")

    return requests[:cfg.n_requests]


# ----------------------------------------------------------------------------
# Streaming request runner
# ----------------------------------------------------------------------------


async def _one_streaming_request(
    client: httpx.AsyncClient,
    base_url: str,
    req: BenchRequest,
    model: str,
) -> BenchResult:
    """One streamed chat completion; measure TTFT, per-token ITL, total latency."""
    t_start = time.perf_counter()
    ttft_ms: float | None = None
    last_token_t: float | None = None
    itl_deltas_ms: list[float] = []
    output_tokens = 0

    try:
        async with client.stream(
            "POST",
            f"{base_url}/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": req.prompt}],
                "max_tokens": req.max_tokens,
                "temperature": 0.0,
                "stream": True,
            },
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data: "):
                    continue
                payload = line[6:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    now = time.perf_counter()
                    if ttft_ms is None:
                        ttft_ms = (now - t_start) * 1000
                    elif last_token_t is not None:
                        itl_deltas_ms.append((now - last_token_t) * 1000)
                    last_token_t = now
                    output_tokens += 1
        total_ms = (time.perf_counter() - t_start) * 1000
        return BenchResult(
            request_id=req.id,
            ttft_ms=ttft_ms if ttft_ms is not None else float("nan"),
            token_deltas_ms=tuple(itl_deltas_ms),
            output_tokens=output_tokens,
            total_latency_ms=total_ms,
            error=None,
        )
    except Exception as e:
        total_ms = (time.perf_counter() - t_start) * 1000
        # Sanitise error message: strip URLs so query-string secrets don't land in artifacts.
        msg = f"{type(e).__name__}: {str(e)[:200]}"
        msg = msg.replace(base_url, "<redacted-base-url>")
        return BenchResult(
            request_id=req.id,
            ttft_ms=float("nan"),
            token_deltas_ms=(),
            output_tokens=0,
            total_latency_ms=total_ms,
            error=msg,
        )


async def run_workload(
    engine: EngineName,
    base_url: str,
    cfg: WorkloadConfig,
    requests: list[BenchRequest],
    model: str,
    api_key: str = "dummy",
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[list[BenchResult], float]:
    """Drive `requests` against `base_url` at `cfg.concurrency`.

    Returns (results, total_wall_clock_seconds). Wall-clock measured from start
    of first measured request to completion of last (warmup excluded).

    `transport` is a test seam: pass an `httpx.MockTransport` (or a delay-injecting
    async stream) to exercise the timing/counting logic without a live server.
    Defaults to a real transport with connection-level retries.
    """
    sem = asyncio.Semaphore(cfg.concurrency)
    headers = {"Authorization": f"Bearer {api_key}"}

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(connect=10, read=300, write=10, pool=10),
        headers=headers,
        transport=transport or httpx.AsyncHTTPTransport(retries=2),
    ) as client:
        # Warmup is silently degraded only when too few requests to meaningfully split.
        # Cap warmup at n//4 to avoid swallowing the entire dataset.
        effective_warmup = min(cfg.warmup_requests, max(0, len(requests) // 4))
        if cfg.warmup_requests > 0 and effective_warmup < cfg.warmup_requests:
            print(
                f"[{engine}] WARNING: requested warmup={cfg.warmup_requests} "
                f"reduced to {effective_warmup} (n_requests={len(requests)} too small)"
            )
        if effective_warmup > 0:
            warmup = requests[: effective_warmup]
            print(f"[{engine}] Warming up with {len(warmup)} requests...")
            await asyncio.gather(
                *(_one_streaming_request(client, base_url, r, model) for r in warmup),
                return_exceptions=False,
            )
            measured = requests[effective_warmup:]
        else:
            measured = requests

        print(f"[{engine}] Measuring {len(measured)} requests at concurrency={cfg.concurrency}...")

        async def _go(req: BenchRequest) -> BenchResult:
            async with sem:
                return await _one_streaming_request(client, base_url, req, model)

        t0 = time.perf_counter()
        results = await asyncio.gather(*(_go(r) for r in measured))
        wall_clock_s = time.perf_counter() - t0

    return results, wall_clock_s


# ----------------------------------------------------------------------------
# Aggregation
# ----------------------------------------------------------------------------


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = int(round((p / 100) * (len(s) - 1)))
    return s[max(0, min(k, len(s) - 1))]


def _bootstrap_ci(
    values: list[float],
    stat: Callable[[list[float]], float],
    n_resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    n = len(values)
    stats: list[float] = []
    for _ in range(n_resamples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        stats.append(stat(sample))
    stats.sort()
    alpha = (1 - ci) / 2
    lo_idx = int(alpha * n_resamples)
    hi_idx = int((1 - alpha) * n_resamples) - 1
    hi_idx = max(hi_idx, lo_idx)
    return stats[lo_idx], stats[hi_idx]


def aggregate(
    results: list[BenchResult],
    wall_clock_s: float,
    reseeds: list[list[BenchResult]] | None = None,
    reseed_wall_clocks: list[float] | None = None,
) -> dict:
    """Aggregate per-request results into a single dict of metrics.

    Pools `results` + every list in `reseeds` for the latency stats. Throughput
    pools the token/request counts across all runs and divides by the **summed**
    wall-clock: `wall_clock_s + sum(reseed_wall_clocks)`. Dividing pooled counts
    by only the primary `wall_clock_s` inflates throughput by ~len(runs)x — the
    reseed runs are sequential, so their wall-clock must be added to the
    denominator (verifier finding #2).

    To make that inflation impossible to reintroduce silently: if `reseeds` is
    given, `reseed_wall_clocks` is required and must match it in length.
    """
    reseeds = reseeds or []
    if reseeds and (reseed_wall_clocks is None or len(reseed_wall_clocks) != len(reseeds)):
        raise ValueError(
            "reseed_wall_clocks must be provided and match len(reseeds); "
            "throughput needs the summed wall-clock of every pooled run"
        )
    total_wall_s = wall_clock_s + sum(reseed_wall_clocks or [])

    all_runs = [results, *reseeds]
    flat = [r for run in all_runs for r in run]
    success = [
        r for r in flat
        if r.error is None and r.ttft_ms == r.ttft_ms  # not NaN
    ]
    n_errors = len(flat) - len(success)

    ttfts = [r.ttft_ms for r in success]
    # Pool ALL per-token deltas across successful requests so ITL percentiles
    # reflect the population, not a median-of-medians (audit C1 fix).
    pooled_token_deltas: list[float] = []
    for r in success:
        pooled_token_deltas.extend(r.token_deltas_ms)
    output_toks = [r.output_tokens for r in success]
    total_output_tokens = sum(output_toks)

    request_throughput = (len(success) / total_wall_s) if total_wall_s > 0 else 0.0
    token_throughput = (total_output_tokens / total_wall_s) if total_wall_s > 0 else 0.0

    return {
        "n_total": len(flat),
        "n_success": len(success),
        "n_errors": n_errors,
        "success_rate": (len(success) / len(flat)) if flat else 0.0,
        "wall_clock_s": total_wall_s,
        "ttft_ms": {
            "median": _percentile(ttfts, 50),
            "p95": _percentile(ttfts, 95),
            "p99": _percentile(ttfts, 99),
            "p95_ci_95": _bootstrap_ci(ttfts, lambda s: _percentile(s, 95)),
        },
        "itl_ms": {
            "median": _percentile(pooled_token_deltas, 50),
            "p95": _percentile(pooled_token_deltas, 95),
            "p99": _percentile(pooled_token_deltas, 99),
            "n_token_deltas": len(pooled_token_deltas),
        },
        "output_tokens": {
            "mean": statistics.mean(output_toks) if output_toks else 0.0,
            "total": total_output_tokens,
        },
        "throughput": {
            "requests_per_s": request_throughput,
            "tokens_per_s": token_throughput,
        },
    }
