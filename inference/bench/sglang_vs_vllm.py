"""W2 Task 13 — SGLang vs vLLM head-to-head benchmark.

Implements the spec in docs/notes/04-w2-sglang-benchmark-spec.md.
Run as: `python -m inference.bench.sglang_vs_vllm --engine {vllm,sglang} --workload {a,b,c} --seed 0`

W2 deliverable: implementation comes during W2 work; this file declares the contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

WorkloadName = Literal["a_random_short", "b_shared_prefix", "c_multi_turn"]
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
    itl_ms: float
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


def build_workload(cfg: WorkloadConfig) -> list[BenchRequest]:
    """Generate requests for a workload. Pinned by seed — reproducible across engines.

    Workload A: random short prompts from a fixed pool.
    Workload B: shared 400-tok system + 100-tok retrieval prefix + 50-tok suffix.
    Workload C: 50 conversations × 4 turns with shared 200-tok system prompt.
    """
    raise NotImplementedError("W2 deliverable")


async def run_workload(
    engine: EngineName,
    base_url: str,
    cfg: WorkloadConfig,
    requests: list[BenchRequest],
) -> list[BenchResult]:
    """Drive `requests` against `base_url` (OpenAI-compat) at `cfg.concurrency`.

    No engine-specific knobs here — both engines must be launched with equivalent
    flags per benchmark spec table. This function only measures.
    """
    raise NotImplementedError("W2 deliverable")


def aggregate(
    results: list[BenchResult],
    reseeds: list[list[BenchResult]],
) -> dict:
    """Return {ttft_median, ttft_p95, ttft_p99, itl_median, throughput_tok_s,
    request_throughput_rps, ttft_p95_ci95_low, ttft_p95_ci95_high, ...}.

    Bootstrap CI: 1000 resamples on per-request latencies pooled across reseeds.
    """
    raise NotImplementedError("W2 deliverable")
