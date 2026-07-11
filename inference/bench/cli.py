"""CLI for running a single benchmark workload against an engine.

Usage examples:

    # vLLM workload A (random short), 200 reqs, concurrency 16
    python -m inference.bench.cli \\
        --engine vllm \\
        --base-url http://localhost:8000/v1 \\
        --model meta-llama/Llama-3.2-3B-Instruct \\
        --workload a_random_short \\
        --n-requests 200 \\
        --concurrency 16

    # SGLang workload B (RAG-shaped), 3 reseeds
    python -m inference.bench.cli \\
        --engine sglang \\
        --base-url http://localhost:30000/v1 \\
        --model meta-llama/Llama-3.2-3B-Instruct \\
        --workload b_shared_prefix \\
        --n-requests 200 \\
        --concurrency 16 \\
        --reseeds 0 1 2

Output: a JSON dict written to `--output` (or stdout if omitted).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from inference.bench.sglang_vs_vllm import (
    BenchResult,
    WorkloadConfig,
    aggregate,
    build_workload,
    run_workload,
)


async def main(args: argparse.Namespace) -> None:
    primary_cfg = WorkloadConfig(
        name=args.workload,
        n_requests=args.n_requests,
        concurrency=args.concurrency,
        seed=args.reseeds[0],
        warmup_requests=args.warmup,
        output_tokens=args.output_tokens,
    )
    primary_requests = build_workload(primary_cfg)
    primary_results, primary_wall = await run_workload(
        engine=args.engine,
        base_url=args.base_url,
        cfg=primary_cfg,
        requests=primary_requests,
        model=args.model,
    )

    reseed_results: list[list[BenchResult]] = []
    reseed_walls: list[float] = []
    for s in args.reseeds[1:]:
        cfg = WorkloadConfig(
            name=args.workload,
            n_requests=args.n_requests,
            concurrency=args.concurrency,
            seed=s,
            warmup_requests=args.warmup,
            output_tokens=args.output_tokens,
        )
        reqs = build_workload(cfg)
        results, wall = await run_workload(
            engine=args.engine,
            base_url=args.base_url,
            cfg=cfg,
            requests=reqs,
            model=args.model,
        )
        reseed_results.append(results)
        reseed_walls.append(wall)

    # Throughput denominator is the summed wall-clock of every run, not just the
    # primary — reseed runs are sequential (verifier finding #2).
    summary = aggregate(primary_results, primary_wall, reseed_results, reseed_walls)
    summary["engine"] = args.engine
    summary["workload"] = args.workload
    summary["model"] = args.model
    summary["concurrency"] = args.concurrency
    summary["n_reseeds"] = len(args.reseeds)

    # Convert any NaN to null so the output is strict-RFC-8259 JSON.
    out = _nan_safe_dumps(summary)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(out)
        print(f"Saved: {args.output}")
    else:
        print(out)


def _nan_safe_dumps(obj) -> str:
    """`json.dumps` with NaN -> null instead of the invalid `NaN` literal."""
    import math

    def _clean(x):
        if isinstance(x, float) and math.isnan(x):
            return None
        if isinstance(x, dict):
            return {k: _clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_clean(v) for v in x]
        return x

    return json.dumps(_clean(obj), indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--engine", choices=["vllm", "sglang"], required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--workload",
                   choices=["a_random_short", "b_shared_prefix", "c_multi_turn",
                            "d_shared_prefix_2k"],
                   required=True)
    p.add_argument("--n-requests", type=int, default=200)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--reseeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--output-tokens", type=int, default=100)
    p.add_argument("--output", type=Path, help="write JSON to this path")
    asyncio.run(main(p.parse_args()))
