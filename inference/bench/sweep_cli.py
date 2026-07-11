"""CLI: run one concurrency sweep against a running endpoint, append to CSV.

Invoke once per server configuration (knob combination). Each invocation drives
concurrency 1/4/16/64/256 and appends 5 rows (one per level) tagged with the knob
you assert. The request count scales per level so the top tiers actually reach
their in-flight target (see `n_requests_for_level`); `--n-requests` is the floor.
Orchestration of the server launches + these invocations lives in
`scripts/run_phase1_sweep.sh`.

Example — batching ON, prefix cache ON, fp16 (the baseline row):

    python -m inference.bench.sweep_cli \\
        --engine vllm \\
        --base-url http://localhost:8000/v1 \\
        --model meta-llama/Llama-3.2-3B-Instruct \\
        --workload d_shared_prefix_2k \\
        --knob-label batching_on --batching on --prefix-cache on --quantization fp16 \\
        --gpu L4 \\
        --out results/phase1_sweep.csv

WARNING: this drives a live GPU inference server. It does not run vLLM for you
and does nothing useful pointed at a CPU-only box.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import UTC, datetime
from pathlib import Path

from inference.bench.csv_io import RunMeta, append_points, git_sha
from inference.bench.sweep import DEFAULT_CONCURRENCY_LEVELS, KnobConfig, run_sweep


async def _main(args: argparse.Namespace) -> None:
    knob = KnobConfig(
        label=args.knob_label,
        batching=args.batching,
        prefix_cache=args.prefix_cache,
        quantization=args.quantization,
    )
    points = await run_sweep(
        engine=args.engine,
        base_url=args.base_url,
        model=args.model,
        knob=knob,
        workload=args.workload,
        n_requests=args.n_requests,
        concurrency_levels=tuple(args.concurrency),
        warmup_requests=args.warmup,
        output_tokens=args.output_tokens,
        seed=args.seed,
    )
    meta = RunMeta(
        run_ts=datetime.now(UTC).isoformat(timespec="seconds"),
        gpu=args.gpu,
        git_sha=git_sha(),
    )
    append_points(args.out, points, meta)
    print(f"Appended {len(points)} rows to {args.out}")
    for p in points:
        print(
            f"  c={p.concurrency:<3} ttft_p50={p.ttft_p50_ms:8.1f}ms "
            f"tpot_p50={p.tpot_p50_ms:6.1f}ms tok/s={p.throughput_tok_s:8.1f} "
            f"ok={p.n_success}/{p.n_requests}"
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--engine", choices=["vllm", "sglang"], default="vllm")
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument(
        "--workload",
        choices=["a_random_short", "b_shared_prefix", "c_multi_turn", "d_shared_prefix_2k"],
        default="d_shared_prefix_2k",
        help="d_shared_prefix_2k = headline 2k-tok shared prefix; "
             "b_shared_prefix = 500-tok sensitivity check",
    )
    p.add_argument("--knob-label", required=True,
                   help="short series name for plots, e.g. batching_on / prefix_off / awq")
    p.add_argument("--batching", choices=["on", "off"], default="on")
    p.add_argument("--prefix-cache", choices=["on", "off"], default="on")
    p.add_argument("--quantization", choices=["fp16", "awq", "gptq"], default="fp16")
    p.add_argument("--gpu", default="unknown", help="GPU label for provenance, e.g. L4 / A10G")
    p.add_argument("--n-requests", type=int, default=200,
                   help="per-level floor; high-concurrency levels scale above this "
                        "so peak in-flight reaches the tier (see n_requests_for_level)")
    p.add_argument("--concurrency", nargs="+", type=int,
                   default=list(DEFAULT_CONCURRENCY_LEVELS))
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--output-tokens", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/phase1_sweep.csv"))
    return p


if __name__ == "__main__":
    asyncio.run(_main(build_parser().parse_args()))
