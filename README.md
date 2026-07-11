# llama-serve

**The three numbers of LLM serving — TTFT, TPOT, $/1M tokens — measured, not
recited.** This repo measures what continuous batching, prefix caching, and
quantization actually do to those numbers, and then asks the harder question:
*"once you quantize, how much did quality drop — and how much should you trust
the eval that told you?"* via a **calibrated** LLM-as-judge.

> **Status (2026-07):** scaffolding + harnesses, unit-tested against mock
> servers. **No GPU benchmark numbers yet.** The benchmark harness is built to
> run on a GPU box with one command per configuration; results land in
> [FINDINGS.md](FINDINGS.md) as they are produced. The full multi-phase plan
> lives in [docs/roadmap.md](docs/roadmap.md) — it is a roadmap, not a status.

[![tests](https://github.com/a8356555/llama-serve/actions/workflows/tests.yml/badge.svg)](https://github.com/a8356555/llama-serve/actions/workflows/tests.yml)

## Main dish vs side dish

vLLM benchmark curves are a red ocean — hundreds of blog posts have drawn the
same lines. Those curves are the **side dish** here: they prove the fundamentals
and ground the cost model. The **main dish** is judge calibration (Phase 2):
*"my judge agrees with human labels only X% of the time and has a systematic
length bias — so what discount belongs on everyone else's uncalibrated eval
numbers?"* That angle is almost unpublished, and it is what the README's first
screen and the eventual writeup are built around.

## What exists today (runs on this machine, no GPU)

- **`inference/`** — an OpenAI-compatible streaming client and a benchmark
  harness that measures TTFT / **TPOT (per-request mean inter-token latency)** /
  throughput. The Phase 1 [concurrency-sweep harness](inference/bench/sweep.py)
  sweeps concurrency 1/4/16/64/256 (the top of the ladder deliberately probes the
  queue-collapse regime) on a 2k-token shared-prefix workload, tagging each row
  with the server knob combination (batching / prefix-cache / quantization) so
  on/off curves plot from one CSV.
- **`eval/`** — an eval harness (bootstrap CIs, paired McNemar regression gate)
  plus the scaffolding for a **calibrated** LLM-as-judge: golden set, calibration
  authoring rules, and a judge-selection pilot. Governed by
  [ADR-002](docs/decisions/ADR-002-judge-vs-heuristic.md) /
  [ADR-003](docs/decisions/ADR-003-judge-calibration.md) /
  [ADR-003b](docs/decisions/ADR-003b-judge-bias-mitigation.md).
- **`gateway/`** — a LiteLLM config + prefix-aware router (unit-tested; not yet
  driven against a live model).
- **`observability/`** — an OTel + ClickHouse + Grafana `docker-compose` stack
  and schema (boots locally; not yet wired to a live serving run).
- **126 unit tests**, all mock-based — no GPU required. The tests specifically
  guard the two ways a benchmark harness silently lies: measuring TTFT from the
  wrong start point, and mis-counting streamed tokens.

## Quickstart (no GPU)

```bash
uv sync                    # or: pip install -e . && pip install pytest pytest-asyncio
uv run pytest tests/ -q    # 126 unit tests, ~3s, no GPU
```

## Running the benchmark on a GPU box (Phase 1)

The harness never launches vLLM and does nothing useful on a CPU-only machine.
On a GPU box, [`scripts/run_phase1_sweep.sh`](scripts/run_phase1_sweep.sh)
documents the full flow: launch vLLM with a given knob combination, run one
sweep, repeat for each configuration, then plot. A single configuration is:

```bash
# after a vLLM server is up on :8000 with the intended knobs
python -m inference.bench.sweep_cli \
    --base-url http://localhost:8000/v1 \
    --model meta-llama/Llama-3.2-3B-Instruct \
    --knob-label batching_on --batching on --prefix-cache on --quantization fp16 \
    --gpu L4 --out results/phase1_sweep.csv

python -m inference.bench.plot_sweep --csv results/phase1_sweep.csv --out-dir results/plots
```

Measurement methodology (TTFT/TPOT definitions, warmup, repeats, variance) is in
[docs/phases/phase-1-plan.md](docs/phases/phase-1-plan.md); the choice of
concurrency ladder and prompt shapes is argued in
[ADR-004](docs/decisions/ADR-004-benchmark-design.md).

## Non-goals

- Not a multi-model routing product; not a fine-tuning project; not chasing
  public leaderboard SOTA.
- KServe/HPA, TensorRT-LLM comparison, multi-LoRA scheduling, semantic cache, and
  8B parity are **backlog**, not current scope — see
  [docs/roadmap.md](docs/roadmap.md).

## Layout

```
inference/    OpenAI-compat client + benchmark harness (sweep + engine A/B)
eval/         eval harness + calibrated-judge scaffolding + golden set
gateway/      LiteLLM config + prefix-aware router
observability/ OTel + ClickHouse + Grafana stack
docs/         SPEC (repo root) · roadmap · phases · decisions (ADRs) · notes
tests/        126 mock-based unit tests (no GPU)
```

Design authority: [SPEC.md](SPEC.md). Numbers + surprises + interpretation:
[FINDINGS.md](FINDINGS.md).
