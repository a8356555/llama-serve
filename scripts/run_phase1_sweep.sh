#!/usr/bin/env bash
# Phase 1 benchmark orchestration — RUN THIS ON A GPU BOX.
#
# This machine (the dev laptop) has no GPU: nothing here will work locally.
# It launches vLLM with each knob combination, runs one concurrency sweep per
# combination (appending to a single CSV), then plots the comparison curves.
#
# Prereqs on the GPU box:
#   pip install -e '.[serving,viz]'      # vLLM + matplotlib
#   huggingface-cli login                # for the gated Llama weights
#   nvidia-smi                           # confirm a GPU is visible
#
# Cost cap: US$50 total, < US$5 per sweep (SPEC.md Phase 1). Watch the tally.
# If the headline 2k-token workload pushes a single sweep over US$5, fall back to
# a 1k prefix (WORKLOAD + a 1k workload variant) — see docs/phases/phase-1-plan.md.
#
# Concurrency ladder is {1,4,16,64,256} (ADR-004 §1). The 256 level probes the
# queue-collapse regime on purpose; if it times out on this GPU, that timeout is
# a finding — errored requests are counted in the CSV, not dropped.
set -euo pipefail

MODEL="${MODEL:-meta-llama/Llama-3.2-3B-Instruct}"
GPU_LABEL="${GPU_LABEL:-L4}"
BASE_URL="http://localhost:8000/v1"
OUT="results/phase1_sweep.csv"
PORT=8000

# Launch a vLLM server with the given extra flags; wait until /health is up.
start_vllm() {
  local extra_flags="$1"
  echo ">>> starting vLLM: $extra_flags"
  # shellcheck disable=SC2086
  python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" --port "$PORT" $extra_flags &
  VLLM_PID=$!
  for _ in $(seq 1 120); do
    if curl -sf "http://localhost:${PORT}/health" >/dev/null; then
      echo ">>> vLLM ready (pid $VLLM_PID)"; return 0
    fi
    sleep 5
  done
  echo "!!! vLLM did not become ready" >&2
  kill "$VLLM_PID" 2>/dev/null || true
  exit 1
}

stop_vllm() {
  kill "${VLLM_PID:-}" 2>/dev/null || true
  wait "${VLLM_PID:-}" 2>/dev/null || true
}

WORKLOAD="${WORKLOAD:-d_shared_prefix_2k}"  # headline: 2k-token shared prefix (ADR-004 §2)

sweep() {  # sweep <knob-label> <batching> <prefix-cache> <quantization>
  python -m inference.bench.sweep_cli \
    --base-url "$BASE_URL" --model "$MODEL" \
    --workload "$WORKLOAD" \
    --knob-label "$1" --batching "$2" --prefix-cache "$3" --quantization "$4" \
    --gpu "$GPU_LABEL" --out "$OUT"
}

# --- Baseline: batching on, prefix cache on, fp16 -----------------------------
start_vllm "--enable-prefix-caching --max-num-seqs 256"
sweep baseline on on fp16
stop_vllm

# --- Comparison 1: continuous batching OFF (max-num-seqs 1) --------------------
start_vllm "--enable-prefix-caching --max-num-seqs 1"
sweep batching_off off on fp16
stop_vllm

# --- Comparison 2: prefix caching OFF -----------------------------------------
start_vllm "--no-enable-prefix-caching --max-num-seqs 256"
sweep prefix_off on off fp16
stop_vllm

# --- Comparison 3: quantization (AWQ) -----------------------------------------
# Requires an AWQ build of the model in $MODEL_AWQ; skip if unavailable.
if [ -n "${MODEL_AWQ:-}" ]; then
  MODEL="$MODEL_AWQ"
  start_vllm "--enable-prefix-caching --max-num-seqs 256 --quantization awq"
  sweep awq on on awq
  stop_vllm
fi

# --- Optional: 500-tok prefix sensitivity check (ADR-004 §2) -------------------
# Off by default. Set RUN_SENSITIVITY=1 to also sweep the 500-tok workload on the
# baseline config, to a separate CSV — confirms the 2k headline isn't an artifact
# of prefix length.
if [ "${RUN_SENSITIVITY:-0}" = "1" ]; then
  start_vllm "--enable-prefix-caching --max-num-seqs 256"
  WORKLOAD=b_shared_prefix OUT=results/phase1_sensitivity_500.csv \
    python -m inference.bench.sweep_cli \
      --base-url "$BASE_URL" --model "$MODEL" --workload b_shared_prefix \
      --knob-label baseline_500 --batching on --prefix-cache on --quantization fp16 \
      --gpu "$GPU_LABEL" --out results/phase1_sensitivity_500.csv
  stop_vllm
fi

# --- Plot ---------------------------------------------------------------------
python -m inference.bench.plot_sweep --csv "$OUT" --out-dir results/plots
echo ">>> done. CSV: $OUT  plots: results/plots/"
echo ">>> now record GPU spend in docs/BENCHMARKS.md and hand-write FINDINGS Phase 1."
