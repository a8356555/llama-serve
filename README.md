# LlamaServe

A production-credible LLM serving reference platform. Companion artifact to [ragq](https://github.com/a8356555/ragq) — ragq is the eval-side OSS tool, LlamaServe is the inference-side reference platform.

## What it covers

- vLLM continuous-batched serving (Llama-3.2-3B fast iteration + Llama-3-8B production-scale parity)
- Eval harness with calibrated LLM-as-judge + statistical rigor + CI auto-rollback
- KServe + HPA on queue depth (W5-6)
- Quantization × per-task × per-size quality drift analysis (W7)
- TensorRT-LLM head-to-head vs vLLM at 7-8B (W8)
- Cost-aware multi-model gateway (LiteLLM fork) with prefix-aware routing + semantic cache (W9)
- OpenTelemetry GenAI semconv + SLO + USE method observability (W10)
- Multi-LoRA scheduling + per-LoRA cost attribution + fairness (W11)

## Quickstart

(populated W2)

## Status

W1 — Inference Core in progress. See `BENCHMARKS.md` for current numbers and `docs/decisions/` for ADRs.
