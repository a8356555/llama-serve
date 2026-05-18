# ADR-001: vLLM as primary engine; dual-model (3B + 8B) benchmark strategy

- **Date:** 2026-05-18
- **Status:** Accepted
- **Anchor spec:** `interview/docs/superpowers/specs/2026-05-14-llamaserve-aplus-design.md` §5 (W1-2), §13.1 resolved decisions
- **Source notes:** `docs/notes/01-paged-attention.md` §"What this means for ADR-001"; `docs/notes/02-related-work-survey.md` §1, §6, §7
- **Supersedes:** —
- **Revisit gate:** W2 Task 13 SGLang benchmark; W7 8B burn rate review

## Context

Two coupled choices gate every downstream week:

1. **Engine.** vLLM or SGLang as the reference inference engine.
2. **Model.** Single Llama-3.2-3B (cost-optimal) or dual 3B + Llama-3-8B (production-parity).

Constraints: NT$10-15K total GPU cash cap, 18-week solo timeline, interview audience across NVIDIA TW / MediaTek AI Infra / Google Cloud AI TW / Anthropic Tokyo / Cresta / Together-Fireworks / Anyscale-BentoML-Modal. All five differentiator weeks (W3-4 eval, W7 quantization, W8 TRT-LLM, W9 gateway, W11 multi-LoRA) presume a stable reference engine and benchmark-able scale.

## Decision

**Engine: vLLM as primary across W1-W18.** SGLang is benchmarked once in W2 Task 13 (Llama-3.2-3B on Colab) to ground ADR-grade comparison in real numbers — no migration, no dual-engine maintenance.

**Model: dual-model.** Llama-3.2-3B on Colab Pro+ (T4 / L4 / A10) for daily iteration; Llama-3-8B on burst-rented A10/L40 at five checkpoints — W1-2 baseline, W5-6 mixed-size K8s scheduling, W7 quantization matrix, W8 TRT-LLM head-to-head, W11 multi-LoRA. Target ≤70 hr 8B GPU time across the project (~NT$2-4K of the cash budget).

## Alternatives Considered

**SGLang as primary.** RadixAttention auto-prefix-shares across **all** in-flight requests via a radix tree (Zheng et al., 2024), supersetting vLLM's block-level `--enable-prefix-caching`. Materially wins on repeat-prefix workloads (RAG with shared retrievers, multi-turn chat with system prompts). **Rejected:** vLLM ecosystem dominance in 2026 — NVIDIA NIM uses vLLM-like kernels, Ray Serve LLM has first-class vLLM integration, every Helm chart for self-host LLM defaults to vLLM. W8 TRT-LLM head-to-head and W9 LiteLLM gateway both compose more cleanly on vLLM's mature OpenAI-compat surface. Single-engineer maintenance burden of two engines outweighs the RadixAttention upside given LlamaServe is a reference platform, not a RAG-specialised product. SGLang numbers captured in W2 Task 13 give the ADR comparison without ongoing tax.

**3B-only (cost-minimised).** Saves NT$2-4K of A10 burst time. **Rejected:** reads as toy-scale to AI-infra interview panels (Anthropic / NVIDIA / MediaTek production teams routinely benchmark at 7B+). Per-task × per-size quantization analysis (W7, differentiator #1 of the quant matrix) and multi-LoRA fairness work (W11, differentiator #4 overall) are materially weaker without 8B numbers. Precludes W5-6 mixed model-size K8s scheduling, a senior-IC signal absent from single-model setups.

**8B-only (production-faithful).** Iteration speed collapses on Colab Pro+ T4/L4 at 8B. 18-week solo timeline becomes infeasible at realistic spend. **Rejected.**

**vAttention or Mooncake-style disaggregated engine as primary.** Architecturally interesting but out of scope per A+ §3 (single-replica through W11; disaggregation belongs in ROADMAP). vAttention noted in ADR-001 follow-up territory as vLLM migrates toward CUDA-VM-backed KV through 2025-26.

## Consequences

**Positive.**
- W3-W11 differentiator weeks rest on one stable reference engine; W2 SGLang benchmark still produces ADR-grade comparison data.
- Dual-model emits two-row scaling tables (3B / 8B) at every benchmark checkpoint — reads as scaling-aware to interview panels.
- vLLM's OpenAI-compat surface composes cleanly with the W9 LiteLLM fork; SGLang would require gateway adapter work.
- vLLM KServe + Helm + Ray Serve integration paths are documented upstream, de-risking W5-6.
- Dual-model unlocks W5-6 mixed model-size scheduling as a distinct K8s story — uncommon in tutorial-grade portfolios.

**Negative / risks.**
- If W11 multi-LoRA workloads skew prefix-heavy (RAG-shaped), SGLang's RadixAttention may out-throughput vLLM materially. **Mitigation:** W11 reports W2 RadixAttention measurements alongside vLLM numbers; gap framed as roadmap item, not silently lost.
- 8B burst time must stay ≤70 hr / NT$4K. **Mitigation:** weekly tally in `docs/BENCHMARKS.md`; if W7 alone consumes >25 hr, downgrade W11 8B-base to 3B-base and document the cost choice in W11 ADR.
- vLLM is migrating to vAttention-style CUDA-VM backends through 2025-26 (Prabhu et al., 2024). **Mitigation:** follow-up ADR-001b when vLLM defaults change; current ADR explicitly time-boxes its assumptions to the 2026 W1 vLLM release line.

**Validation gates.**
- **W2 Task 13:** SGLang 3B benchmark produces TTFT / throughput / prefix-cache hit-rate within 1 day of work. **Reopen this ADR before W5-6** if SGLang shows >40% TTFT win on RAG-shaped prompts.
- **End of W7:** if cumulative 8B burst time >40 hr (over half the 70 hr budget with 3 checkpoints still ahead), reopen the model strategy section and revise W8 / W11 to 3B-base.

## References

- Kwon et al., *PagedAttention*, SOSP 2023 — arXiv:2309.06180
- Zheng et al., *SGLang / RadixAttention*, 2024 — arXiv:2312.07104
- Agrawal et al., *Sarathi-Serve*, OSDI 2024 — arXiv:2403.02310 (chunked prefill assumed ON in both engines)
- Prabhu et al., *vAttention*, 2024 — arXiv:2405.04437 (follow-up trigger)
