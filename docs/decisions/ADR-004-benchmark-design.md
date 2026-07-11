# ADR-004: Benchmark design — concurrency ladder, prompt shapes, TPOT definition

- **Date:** 2026-07-11
- **Status:** **Proposed** — decision + rationale to be ratified by Alan (see §Decision, TODO)
- **Anchor spec:** `SPEC.md` §Phase 1; ADR item ③ ("benchmark 設計：為什麼這些併發檔位/prompt 形狀")
- **Relates to:** ADR-001 (engine/model), ADR-002/003/003b (judge — the quality half of the quantization story)
- **Revisit gate:** after the first Phase 1 run, if the ladder or prompt set proves to miss the regime that matters

## Context

Phase 1 must measure TTFT / TPOT / throughput under three server-knob
comparisons. Three design choices shape every number and every plot, and each is
defensible in more than one direction — so they belong in an ADR rather than
being silently baked into the harness:

1. **Which concurrency levels to sweep.**
2. **Which prompt shapes (workloads) to measure.**
3. **How to define TPOT** (several conventions exist and disagree numerically).

The harness has been built to a **conservative default** for each so Phase 1 is
not blocked; this ADR records the options and flags the default in red for Alan
to ratify or override.

## Decision

`TODO(Alan)`: ratify or revise the three defaults below. Each currently reflects
the conservative choice the harness ships with; none is load-bearing enough to
block the first run, but each changes how the curves read.

### 1. Concurrency ladder — **default: {1, 4, 16, 64} (geometric, ×4)**

Powers of 4 span the three regimes in four points: `1` = single-request latency
floor (no batching benefit), `4`–`16` = the knee where continuous batching
starts trading TTFT tail for throughput, `64` = batch-saturation / queue-buildup.
A geometric ladder resolves the knee better per data point than a linear sweep
and keeps GPU spend inside the US$5/run cap.

- **Alternative — linear {1,8,16,32,48,64}:** smoother curve, ~1.5× the GPU time
  and cost, marginal extra insight once the knee is located. Rejected by default.
- **Alternative — push to 256+:** exposes hard saturation / preemption but risks
  OOM on a 3B/L4 and burns budget; **backlog**, add only if 64 hasn't saturated.

### 2. Prompt shapes — **default: reuse the existing A/B/C workloads, headline on B**

The repo already has three seeded, reproducible workloads
(`inference/bench/sglang_vs_vllm.py`): **A** random short (50–200 tok, no shared
structure), **B** shared-prefix (~500-tok shared system+RAG prefix + varied
suffix), **C** multi-turn (growing shared history). Phase 1 headlines on **B**
because prefix caching only has an effect when a long prefix is shared — B is the
workload that makes the prefix-cache on/off comparison mean anything. A is the
control (no shared structure → prefix cache should do ~nothing, a useful null).

- **Alternative — a single synthetic fixed-length prompt:** simpler, but then the
  prefix-cache knob has nothing to bite on and one of the three comparisons
  becomes untestable. Rejected.
- **Open question (Alan):** is a ~500-tok shared prefix "long enough" to be
  representative of production RAG/system-prompt sizes, or should B grow to
  1–2k tokens? Larger prefixes amplify the cache effect but cost more per run.

### 3. TPOT definition — **default: per-request mean inter-token latency**

TPOT per request = `mean(token_deltas_ms)` =
`(t_last − t_first) / (n_output − 1)`; percentiles taken over the per-request
population. This is the operator-facing "how fast does each user's stream feel"
number.

- **Alternative — pooled inter-token deltas across all requests** (as the
  engine-A/B ITL aggregator does): better for a distributional view of token
  cadence, worse as a per-user SLO. Both are computed in the codebase; the sweep
  reports the per-request version. Flagged so the two TPOT/ITL numbers are not
  confused when read side by side.
- **Note:** vLLM/SGLang literature sometimes reports TPOT as the reciprocal of
  decode throughput. That conflates per-user latency with aggregate throughput
  under batching and is **not** used here.

## Consequences

**Positive.**
- The ladder + workload choices make all three knob comparisons individually
  testable (batching needs load → 64; prefix cache needs a shared prefix → B;
  quantization is orthogonal and measured on B for continuity).
- Reusing the existing seeded workloads means the Phase 1 sweep and the future
  engine-A/B benchmark draw from the same prompt distribution — comparable.

**Negative / risks.**
- A 4-point ladder can miss a knee that sits between 16 and 64. **Mitigation:** if
  the throughput curve is still climbing steeply at 64, add a 32 point and re-run
  (cheap).
- The per-request vs pooled TPOT distinction is a foot-gun when reading FINDINGS
  next to the engine-A/B ITL table. **Mitigation:** both are labeled explicitly;
  phase-1-plan.md §TPOT states which is which.

**Validation gate.**
- After the first baseline sweep: if the knee is unresolved or B's prefix is too
  short to move the cache metric, reopen this ADR before spending on the full
  knob matrix.

## References

- Kwon et al., *PagedAttention*, SOSP 2023 — arXiv:2309.06180 (KV/batching basis)
- Agrawal et al., *Sarathi-Serve*, OSDI 2024 — arXiv:2403.02310 (TTFT/TPOT trade-off under chunked prefill)
- SPEC.md §Phase 1, §面試防守題 (the defense questions these numbers must answer)
