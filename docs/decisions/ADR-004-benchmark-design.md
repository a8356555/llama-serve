# ADR-004: Benchmark design — concurrency ladder, prompt shapes, TPOT definition

- **Date:** 2026-07-11
- **Status:** **Accepted** — ratified by Alan 2026-07-11
- **Ratified:** Alan, 2026-07-11 (all three questions)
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

The harness was built to a conservative default for each so Phase 1 was not
blocked; this ADR recorded the options, and Alan ratified the three decisions
below on 2026-07-11.

## Decision

All three ratified by Alan on 2026-07-11 (reasoning bullets are the approval
record). `TODO(Alan): 發布前用自己的話改寫本段` — the final decision prose is
Alan's to hand-write before publishing; what follows is the approval skeleton.

### 1. Concurrency ladder — **ratified: {1, 4, 16, 64, 256} (geometric, ×4 to 256)**

Extends the geometric ladder one step past the earlier {1,4,16,64} proposal.

- **Why (Alan):** 64 may not have saturated the batch; the queue-collapse region
  *after* saturation — where p99 blows up — is itself the most valuable segment to
  measure, because it locates the SLO cliff a real deployment must stay left of.
- **Why (Alan):** if 256 times out on the real GPU, **that timeout is recorded as
  a finding** (errored requests counted in `success_rate`), not hidden by raising
  the timeout or dropping the level.
- **Alternative — stop at 64:** never observes the collapse point; rejected.
- **Alternative — linear {1,8,16,…}:** ~1.5× GPU time for marginal insight once
  the knee is located; rejected.

### 2. Prompt shapes — **ratified: headline the 2k-token shared prefix; 500-tok is a sensitivity check**

New workload `d_shared_prefix_2k` (~2000 shared tokens) is the headline;
`b_shared_prefix` (~500 tokens) is demoted to an optional sensitivity run. A is
the control (no shared structure → prefix cache should do ~nothing).

- **Why (Alan):** a 3B model's prefill is cheap, so a 500-tok prefix's
  prefix-cache effect can drown in noise; production system prompts / RAG contexts
  are realistically 1–4k tokens, so 2k is the representative headline.
- **Revisit condition (Alan):** if the 2k workload pushes a single sweep over the
  US$5/run cap, fall back to a 1k prefix before dropping knobs (recorded in
  `docs/phases/phase-1-plan.md` §Cost cap).
- **Alternative — keep 500-tok as headline:** risks an underpowered cache signal
  on 3B; rejected, kept only as the sensitivity check.

### 3. TPOT definition — **ratified: per-request mean inter-token latency (headline)**

TPOT per request = `mean(token_deltas_ms)` =
`(t_last − t_first) / (n_output − 1)`; percentiles over the per-request
population. The operator-facing "how fast does each user's stream feel" number.

- **Why (Alan):** this is the per-user SLO view, which is what the serving story
  is about.
- **Constraint (Alan):** pooled ITL is kept in the codebase but the two must be
  **explicitly named apart everywhere** — every README / FINDINGS table header
  states "TPOT (per-request mean ITL)" vs "ITL (pooled)". They have different
  denominators and are not interchangeable.
- **Note:** vLLM/SGLang literature sometimes reports TPOT as the reciprocal of
  decode throughput; that conflates per-user latency with aggregate throughput
  under batching and is **not** used here.

## Consequences

**Positive.**
- The ladder + workload choices make all three knob comparisons individually
  testable (batching needs load → 64/256; prefix cache needs a long shared prefix
  → the 2k workload; quantization is orthogonal and measured on the 2k workload
  for continuity).
- Running to 256 captures the queue-collapse / p99-cliff regime, the segment a
  deployment most needs to know and that a saturation-stopping ladder never sees.
- **Per-level request scaling keeps the top tier honest.** A concurrency level
  only produces its claimed load if measured requests ≥ ~4× the level, otherwise
  peak in-flight is capped by the request count (verifier finding #1). Each level
  scales to `max(floor, 4×concurrency) + warmup`. Cost impact: one config's five
  tiers run ≈ 200+200+200+256+1024 ≈ 1.9k measured requests × ~100 output tokens
  ≈ 190k tokens; on a spot L4 at 3B (~2–3k tok/s aggregate) that is a few minutes
  of generation — pennies, well inside the US$5/run cap. If the 2k prefill pushes
  a config over the cap, drop to a 1k prefix (§Decision 2) before shrinking tiers.
- Reusing the seeded workload generator means the Phase 1 sweep and the future
  engine-A/B benchmark draw from the same prompt distribution — comparable.

**Negative / risks.**
- 256 may OOM or time out on a 3B/L4. **Mitigation (by design):** errored requests
  are counted in `success_rate`; the concurrency at which it falls off is reported
  as a finding rather than suppressed.
- A 5-point geometric ladder can still miss a knee between 16 and 64.
  **Mitigation:** if throughput is still climbing steeply at 64, add a 32 point and
  re-run (cheap).
- The 2k workload roughly 4× the prefill of the old 500-tok headline → higher
  per-run cost. **Mitigation:** cost-cap fallback to 1k (§Decision 2 revisit).
- The per-request TPOT vs pooled ITL distinction is a foot-gun. **Mitigation:**
  named apart in every table header (§Decision 3); phase-1-plan.md §TPOT states
  which is which.

**Validation gate.**
- After the first baseline sweep: if the knee is unresolved, 256 produced no
  usable data (all timeouts) *and* the cause isn't itself interesting, or the 2k
  prefix didn't move the cache metric, reopen this ADR before spending on the full
  knob matrix.

## References

- Kwon et al., *PagedAttention*, SOSP 2023 — arXiv:2309.06180 (KV/batching basis)
- Agrawal et al., *Sarathi-Serve*, OSDI 2024 — arXiv:2403.02310 (TTFT/TPOT trade-off under chunked prefill)
- SPEC.md §Phase 1, §面試防守題 (the defense questions these numbers must answer)
