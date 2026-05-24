# ADR-003: LLM-judge calibration methodology

- **Date:** 2026-05-18 (Proposed; finalise W3 day 3 after first calibration sweep)
- **Status:** Proposed
- **Anchor spec:** A+ spec §5 W3-4, §6 Differentiator #1
- **Source notes:** `docs/notes/03-eval-harness-design.md`
- **Depends on:** ADR-002 (judge is selectively applied)
- **Extended by:** [ADR-003b](./ADR-003b-judge-bias-mitigation.md) (2026-05-24) — adds bias-mitigation discipline (cross-family calibration / length-matched pairs / CoT judge prompt / jury for borderline categories) per audit `docs/notes/06-eval-state-of-art-2026.md` §3.2.

## Context

LLM-as-judge has nonzero false-positive and false-negative rates per (judge model, judge prompt, target task). Without measured precision/recall, the CI gate's regression signal is indistinguishable from judge drift — a known failure mode in public eval-harness adoption (Anthropic eval team writeups, LangChain LangSmith calibration docs). The W3-4 deliverable's interview-grade depth depends on having defensible calibration numbers.

## Decision

**Calibration set:** 20 known-good + 20 known-bad responses (4 per category × 5 categories). Hand-labelled by the project owner; labels frozen at W3 day 1.

**Required quality bar before any judge result enters CI:**

| Metric | Threshold |
|---|---|
| Precision (per category) | ≥ 0.85 |
| Recall (per category) | ≥ 0.85 |
| Reseed variance σ across 3 runs | ≤ 1.5 |
| Calibration cost | ≤ NT$10 |

**Recalibration triggers** (any of):
- Judge prompt edit.
- Judge model version bump.
- 4 weeks elapsed since last calibration (drift insurance).
- Reseed variance σ > 1.5 observed in any regression run.

**Judge model fixed for stability window:** one model per 4-week window; ties broken on calibration-set F1 not headline benchmarks. Initial candidates: Claude Haiku 4.5 vs GPT-4o-mini — pilot W3 day 2.

## Alternatives

**Human-only review.** Rejected: doesn't scale to N=3 reseeds × 50 cases per CI run; defeats automation.

**Self-consistency voting (3 judge runs, majority).** Rejected as a substitute: addresses variance but masks systematic bias; cost triples. **Adopted as a calibration sub-tool only** — used to compute the σ figure in the table above.

**Judge ensemble across providers.** Rejected: cost doubles, calibration becomes per-pair rather than per-model, and "which provider was right" debates derail interview-time defensibility.

## Consequences

**Positive.** Every judge result carries a precision/recall figure from current calibration. Blog post #1 ("...doesn't lie: judge calibration on a $5 budget") has defensible numbers, not narrative. ragq methodology spine (variance budget pattern) ports cleanly — reusable knowledge demonstrated.

**Negative.** Every judge prompt edit pays ~NT$5-10 recalibration tax — disciplines prompt iteration. Calibration labels themselves can be wrong; **mitigation:** label disagreement audit every 4 weeks, re-label any case where 2+ judges across providers consistently disagree with the human label.
