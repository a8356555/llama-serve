# ADR-002: Judge vs heuristic — when to use each

- **Date:** 2026-05-18 (Proposed; finalise W3 day 2 after calibration measurement)
- **Status:** Proposed
- **Anchor spec:** A+ spec §5 W3-4, §6 Differentiator #1
- **Source notes:** `docs/notes/03-eval-harness-design.md`
- **Depends on:** ADR-001 (vLLM as stable reference engine)

## Context

The harness evaluates 50 prompts across 5 categories. Categories vary in **verifiability**: factual recall and code are heuristic-friendly (exact match, regex, AST check); JSON mode is fully heuristic (`json.loads` + schema); instruction-following and refusal are subjective and require an LLM judge. Running an LLM judge on every case multiplies cost ~10× vs heuristic and introduces judge variance — both kill CI-gate reliability.

## Decision

**Heuristic-first per category. LLM judge added only where heuristic precision on the calibration set falls below 0.9.** When both runners apply to a case, **both must pass** (AND logic) — the gate's asymmetry favours false-fail over false-pass.

Per-category default routing:

| Category | Default runners |
|---|---|
| factual | ExactMatch ∨ EmbedSimilarity + judge spot-check (10% sample) |
| instruction | Judge (primary) + regex (format constraints) |
| json_mode | JSONValid (schema) + ExactMatch (key values) — no judge |
| refusal | Regex (refusal patterns) + judge (boundary cases) |
| code | ExactMatch (output) + AST/syntax check + judge (semantic correctness) |

## Alternatives

**Judge-only across all categories.** Rejected: ~10× cost (NT$200 vs NT$20 per run), judge variance dominates regression signal, blog-post anchor "$5 budget" breaks.

**Heuristic-only.** Rejected: instruction-following and refusal have no reliable heuristic; calibration-set precision <0.6 in pilot reading. Coverage holes invalidate the gate.

**Self-consistency voting (3 judges).** Rejected as primary: triples cost, addresses variance but not systematic bias. Used inside ADR-003 for judge calibration only.

## Consequences

**Positive.** Cost stays ≤NT$20 per regression run; judge calls reduced ~60%; heuristic-grounded categories run in seconds locally; CI-runnable without GPU.

**Negative.** Heuristic can over-credit surface-correct factual answers. **Mitigation:** judge spot-check on 10% sample per run; disagreement triggers full-judge recheck. Risk re-evaluated at W3 day 5 after first full calibration pass.
