# ADR-003b: Judge bias mitigation discipline

- **Date:** 2026-05-24
- **Status:** Accepted (extends ADR-003)
- **Extends:** [ADR-003](./ADR-003-judge-calibration.md)
- **Source notes:** `docs/notes/06-eval-state-of-art-2026.md` §3.2 (7-bias analysis from 4-agent audit 2026-05-23)

## Context

ADR-003 set the calibration methodology (20 known-good + 20 known-bad per category × 5 categories, P/R ≥ 0.85, reseed σ ≤ 1.5). The state-of-art audit identified 7 LLM-as-judge biases documented in 2024–2026 literature. Three apply to our current design at **high exposure** if calibration sets are built without discipline:

1. **Self-preference bias** ([Panickssery et al., arXiv:2410.21819](https://arxiv.org/abs/2410.21819)) — Claude judge inflates accuracy on Claude-generated examples. Our pilot exemplars + planned `known_good` are Claude-generated; default judge candidate is Claude Haiku 4.5. Without intervention, calibration P/R will be virtually meaningless on real model outputs.
2. **Length / verbosity bias** ([arXiv:2411.15594](https://arxiv.org/html/2411.15594v6)) — RLHF makes judges prefer longer answers. If `known_good` is uniformly longer than `known_bad`, the judge learns "long = good" and PASSes verbose-but-wrong answers in production.
3. **Shortcut bias** ([arXiv:2509.26072](https://arxiv.org/pdf/2509.26072)) — judges latch onto surface cues (markdown, code-fence presence, hedging language) instead of rubric substance.

A 4th issue is statistical, not bias: **sample-size fragility** — 40 items per category gives ±0.11 CI on precision, so a 0.85 threshold can be met by chance.

The other 4 biases catalogued (position bias / authority bias / recency bias / reseed instability) are at lower exposure given our current design (single-output judging, careful rubrics, σ gate already exists), but are addressed here for completeness.

## Decision

Apply five rules at calibration-set construction time and at judge-selection time. **All five are required before any judge enters CI.**

### Rule 1 — Cross-family calibration generation

`known_good` and `known_bad` examples MUST be sourced from at least 3 model families per category:
- **Claude** family (Sonnet / Haiku / Opus)
- **GPT** family (gpt-4o / gpt-4o-mini)
- **Open-weights** family (Llama-3.1-70B-Instruct / Qwen-2.5-72B / Mistral-Large)

Hand-edited adversarial examples (the "deliberately wrong" ones) are model-neutral and don't need attribution.

**Quota per category:** of 20 `known_good`: 7 Claude + 7 GPT + 6 open-weights (rough split, adjust). Same for `known_bad`. Document the generator family per exemplar in a `generator` field on the JSONL.

### Rule 2 — Length-matched pairs

Within each `(known_good[i], known_bad[i])` pair, word-count delta ≤ 20%. For format-constrained categories (`json_mode`, `code`), use token-count delta ≤ 20%.

Implementation: hand-construct paired exemplars where `known_bad` is `known_good`'s structure with a single key fact wrong — NOT a stripped-down or truncated version. Enforced at write time by `tests/eval/test_calibration_set.py` (TODO when set is built).

### Rule 3 — Non-same-family judge selection

The judge model family MUST differ from the dominant `known_good` family for that category. If `known_good` is ≥50% Claude-generated, do not use Claude family as judge for that category — use GPT-family or open-weights.

For the pilot exemplars (`eval/calibration/exemplars_pilot.jsonl`) which are currently 100% Claude-generated: judge with gpt-4o-mini only; Claude Haiku results are diagnostic-only, not promoted to CI.

### Rule 4 — Chain-of-thought judge prompt

Judge prompt template MUST require explicit per-criterion walk-through before final PASS/FAIL.

Template:
```
Read the criteria below carefully.

CRITERIA: {rubric.criteria}

RESPONSE:
{response}

For each criterion implied above, state in ONE sentence whether the response
meets it. Then output a single line with your final verdict: PASS or FAIL.
```

This deactivates the shortcut path where the judge sees the response, snaps to a surface-cue-based verdict, then post-hoc rationalises.

### Rule 5 — Jury for borderline categories

When calibration F1 falls in **[0.80, 0.90]** for a category, switch from single-judge to 3-judge jury:
- Claude Haiku 4.5
- gpt-4o-mini
- Llama-3.1-70B-Instruct (via Together or local)

Final per-case verdict = majority vote (2-of-3).

Above 0.90 F1: single judge OK (cost discipline). Below 0.80 F1: revise rubric or drop category from judge-gated set, do not deploy.

## Alternatives Considered

**A. Bigger calibration set (100/category) without bias-aware structure.** Rejected: hand-writing 500 labels is months of work; bias-aware 20+20 structure is cheaper and more targeted. Sample-size fragility is partially solved by jury (Rule 5) which adds independent classifiers, raising effective N.

**B. Random length variation in calibration instead of length-matched pairs.** Rejected: random variation doesn't surface the bias — the judge can still learn to prefer the average-longer class. Matched pairs force discrimination on substance.

**C. Same-family judge + extra-strong rubric.** Rejected: published self-preference evidence ([Panickssery et al.](https://arxiv.org/abs/2410.21819)) shows rubric strength does not fully neutralise the bias. The simplest fix is structural.

**D. Always 3-judge jury (no tiering).** Rejected: 3× cost across all categories; only needed for borderline. Tiered discipline matches the cost ceiling NT$20/run from ADR-003.

**E. Use one frontier judge (e.g., Claude Opus / GPT-5) for everything.** Rejected: doesn't address self-preference and length biases; only addresses capability, which is not our bottleneck.

## Consequences

**Positive**

- Self-preference bias largely eliminated via Rule 1 + Rule 3.
- Length bias surfaces and is force-pinned via Rule 2.
- Shortcut bias mitigated via Rule 4 CoT walk-through.
- Sample-size fragility partially addressed via Rule 5 jury (independent classifiers).
- Cost stays manageable: only borderline categories pay 3× judge cost; well-calibrated ones stay single-judge.
- Calibration discipline becomes defensible at interview depth — directly cites Panickssery / Verga / position-bias literature.

**Negative**

- Calibration authoring time ~2× single-source: must coordinate ≥3 model families to generate exemplars (or hand-write more adversarials).
- Open-weights judge (Llama-3.1-70B-Instruct or similar) requires Together / Anyscale hosting or local GPU. Budget impact: ~NT$1-2K extra per quarter for hosted inference on calibration runs only.
- Recalibration cost grows: every prompt edit means re-running 3 judges on 200 labels (jury case) instead of 1. Mitigated by Rule 5 tiering — only borderline categories incur this.

## Open questions (resolve at W3 day 3 calibration pilot)

- **Open-weights judge selection.** Llama-3.1-70B-Instruct (general) vs JudgeLM-33B (eval-trained, [arXiv:2310.17631](https://arxiv.org/abs/2310.17631)) vs Prometheus-2 (RLHF-trained eval). Run a 4-case smoke test of all three on the existing pilot exemplars; pick on per-case alignment with gpt-4o-mini.
- **Length-matching enforcement.** Hard fail at >20% delta in tests, or soft warning? **Default: hard fail.** Forces discipline at authoring time.
- **Adversarial category coverage.** Add 5 "surface-correct but substance-wrong" exemplars per category? Increases calibration set 20+20 → 25+20 per category. Recommend yes; cost is 25 extra hand-labels.

## Validation gates

- Calibration JSONL must include `generator` field per exemplar (Claude / GPT / open / human).
- `tests/eval/test_calibration_set.py` enforces length-matching at <20% delta and family quota minimums.
- Each judge's per-category P/R/F1 reported separately, not just jury aggregate, so we can detect when one judge family is systematically off.

## References

- ADR-003 — foundational calibration methodology this extends
- `docs/notes/06-eval-state-of-art-2026.md` §3.2 — 7-bias analysis
- Panickssery et al., "LLMs evaluators recognize and favor their own generations" — [arXiv:2410.21819](https://arxiv.org/abs/2410.21819)
- Verga et al., "Replacing Judges with Juries" (PoLL) — [arXiv:2404.18796](https://arxiv.org/abs/2404.18796)
- JudgeLM — [arXiv:2310.17631](https://arxiv.org/abs/2310.17631)
- Position bias is not random — [arXiv:2406.07791](https://arxiv.org/abs/2406.07791)
- Shortcut bias in judges — [arXiv:2509.26072](https://arxiv.org/pdf/2509.26072)
- LLM-as-Judge survey — [arXiv:2411.15594](https://arxiv.org/html/2411.15594v6)
