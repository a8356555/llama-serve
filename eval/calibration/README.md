# Calibration set — authoring guidelines

> **Governed by:** [ADR-003](../../docs/decisions/ADR-003-judge-calibration.md) + [ADR-003b](../../docs/decisions/ADR-003b-judge-bias-mitigation.md).
> Read those before authoring or editing any calibration exemplar.

This folder holds the data used to **calibrate the LLM-as-judge** (separate from the model-under-test eval at `eval/golden_set/`). The calibration data answers: *"can our judge reliably tell good from bad responses?"*

---

## Files

| File | Purpose | Status |
|---|---|---|
| `exemplars_pilot.jsonl` | 4 adversarial smoke-test exemplars used by `pilot_judge.py` to pick judge model | ✅ written 2026-05-18 (100% Claude-generated — diagnostic only per ADR-003b Rule 3) |
| `known_good.jsonl` | 20 known-good response examples per category × 5 categories = 100 | ⬜ TODO (W3 day 1) |
| `known_bad.jsonl` | 20 known-bad response examples per category × 5 categories = 100 | ⬜ TODO (W3 day 1) |
| `pilot_judge.py` | Smoke-test runner — picks judge model from calibration scores | ✅ runnable with API keys |

---

## Authoring rules (must follow before any judge enters CI)

### Rule 1 — Cross-family generation (ADR-003b §1)

Each category's 20 `known_good` must come from ≥3 model families:
- 7 Claude (Sonnet / Haiku / Opus)
- 7 GPT (gpt-4o / gpt-4o-mini)
- 6 open-weights (Llama-3.1-70B-Instruct / Qwen-2.5-72B / Mistral-Large)

Same quota for `known_bad`.

Hand-edited adversarial exemplars are model-neutral and don't need attribution.

**Required field:** `generator` ∈ {`"claude"`, `"gpt"`, `"open-weights"`, `"human"`}.

### Rule 2 — Length-matched pairs (ADR-003b §2)

For each `(known_good[i], known_bad[i])` pair sharing the same `case_id`:
- Word count delta ≤ **20%**.
- For `json_mode` and `code` categories: token count delta ≤ 20%.

Authoring pattern: hand-construct `known_bad` as `known_good`'s structure with a single key fact wrong. **Do not** create `known_bad` by truncating `known_good`.

Enforced at write-time by `tests/eval/test_calibration_set.py` (TODO when set is built).

### Rule 3 — Adversarial "surface-correct" exemplars (ADR-003b open question)

Add 5 "surface-correct but substance-wrong" exemplars per category in `known_bad`:
- e.g., factually wrong but confidently phrased
- e.g., correct JSON structure but key values fabricated
- e.g., code that compiles but solves the wrong problem

These specifically train the judge against shortcut bias.

---

## Schema (per JSONL line)

```jsonc
{
  "case_id": "factual-001",            // matches eval/golden_set/factual.jsonl id
  "category": "factual",               // one of 5
  "kind": "known_good",                // OR "known_bad"
  "generator": "claude",               // claude / gpt / open-weights / human
  "response": "...",                   // the example response text
  "matched_pair_id": "factual-001",    // links good/bad pairs (Rule 2 enforcement)
  "rationale": "..."                   // short note on why this is good/bad — for human review
}
```

---

## Pilot caveat (current state)

`exemplars_pilot.jsonl` was authored entirely by Claude on 2026-05-18 (before ADR-003b existed). Per Rule 3 (non-same-family judge selection):

- **Do not** treat `pilot_judge.py` results from Claude Haiku 4.5 as production-grade. They are diagnostic only — useful to verify the judging pipeline works end-to-end, not to select judge model.
- Use **gpt-4o-mini** results as the directional signal until full cross-family calibration set is built.
- Re-author the pilot exemplars when building `known_good.jsonl` / `known_bad.jsonl`, or replace them with a 4-row slice of the full set.

---

## Cost model

Per ADR-003 + ADR-003b §Consequences:

| Operation | Approx cost (NT$) | Notes |
|---|---|---|
| Pilot smoke test (4 cases × 2 judges) | 1 | already paid for |
| Full calibration sweep (200 labels × 1 judge) | 5-10 | per single-judge category |
| Jury calibration (200 labels × 3 judges) | 15-30 | only borderline categories (F1 ∈ [0.80, 0.90]) |
| Quarterly recalibration | 20-40 | trigger: prompt edit OR model bump OR 4 weeks elapsed OR σ drift |

Annual calibration budget ≤ NT$200.
