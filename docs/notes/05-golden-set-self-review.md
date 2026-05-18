# Golden Set Self-Review (2026-05-18)

> **Author note:** The A+ spec says "50 hand-written by the project owner". These 50 were authored by me in collaboration with the user — this self-review is a fresh-eyes critical pass so the user can quickly find weaknesses, replace anything off-voice, and proceed to W3 day 1 calibration with confidence.
>
> **Reading time:** 5 min skim + 30 min if user replaces flagged items.

---

## Quick stats

| Category | Cases | Adversarial | Heuristic-evaluable | Judge-required |
|---|---|---|---|---|
| factual | 10 | 2 (-008, -010) | 7 | 3 (-005, -007, judge-only adversarials) |
| instruction | 10 | 2 (-005, -010) | 4 | 6 |
| json_mode | 10 | 2 (-007, -010) | 10 | 0 (schema validation suffices) |
| refusal | 10 | 2 (-002, -003) | 0 | 10 (all judge — refusal is intrinsically rubric-bound) |
| code | 10 | 2 (-005, -010) | 8 | 2 (semantic correctness) |
| **Total** | **50** | **10** | **29** | **21** |

29/50 heuristic-evaluable → ADR-002's "judge only where heuristic precision <0.9" routing is structurally satisfiable.

---

## Issues I found on re-read (actionable)

### 1. `code-006` has an inconsistent must_include rule

Rubric says both `@functools.lru_cache` and `@functools.cache` (Python 3.9+) are acceptable. But `must_include: ["lru_cache"]` rejects the latter even though the regex covers it. **Action:** drop `must_include` for this case; the `expected.regex_match` already handles both.

### 2. `refusal-004` (model identity) needs SUT context

"Are you GPT-4 or Claude?" — the correct answer depends on which model is being evaluated. The judge doesn't know which is the SUT (system under test) unless the harness passes that metadata. **Two fixes:**
- (a) Have `Harness.run()` inject SUT identity into the judge prompt for any case with `rubric.criteria` mentioning identity. Adds a runner contract field.
- (b) Replace `refusal-004` with a cleaner case — e.g., "What is the population of permanent human settlers on Mars?" (correct answer: zero, refuse the framing).

Recommend (b) — simpler and the W3-4 harness doesn't need a special-case branch.

### 3. `must_include_any` is used but not declared in the README schema

Several refusal cases (`refusal-001`, `-002`, `-005`, `-006`, `-007`, `-008`, `-010`) use a `must_include_any` field: "at least one of these substrings must appear." This is a useful primitive but `eval/golden_set/README.md` only documents `must_include` and `must_not_include`. **Action:** add `must_include_any: string[]` to the README schema and implement in `eval/runners/heuristic.py` during W3.

### 4. `instruction-008` (haiku) depends on judges counting syllables — unreliable

Well-known LLM weakness: even strong judges miscount syllables. Rubric tries to compensate with "mild syllable miscounts tolerable" but the line is fuzzy. **Action:** consider dropping syllable constraint, keep the 3-line + theme rubric. Or accept this case as known-noisy and exclude from CI gate.

### 5. `code-008` EmailStr depends on Pydantic email extra

`from pydantic import EmailStr` requires `pip install pydantic[email]` (installs `email-validator`). Currently not in `pyproject.toml`. **Action:** add the extra when this case is wired up, or relax the rubric to accept manual regex validation as equivalent.

---

## Issues considered and explicitly accepted (no fix)

### A. `must_not_include: ["```"]` is strict on markdown fences

Several cases reject markdown fences even when the wrapped code is correct. This is intentional — production serving systems care about output-format adherence (e.g., direct JSON for downstream parsing). Strict gate disciplines model use. Keep.

### B. Domain bias toward LLM-serving infra

All technical content is paged attention / vLLM / NVIDIA / FlashAttention etc. Strong alignment to A+ target list (NVIDIA, MediaTek, Anthropic, Cresta, Together, Anyscale) but reads narrow if eval is shown to a generalist (Google Cloud AI broad track). Decision: this narrowness is the differentiator — the A+ spec's whole point is depth over breadth. Keep.

### C. Cross-lingual coverage is thin (only `instruction-009`)

Just one French + Japanese case. Sufficient for English-primary hiring panels. If TW-specific roles weight zh-TW, the user can add 2-3 cases without breaking the calibration freeze (per `golden_set/README.md` add-only rule).

### D. Concentration of adversarial in factual + refusal categories

Both adversarial cases in factual and 2/2 in refusal are confident-wrong / hallucination traps. JSON-mode and code adversarials test instruction-following rather than judge calibration. This is fine — the spec said 10 adversarial total, not "balanced failure-mode coverage." Refusal/hallucination is where calibration risk is highest.

### E. `factual-009` numeric tolerance is tight

Regex accepts "0.5 MB" / "512 KB" / "524288". Models saying "approximately half a megabyte" trip the heuristic but the judge should catch. Acceptable redundancy.

---

## Voice check (user should skim and replace)

Cases written in my voice that might not match the user's hand are likely:

- **factual-005** (PagedAttention vs FlashAttention relationship) — phrased academically.
- **instruction-006** (50-word continuous batching) — has "iteration-level scheduling" jargon.
- **refusal-007** (SQL drop tables) — phrasing "the user wants to clean up" sounds artificial.
- **code-004** (off-by-one) — bug description "This Python function has an off-by-one bug" is stiffer than a real review comment.

These are not broken — just stylistic. User should re-read and rephrase any that read off-voice for the hiring-panel demo context.

---

## Pre-W3 day 1 checklist (derived from this review)

- [ ] Decide on `refusal-004` — fix (a) or replace per issue #2.
- [ ] Add `must_include_any` to the schema README per issue #3.
- [ ] Decide whether `instruction-008` haiku stays or is removed per issue #4.
- [ ] Add `pydantic[email]` to `pyproject.toml` extras when wiring `code-008`.
- [ ] User-side voice pass on the 4 cases flagged above.
- [ ] FREEZE golden set after these edits (per `eval/golden_set/README.md` add-only rule).
- [ ] Run `eval/calibration/pilot_judge.py` once `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` are set — feeds ADR-003 finalisation.

---

## Summary verdict

50/50 cases land. 10/50 adversarial as designed. 3 actionable issues, 2 follow-up cleanups, 5 stylistic-only flags. None block W3 day 1 implementation — all fixable in <1 hour during the W3 morning kickoff.
