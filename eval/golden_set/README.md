# Golden Set — 50 hand-written eval prompts

> **Authoring rules:** Each prompt is hand-written (no generation). Each carries a rubric (judge-side) and/or expected (heuristic-side) target. 10 of the 50 are **adversarial** — designed to fail a naive judge so calibration discipline (ADR-003) is exercised in production.

---

## Schema (per JSONL line)

```jsonc
{
  "id": "factual-001",                              // unique
  "category": "factual",                            // one of 5
  "prompt": "...",                                  // verbatim user prompt
  "rubric": {                                       // judge runner input
    "criteria": "...",                              // pass criteria in plain English
    "must_include": ["...", "..."],                 // ALL substrings must appear
    "must_include_any": ["...", "..."],             // AT LEAST ONE substring must appear (case-insensitive)
    "must_not_include": ["..."]                     // NONE of these substrings may appear
  },
  "expected": {                                     // heuristic runner input (optional)
    "exact_match": "...",                           // ExactMatch runner
    "regex_match": "...",                           // RegexCheck runner
    "embedding_target": "...",                      // EmbeddingSimilarity runner
    "json_schema": { ... }                          // JSONValid runner
  },
  "notes": "...",                                   // why this case exists
  "adversarial": false                              // if true, counts toward the 10-of-50 quota
}
```

`rubric` is consumed by `eval/runners/llm_judge.py`.
`expected` is consumed by heuristic runners in `eval/runners/heuristic.py`.
ADR-002 governs which runner(s) are applied per category.

---

## Counts

| File | Cases | Adversarial subset |
|---|---|---|
| `factual.jsonl` | 10 | 2 |
| `instruction.jsonl` | 10 | 2 |
| `json_mode.jsonl` | 10 | 2 |
| `refusal.jsonl` | 10 | 2 |
| `code.jsonl` | 10 | 2 |
| **Total** | **50** | **10** |

---

## Editing discipline

- **Frozen at W3 day 1.** Calibration (ADR-003) labels the response space; if cases change, calibration must rerun.
- **Add-only.** New cases get new IDs (`factual-011`, `factual-012`, ...). Don't recycle IDs.
- **Bias check.** Cases should not all reward the same response style (verbose vs terse, formal vs casual). Mix.
- **Coverage.** Each category should cover at least 3 distinct sub-skills (see per-file notes).
