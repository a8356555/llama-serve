# Eval Harness DEEP — Design Doc

> **Source:** A+ spec §5 W3-4 (`interview/docs/superpowers/specs/2026-05-14-llamaserve-aplus-design.md`)
> **Status:** Design — finalised before W3 implementation
> **Companion ADRs:** ADR-002 (judge vs heuristic), ADR-003 (judge calibration)
> **Companion blog:** #1 "Building an LLM eval harness that doesn't lie: judge calibration on a $5 budget"

---

## Goal

Build a serving-stack-aware eval harness whose CI gate **does not lie**:
- 50 hand-written golden prompts × 5 categories × 3 reseeds → defensible regression signal under judge variance.
- Aggregate **pass rate + 95% bootstrap CI**, not point estimate.
- Per-category breakdown — factual / instruction-following / JSON mode / refusal / code.
- Total per-run cost cap: **NT$150 (~US$5)**. This is the blog post's anchor constraint.

The harness is the W3-4 anchor deliverable AND the runtime that feeds W7 quantization × quality drift, W8 TRT-LLM head-to-head, and W11 multi-LoRA quality regression.

## Five-layer design

```
EvalCase  ──►  Harness.run()  ──►  EvalReport
                    │
                    ├─ Runner: LLMJudge       (calibrated, cost-budgeted)
                    ├─ Runner: ExactMatch     (factual, code)
                    ├─ Runner: RegexCheck     (refusal patterns, format)
                    ├─ Runner: JSONValid      (JSON mode)
                    └─ Runner: EmbedSimilarity (semantic factual proximity)
```

Per-case pass logic: heuristic-first per category; LLMJudge only where heuristic precision <0.9 on calibration set. When both apply, both must pass (AND logic) — keeps false-pass rate low at the cost of slight false-fail rate, which is the right asymmetry for a CI gate.

## Statistical rigour layer (this is the differentiator)

- **Multi-run.** N=3 reseeds per case (`temperature`, sample order). Pass rate per case = majority vote across runs.
- **Bootstrap CI.** 95% CI on aggregate pass rate via 1000-sample bootstrap on case-level outcomes.
- **Regression gate.** Fails when current pass-rate CI **upper bound** is below baseline CI lower bound — i.e., regression is statistically distinguishable, not just numerically lower. Threshold ≥5% absolute drop required even when statistically significant (avoid noise-triggered failures on the 50-prompt set).
- **Variance budget.** Judge reseed variance must stay ≤1.5σ across 3 reseeds on the calibration set; outside → recalibrate before reporting.

This layer is what separates "eval harness" from "eval theatre." Most public examples don't do CIs. Interview-grade depth lives here.

## ragq methodology reuse (knowledge, not code)

ragq is a separate repo. We **port the methodology, not the code**.

| ragq pattern (Rust) | LlamaServe analogue (Python) |
|---|---|
| `ragq-core/src/eval/pipeline.rs` (eval pipeline orchestration) | `eval/harness.py` |
| `ragq-core/src/llm/{anthropic,gemini,openai,ollama}.rs` (judge provider abstraction) | `eval/runners/llm_judge.py` provider switch |
| `ragq-core/src/diagnose/detectors/*.rs` (7 RAG failure modes) | LlamaServe has **5 prompt categories** instead — different taxonomy because we eval inference output, not RAG retrieval |
| `ragq-core/src/guard/{baseline,diff}.rs` (CI guard with baseline + regression diff) | `eval/guard/ci_gate.py` |
| ragq judge variance budget | ADR-003 codifies the same variance budget pattern |

If interview asks "how does your work relate to ragq?" → answer: ragq is RAG-side eval (retrieval failure-mode taxonomy); LlamaServe eval is inference-side eval (output-quality regression on a fixed serving stack). Same methodology spine (calibration loop, variance budget, CI guard), different layer of the AI stack.

## Layout

```
eval/
├── types.py                  # pydantic models (interface contract)
├── harness.py                # Harness + Runner Protocol
├── golden_set/
│   ├── factual.jsonl         # 10 cases
│   ├── instruction.jsonl     # 10
│   ├── json_mode.jsonl       # 10
│   ├── refusal.jsonl         # 10
│   └── code.jsonl            # 10
├── runners/
│   ├── llm_judge.py          # judge providers (anthropic / openai); calibration
│   ├── heuristic.py          # exact match / regex / JSON valid
│   └── embedding.py          # cosine sim (cached)
├── calibration/
│   ├── known_good.jsonl      # 4 per category × 5 = 20
│   ├── known_bad.jsonl       # 20
│   └── calibrate.py          # precision/recall/F1 vs known labels
├── stats/
│   └── ci.py                 # bootstrap CIs, regression test
├── guard/
│   ├── baseline.py           # store/load BENCHMARKS.md baseline
│   └── ci_gate.py            # CI fail logic
└── cli.py                    # llama-serve-eval CLI entrypoint
```

## Golden set authoring rules (W3 morning)

- **50 cases, hand-written, not generated.** This is the differentiator vs tutorials.
- Each case has: `id`, `category`, `prompt`, `rubric` (judge rubric), `expected` (heuristic target if applicable), `notes` (why this case exists).
- Categories follow Anthropic/Cresta-style coverage: 10 factual recall, 10 multi-turn instruction-following, 10 JSON mode (schema-strict), 10 refusal (safety + capability boundary), 10 code (short snippets + reasoning).
- Adversarial subset: 10 of 50 designed to **fail a naive judge** (e.g., wrong answer with confident tone → tests judge calibration).

## Open questions (resolve before W3 implementation)

1. **Judge model.** Anthropic Claude Haiku 4.5 vs OpenAI GPT-4o-mini for the judge. Cost-equivalent; pick on calibration precision/recall measured in W3 day 1. → ADR-003.
2. **Embedding model.** `text-embedding-3-small` or local `bge-small-en-v1.5`. Local saves API cost on every regression run; API gives stability. Default local; benchmark drift.
3. **Calibration cadence.** Recalibrate on every judge prompt edit (definite) — also on judge model version bump? → ADR-003.
4. **CI integration.** GitHub Actions runner has no GPU. Eval must call deployed vLLM endpoint, not a local model. Defer endpoint shape to W5-6 KServe work; W3-4 runs locally against `inference/server.py`.

## Cost model (anchors blog post #1)

| Component | Per-eval-run cost |
|---|---|
| Judge calls: 50 cases × 3 runs × ~500 tok prompt + 50 tok output × NT$0.20/1k tok | ~NT$15 |
| Embedding calls: 50 × ~150 tok × NT$0.05/1k tok | ~NT$0.4 |
| Calibration (recompute when judge prompt changes): 40 cases × 1 run | ~NT$5 |
| Inference cost (vLLM Colab, sunk) | NT$0 |
| **Total per regression run** | **~NT$20 (well under NT$150 cap)** |

Cap headroom enables 5-7 reseeded runs per release without breaking budget.

## What this is not

- Not an evaluation **benchmark** (HELM / lm-eval-harness style across hundreds of tasks). 50 prompts is intentionally small — defensible at depth.
- Not a **leaderboard**. No public scoreboard. The eval is a CI gate on **our** serving stack, not a general model comparison.
- Not a **production eval** (Bedrock-grade SLO). That's W10 observability work.
