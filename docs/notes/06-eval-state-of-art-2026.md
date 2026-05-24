# LLM Eval State of the Art 2024–2026 — Audit & Action Items

> **Date:** 2026-05-23
> **Scope:** Audit of `docs/notes/03-eval-harness-design.md` + ADR-002 + ADR-003 + current implementation (`eval/{harness,runners,stats}/`) against published 2024–2026 LLM-eval methodology.
> **Method:** 4 parallel WebSearch agents covered (a) OSS framework landscape, (b) LLM-as-judge SOTA, (c) statistical rigor, (d) production CI-gated patterns.
> **Status:** Reference doc. Action items at end — apply during W3-4 polish + W10 observability work.
> **Companion ADRs:** ADR-002 (judge vs heuristic), ADR-003 (judge calibration).

---

## 1. Industry consensus 2024–2026 (5 sentences)

1. **Single-run eval of a stochastic system is "statistically meaningless"** — Anthropic, lm-eval-harness, promptfoo, LangSmith, Braintrust all default to multi-run + report **bootstrap CIs, not point estimates** ([Anthropic — Demystifying Evals](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)).
2. **Centre of gravity for LLM-as-judge has shifted to panels/juries** (PoLL, [Verga et al. 2024](https://arxiv.org/abs/2404.18796)) and **adaptive routing** (Jury-on-Demand, [arXiv 2512.01786](https://arxiv.org/pdf/2512.01786)) — diverse smaller judges beat single frontier judge at lower cost.
3. **Paired analysis is the statistical standard** (McNemar for binary, paired bootstrap on per-prompt deltas + permutation tests) — Miller's "Adding Error Bars to Evals" ([arXiv 2411.00640](https://arxiv.org/abs/2411.00640)) shows ~1/3 free variance reduction at ρ=0.5 vs unpaired.
4. **Production-credible eval = CI-gated offline + continuous online + log+replay loop** — every serious lab (OpenAI prod-evals, Anthropic, Cresta, Galileo, Patronus) treats offline-only as necessary-but-insufficient.
5. **Sample-size discipline matters** — Miller's power calc says n≈969 for δ=0.03 detection; n=50 only buys ~13pp minimum detectable effect.

---

## 2. Audit verdict — quick table

| Dimension | Our approach | Industry 2026 | Verdict |
|---|---|---|---|
| Reseeds | 3, majority vote | 3-10, with pass@k | 🟡 low end |
| Aggregate uncertainty | 95% bootstrap CI (1000 resamples) | Same | 🟢 match |
| Sample size | 50 prompts | 100-1000+; power-analysed | 🔴 thin |
| Significance test | CI non-overlap | McNemar / paired bootstrap / permutation | 🔴 missing |
| Runner architecture | Heuristic-first + judge selectively + AND-logic | Heuristic-first + judge (industry-standard); AND-logic unusual | 🟡 mostly aligned |
| Judge calibration | 20 good + 20 bad, P/R/F1 + σ ≤1.5 | 100-200 expert labels recommended; align-via-regression preferred | 🟢 disciplined |
| Judge bias mitigation | None explicit | Order-swap, length-matched pairs, jury, self-pref check | 🔴 missing |
| Judge cardinality | Single (Haiku 4.5 vs gpt-4o-mini, pick winner) | PoLL/jury for borderline | 🔴 missing |
| Temperature contract | T=0 global | Per-task pinning | 🟡 conflates regimes |
| Per-category gate | CI computed, not gated | Some platforms gate | 🟢 correct (n=10 too small to gate) |
| Online eval | Not planned in W3-4 | Required for production-credible | 🔴 missing |
| Drift detection | None | Required at frontier labs | 🔴 missing |
| Log+replay harness | Not planned | Cresta calls this highest-ROI | 🔴 missing |
| Shadow/canary rollout | Not planned | Default release path 2026 | 🔴 missing |
| Cost discipline (NT$20/run cap) | Explicit | Rare | 🟢 unusual strength |
| Baseline persistence | Last-green EvalReport | Braintrust pattern | 🟢 match |
| `system_fingerprint` / model version logging | Not in spec | Table-stakes | 🔴 missing |
| pass@k reporting | Not produced | Anthropic house metric | 🔴 missing |

**Bottom line:** the **statistical core is sound but under-powered**, the **judge layer leaves known biases unaddressed**, and **production-side patterns (online eval, drift, replay, shadow) are completely absent** — most of those land in W10 OTel + W17-18 anyway.

---

## 3. Detailed findings

### 3.1 Statistical rigour

**What we get right**

- Pairs the two models on the same 50 prompts → Miller's "free variance reduction" applies ([Miller 2024](https://arxiv.org/abs/2411.00640))
- Bootstrap CI from 1000 resamples is defensible for binary outcomes
- Two-condition gate (CI non-overlap AND |Δ|≥5%) is more disciplined than the point-estimate threshold most blogs show ([Cameron Wolfe](https://cameronrwolfe.substack.com/p/stats-llm-evals))
- T=0 makes runs reproducible for behavioural-regression gating (correct trade-off when *not* measuring capability)

**Specific weaknesses**

1. **n=50 is below Miller's 969 threshold.** At p̄=0.8 the 95% Wald CI half-width is ±11pp → the 5% gate is *below the noise floor*. CI-non-overlap arm will almost always bind, not the |Δ| arm.
2. **Bootstrap on majority-voted binary outcomes throws away seed-level information.** Best practice ([Du 2025](https://arxiv.org/pdf/2511.19794)): paired bootstrap on per-seed deltas (BCa intervals, 10k resamples) + sign-flip permutation test.
3. **No paired test of any kind.** McNemar's exact test for paired binary is the textbook tool ([PMC12667333](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12667333/)).
4. **No clustered SE.** 50 prompts cluster into 5 categories of 10. Naïve SE under-estimates by up to 3× when there's category structure.
5. **Per-category CI on n=10 is uninformative.** Wald half-width at p̄=0.7 is ±28pp. Correct call not to gate; should still publish a width caveat.
6. **The "both conditions" rule has Type-II problems at n=50.** True 4% regressions silently pass; true 6% regressions with overlapping CIs (likely at n=50) also pass.
7. **T=0 + K=3 is partially wasted.** At T=0 seed variance only comes from batching/kernel noise. Choose one: T=0 K=1 (CI gate, fast) or T=0.7 K=5+ (capability claims, statistically honest).

**Anchor sources:** [Miller 2024](https://arxiv.org/abs/2411.00640), [Du 2025](https://arxiv.org/pdf/2511.19794), [HiBayES](https://www.aisi.gov.uk/blog/hibayes-improving-llm-evaluation-with-hierarchical-bayesian-modelling), [Cer-Eval](https://arxiv.org/pdf/2505.03814).

### 3.2 LLM-as-judge methodology

> **Status:** Mitigations from this section are codified in [ADR-003b](../decisions/ADR-003b-judge-bias-mitigation.md) (2026-05-24) — 5 build-time rules (cross-family generation / length-matched pairs / non-same-family judge / CoT prompt / tiered jury) extending ADR-003. Operational guidelines at `eval/calibration/README.md`.

**Where the field is**

- Single frontier judges still viable on low-stakes well-rubricked tasks (~80% human agreement on MT-Bench, [Zheng et al. 2023](https://arxiv.org/abs/2306.05685)).
- **Panels/juries (PoLL)** are state of practice: 3-5 diverse small judges beat single frontier, ~7× cheaper, removes intra-family bias ([Verga et al. 2024](https://arxiv.org/abs/2404.18796)).
- **Adaptive routing** (Jury-on-Demand / SkillAggregation): dynamically weight judges per-instance using learned reliability ([arXiv 2512.01786](https://arxiv.org/pdf/2512.01786)).
- **Post-hoc calibration**: tiny logistic regression on calibration labels maps raw judge score → calibrated probability; can halve residual error vs best ensembles ([AutoCalibrate, arXiv 2309.13308](https://arxiv.org/pdf/2309.13308), [linear-probe, arXiv 2512.22245](https://arxiv.org/pdf/2512.22245)).

**Biases this design could fail on**

| Bias | Why we're exposed | Cheap fix |
|---|---|---|
| **Position bias** (correlates with quality gap, not random — [arXiv 2406.07791](https://arxiv.org/abs/2406.07791)) | Only relevant if pairwise-judging; currently we don't pairwise — limited exposure | Order-swap + average if we ever pairwise |
| **Length/verbosity bias** | RLHF-induced in both Haiku and gpt-4o-mini; balanced 40-example calibration does NOT surface it unless good/bad sets are length-matched | Length-match within each (good, bad) pair |
| **Self-preference bias** ([arXiv 2410.21819](https://arxiv.org/abs/2410.21819)) | If any "good" calibration outputs were Claude-generated → inflated Haiku agreement | Audit calibration outputs for generator family, use cross-family |
| **Shortcut/unfaithfulness** ([arXiv 2509.26072](https://arxiv.org/pdf/2509.26072)) | Judges latch on formatting / hedging / code-fence presence | Hard to fully fix; mitigate via heuristic+judge AND-logic (we do) |
| **Sample-size fragility** | 40-item calibration → P estimate ±0.11 CI; 0.85 bar can be met by chance | Grow calibration set to 100/category or use hierarchical pooling |
| **σ ≤ 1.5 across 3 seeds** | 3 seeds is high-variance estimate of variance; safety/seed-instability work ([arXiv 2512.12066](https://arxiv.org/pdf/2512.12066)) shows 3-seed gates miss real instability | Bump to 5-10 seeds for calibration only (cheap, NT$5-10) |

**Where the calibration discipline is good**

- 20 good + 20 bad × 5 categories = 200 labels — in the recommended 100–200 expert-labelled range ([Evidently AI](https://www.evidentlyai.com/blog/how-to-align-llm-judge-with-human-labels))
- Recalibration triggers (prompt edit, model bump, 4 weeks, σ drift) — sound MLOps discipline
- Per-category P/R + σ — captures the stability dimension the literature recommends ([arXiv 2603.28304](https://arxiv.org/html/2603.28304v1))

**Where to upgrade**

1. Add **length-matched pairs + order-swap probes** to calibration (no extra labels)
2. **Cross-family jury** for borderline categories (calibration F1 0.80–0.90): Haiku 4.5 + gpt-4o-mini + one open-weights judge (Llama-3.1-70B-Instruct / JudgeLM-33B)
3. **Replace σ-only gate with bootstrapped CI + post-hoc logistic calibrator** on the 200 labels — AutoCalibrate pattern

### 3.3 Production CI-gated patterns

**2026 baseline (what every serious lab does)**

- PR-blocking CI eval on curated golden set — [Braintrust](https://www.braintrust.dev/docs/evaluate), [OpenAI Evals](https://developers.openai.com/api/docs/guides/evals), [LangSmith](https://docs.langchain.com/langsmith/evaluation), [W&B Weave](https://wandb.ai/site/articles/llm-observability/)
- Production trace logging
- Baseline = last green run's report (Braintrust experiment-vs-baseline)

**2026 frontier (what Anthropic / OpenAI / Cresta / Galileo do)**

- **Continuous online evaluation on 100% prod traffic** using cheap fine-tuned judges ([Galileo Luna-2](https://galileo.ai/blog/production-llm-monitoring-strategies), [OpenAI prod-evals](https://alignment.openai.com/prod-evals/))
- **Adversarial subsampling of live traffic** feeding back into the offline set ([Cresta Swiss-cheese](https://cresta.com/blog/why-ai-agent-evaluations-fail----and-how-the-swiss-cheese-model-prevails))
- **Shadow + canary rollout with auto-rollback** on refusal-rate / p99-latency / cost deltas ([Tian Pan](https://tianpan.co/blog/2026-04-09-llm-gradual-rollout-shadow-canary-ab-testing))
- **Drift detection** between eval-set prompt distribution and prod input distribution ([Patronus](https://www.patronus.ai/product/features))

**What our W3-4 plan defers correctly**

- OTel + SLO is W10 in the A+ spec; observability deferred is intentional
- Drift detection requires production traffic (no traffic yet → can't drift)

**What our W3-4 plan should NOT defer**

- **Log+replay harness** — start dumping prod requests/responses to JSONL the day there is a serving endpoint. Hamel Husain calls this "the single highest-ROI thing solo eng teams skip" ([evals FAQ](https://hamel.dev/blog/posts/evals-faq/))
- **Shadow-mode flag on serving stack** — `if shadow: also_call(new_model)`; no canary infra needed
- **`system_fingerprint` / model version logged per eval run** — table-stakes for reproducibility

### 3.4 Framework comparison (what each does for non-determinism)

| Framework | Reseeds default | Aggregation | Judge layer | CI | Source |
|---|---|---|---|---|---|
| lm-evaluation-harness (EleutherAI) | Per-task config | Bootstrap CI native | N/A (model-level eval) | ✅ | [GitHub](https://github.com/EleutherAI/lm-evaluation-harness) |
| HELM (Stanford) | 1+ depending on metric | Mean + CI | Optional | ✅ | [GitHub](https://github.com/stanford-crfm/helm) |
| OpenAI evals / simple-evals | 1 default | Point | LLM-judge | ❌ | [GitHub](https://github.com/openai/simple-evals) |
| promptfoo | `--repeat 3` | Mean | LLM-judge | Partial | [docs](https://www.promptfoo.dev/docs/guides/evaluate-llm-temperature/) |
| LangSmith | Repetitions configurable | Mean + significance | LLM-judge | ✅ | [changelog](https://changelog.langchain.com/announcements/repetitions-to-build-confidence-in-your-experiment-results) |
| Braintrust | Configurable | Mean | LLM-judge + scorers | ✅ | [docs](https://www.braintrust.dev/docs/evaluate) |
| DeepEval / confident-ai | Configurable | Mean | G-Eval + DAG | Partial | [docs](https://deepeval.com/docs/metrics-llm-evals) |
| Ragas | Configurable | Mean | LLM-judge w/ alignment | Partial | [docs](https://docs.ragas.io/en/stable/howtos/applications/align-llm-as-judge/) |

llama-serve sits comfortably in the upper tier on **CI**, **multi-runner**, and **calibration**; below the median on **sample size**, **paired testing**, **judge cardinality**, and **production loop**.

---

## 4. Action items — ranked by ROI ÷ effort

### Tier A: short, high-leverage (do in W3-4 polish)

| # | Action | Where | Effort | Why |
|---|---|---|---|---|
| A1 | **Sample-size escalation on ambiguous verdicts** — when current CI and baseline CI overlap, auto-rerun with 2× sample before deciding. Stays at NT$20 common case, NT$40 only when needed. | `eval/stats/ci.py` + `eval/guard/ci_gate.py` | 30 min | Closes the n=50 power hole at near-zero cost |
| A2 | **Paired McNemar test on per-prompt outcomes** vs baseline. New gate: `(p < 0.05 paired) AND (|Δ| ≥ 5%)`; demote CI-non-overlap to secondary "loud regression" alarm. | `eval/stats/ci.py` (new `mcnemar_test()` + `paired_bootstrap_test()`) | 1-2 hr | Most-cited industry weakness; brings us in line with Miller / Du / Spark-LLM-Eval |
| A3 | **Log `system_fingerprint` / engine version / model version / git SHA** per `EvalRun`. | `eval/types.py` (add `RunMetadata`) + `eval/harness.py` | 30 min | Table-stakes for reproducibility |
| A4 | **Paired bootstrap on per-seed deltas** instead of bootstrap-on-collapsed-binary. Adds proper paired-comparison stats. | `eval/stats/ci.py` (new `paired_bootstrap_ci()`) | 1 hr | Recovers ~1/3 free variance reduction (Miller) |
| A5 | **Decide T+K contract explicitly per category**: factual=T=0/K=1, instruction=T=0.3/K=5, code=T=0.2/K=3, json_mode=T=0/K=1, refusal=T=0/K=3. Pin in `EvalCase` or per-run config. | `eval/types.py` + `eval/golden_set/*.jsonl` schema (add `sampling`) | 1 hr | T=0 + K=3 is partially wasted compute |

### Tier B: longer, still inside W3-4 horizon

| # | Action | Effort | Why |
|---|---|---|---|
| B1 | **Order-swap + length-matched probes** in calibration set (no new labels — restructure existing 20+20 per category into length-matched pairs and add a swap probe). | 1-2 hr | Closes cheapest judge biases |
| B2 | **Report pass@1, pass@3, pass^3** in `EvalReport` alongside majority-vote. | 1 hr | Anthropic house metric; instantly defensible at interview |
| B3 | **Bump reseeds 3 → 5** (cost +67%, NT$33/run still well under NT$150 cap). | config-only | Recovers more of Miller's variance reduction curve |
| B4 | **Post-hoc logistic calibrator** on 200 labels (AutoCalibrate pattern). | 2-3 hr | Halves residual judge error vs best ensembles |

### Tier C: ship in W5-W10 alongside their natural homes

| # | Action | Lands in | Why |
|---|---|---|---|
| C1 | **Log+replay harness** — dump prod requests/responses to JSONL the day there's a serving endpoint. Hand-label 20 traces/week into golden set. | W5-6 (KServe) | Cresta Discovery → Build loop; highest-ROI thing solo eng teams skip |
| C2 | **Shadow-mode flag** on serving — `if shadow: also_call(new_model)` + offline diff. | W6 / W9 (Gateway) | Catches "eval green, prod refuses 8% more" failure class |
| C3 | **Cross-family judge jury** for borderline categories (calibration F1 0.80–0.90): Haiku 4.5 + gpt-4o-mini + Llama-3.1-70B-Instruct (or JudgeLM-33B) majority vote. | W4 (judge runner impl) or W9 (gateway phase) | PoLL evidence beats single-judge at lower cost |
| C4 | **Drift detection** comparing prod-input distribution vs golden-set distribution (KL or simple histogram diff over n-grams / category routing). | W10 (OTel) | Required for production-credible |

### Tier D: scope expansion (not in budget for 18-week plan — record as ROADMAP)

| # | Item | Why deferred |
|---|---|---|
| D1 | Grow golden set 50 → 200-300 | Hand-write bottleneck; partially addressable via HiBayES hierarchical Bayesian pooling instead |
| D2 | Continuous online eval on prod traffic | Requires real prod traffic + a fine-tuned cheap judge; W17-18 minimum |
| D3 | Adversarial active-sampling from prod traces | Requires C1 (replay harness) + manual review loop |
| D4 | Bradley-Terry rating across multiple model versions | Useful when there are 3+ candidate models; n=2 doesn't motivate it yet |

---

## 5. Code-level TODO map

```
eval/
├── stats/
│   └── ci.py
│       + paired_bootstrap_ci(per_seed_deltas)          # A4
│       + mcnemar_test(current_passes, baseline_passes)  # A2
│       + sample_size_escalation_decision(verdict)       # A1
│       + compute_pass_at_k(per_seed_passes, k)          # B2
├── types.py
│       + RunMetadata { engine_version, model_version,
│                       system_fingerprint, git_sha }    # A3
│       + EvalCase.sampling: SamplingConfig | None       # A5
│       + EvalReport.pass_at_k: dict[int, float]         # B2
├── runners/
│   └── llm_judge.py (W4 deliverable)
│       + judge_jury(judges: list[Judge], threshold)     # C3
├── guard/
│   ├── baseline.py     (not yet written)
│   └── ci_gate.py      (not yet written; A1 lives here)
└── golden_set/
    └── (re-structure into length-matched pairs)         # B1

inference/                                               # W5-6
└── log_replay/
    ├── recorder.py                                      # C1
    └── shadow.py                                        # C2
```

---

## 6. Sources

### Statistical methodology
- Miller, "Adding Error Bars to Evals" — [arXiv:2411.00640](https://arxiv.org/abs/2411.00640)
- Du 2025, "When +1% Is Not Enough" — [arXiv:2511.19794](https://arxiv.org/pdf/2511.19794)
- HiBayES Hierarchical Bayesian Eval, AISI 2025 — [blog](https://www.aisi.gov.uk/blog/hibayes-improving-llm-evaluation-with-hierarchical-bayesian-modelling)
- Bayesian Calibration of Win Rate — [arXiv:2411.04424](https://arxiv.org/abs/2411.04424)
- LMArena Bradley-Terry methodology — [news.lmarena.ai](https://news.lmarena.ai/extended-arena/)
- Instability of Safety — [arXiv:2512.12066](https://arxiv.org/pdf/2512.12066)
- Towards Reproducible LLM Evaluation — [arXiv:2410.03492](https://arxiv.org/pdf/2410.03492)
- LLM vs medical students, McNemar's — [PMC12667333](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12667333/)
- Cer-Eval (sample complexity) — [arXiv:2505.03814](https://arxiv.org/pdf/2505.03814)
- Cameron Wolfe: stats for LLM evals — [substack](https://cameronrwolfe.substack.com/p/stats-llm-evals)

### LLM-as-judge methodology
- Zheng et al., MT-Bench / Chatbot Arena — [arXiv:2306.05685](https://arxiv.org/abs/2306.05685)
- G-Eval — [arXiv:2303.16634](https://arxiv.org/abs/2303.16634)
- JudgeLM — [arXiv:2310.17631](https://arxiv.org/abs/2310.17631)
- PandaLM — [arXiv:2306.05087](https://arxiv.org/pdf/2306.05087)
- Verga et al., PoLL — [arXiv:2404.18796](https://arxiv.org/abs/2404.18796)
- Position bias study — [arXiv:2406.07791](https://arxiv.org/abs/2406.07791)
- Self-preference bias — [arXiv:2410.21819](https://arxiv.org/abs/2410.21819)
- LLM-as-Judge survey — [arXiv:2411.15594](https://arxiv.org/html/2411.15594v6)
- AutoCalibrate — [arXiv:2309.13308](https://arxiv.org/pdf/2309.13308)
- Linear-probe judge calibration — [arXiv:2512.22245](https://arxiv.org/pdf/2512.22245)
- Temperature in LLM-judge — [arXiv:2603.28304](https://arxiv.org/html/2603.28304v1)
- Shortcut bias in judges — [arXiv:2509.26072](https://arxiv.org/pdf/2509.26072)
- Within-prompt vs global correlation — [arXiv:2603.12520](https://arxiv.org/pdf/2603.12520)
- Cost-effective judge techniques — [arXiv:2604.13717](https://arxiv.org/pdf/2604.13717)
- Jury-on-Demand / SkillAggregation — [arXiv:2512.01786](https://arxiv.org/pdf/2512.01786)
- Calibration set sizing — [Evidently AI](https://www.evidentlyai.com/blog/how-to-align-llm-judge-with-human-labels)
- futureagi 2026 best practices — [blog](https://futureagi.com/blog/llm-as-judge-best-practices-2026)

### Frameworks
- Anthropic — Demystifying Evals for AI Agents — [blog](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- EleutherAI lm-evaluation-harness — [artifacts](https://www.eleuther.ai/artifacts/lm-eval-harness) / [GitHub](https://github.com/EleutherAI/lm-evaluation-harness)
- Stanford HELM — [GitHub](https://github.com/stanford-crfm/helm) / [arXiv:2211.09110](https://arxiv.org/abs/2211.09110)
- OpenAI simple-evals — [GitHub](https://github.com/openai/simple-evals)
- OpenAI Evals API — [docs](https://developers.openai.com/api/docs/guides/evals)
- DeepEval G-Eval & DAGMetric — [docs](https://deepeval.com/docs/metrics-llm-evals)
- Promptfoo `--repeat` & temperature guide — [docs](https://www.promptfoo.dev/docs/guides/evaluate-llm-temperature/)
- LangSmith Repetitions changelog — [changelog](https://changelog.langchain.com/announcements/repetitions-to-build-confidence-in-your-experiment-results)
- LangSmith eval docs — [docs](https://docs.langchain.com/langsmith/evaluation)
- Ragas: Align LLM-as-a-Judge — [docs](https://docs.ragas.io/en/stable/howtos/applications/align-llm-as-judge/)
- Braintrust eval guide — [article](https://www.braintrust.dev/articles/llm-evaluation-guide) / [docs](https://www.braintrust.dev/docs/evaluate)
- Braintrust: What is LLM-as-a-Judge — [article](https://www.braintrust.dev/articles/what-is-llm-as-a-judge)

### Production patterns
- OpenAI prod-evals — [alignment.openai.com](https://alignment.openai.com/prod-evals/)
- Hamel Husain evals FAQ — [hamel.dev](https://hamel.dev/blog/posts/evals-faq/)
- Galileo production monitoring — [blog](https://galileo.ai/blog/production-llm-monitoring-strategies)
- Patronus features — [product](https://www.patronus.ai/product/features)
- Cresta Swiss-cheese — [blog](https://cresta.com/blog/why-ai-agent-evaluations-fail----and-how-the-swiss-cheese-model-prevails)
- Cresta production-grade agents — [blog](https://cresta.com/blog/building-and-deploying-production-grade-ai-agents-crestas-end-to-end-approach)
- Cresta non-deterministic testing — [blog](https://cresta.com/blog/the-new-world-of-non-deterministic-testing-and-evaluation)
- Tian Pan: shadow/canary/A/B for LLMs — [blog](https://tianpan.co/blog/2026-04-09-llm-gradual-rollout-shadow-canary-ab-testing)
- Fiddler: passed eval, failed prod — [blog](https://www.fiddler.ai/blog/llm-performance-metrics)
- "Why your agents eval suite won't catch prod failures" — [dev.to](https://dev.to/devonakelley/why-your-agents-eval-suite-wont-catch-production-failures-32ip)
- LLM Canary Prompting — [medium](https://medium.com/@komalbaparmar007/llm-canary-prompting-in-production-shadow-tests-drift-alarms-and-safe-rollouts-7bdbd0e5f9d0)
- Anthropic Frontier Red Team — [news](https://www.anthropic.com/news/strategic-warning-for-ai-risk-progress-and-insights-from-our-frontier-red-team)
- Fireworks FireOptimizer (drift re-alignment) — [blog](https://fireworks.ai/blog/fireoptimizer)
- Prompt Regression Testing 2026 — [futureagi](https://futureagi.com/blog/prompt-regression-testing-2026/)
- "Good, Bad, Greedy: LLM Eval should not Ignore Non-Determinism" — [arXiv:2407.10457](https://arxiv.org/pdf/2407.10457)
- SurePrompts 2026 — [blog](https://sureprompts.com/blog/llm-temperature-sampling-complete-guide-2026)
