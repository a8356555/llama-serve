# Roadmap — llama-serve

> **This is a roadmap, not a status report.** Nothing below is claimed as done.
> For what actually exists and runs today, see the repository [README](../README.md)
> and [FINDINGS.md](../FINDINGS.md). Items here are ordered intent, gated on the
> phase before them finishing and staying interesting (per the portfolio's
> "plan one phase at a time" rule).

The repo deliberately narrows to a completable core (SPEC.md §"降 scope"). The
original 11-week plan is preserved here so the ambition is legible without the
README overclaiming it.

## Phase gates (what the README's Status field tracks)

| Phase | Scope | Budget | Gate to start |
|---|---|---|---|
| **0** | README triage — describe only what exists; move this plan out of the README | half day | — (done) |
| **1** | vLLM serving of Llama-3.2-3B + benchmark harness: concurrency sweep, 3 knob comparisons, first FINDINGS batch | 2 weekends | GPU box available |
| **2** | Eval harness + **LLM-as-judge calibration** (the main dish) | 2 weekends | Phase 1 numbers landed |
| **3** | Observability: OTel GenAI semconv tracing + one Grafana dashboard | 1 weekend | Phase 2 numbers landed |

## Phase 1 — Serving core + benchmark harness

- vLLM serving Llama-3.2-3B (single model; 8B is backlog).
- Harness measures TTFT / TPOT / throughput across concurrency 1 / 4 / 16 / 64
  on a fixed prompt set (including a long shared-system-prompt workload).
- Three A/B comparisons: continuous batching on/off, prefix caching on/off,
  fp16 vs AWQ/GPTQ.
- Deliverable: three curves + interpretation (expected vs measured).
- Cost cap: **US$50 total**, single run < US$5; spot L4 / A10G or local card.

## Phase 2 — Eval + judge calibration (the differentiator)

- Task set: summarization / extraction / QA, 30 items each, fp16 and quantized.
- LLM-as-judge scores → **calibration**: hand-label a 60-item subset, measure
  judge↔human agreement and systematic bias (position bias, length bias).
- Deliverable: "which task types lose quality under quantization, and by how
  much; and how much should you trust the judge saying so." Almost nobody
  publishes judge calibration — this is the repo's headline.
- Hero artifact: task-type × quantization quality-drop heatmap, annotated with
  the judge's calibration coefficient.

## Phase 3 — Observability

- OpenTelemetry GenAI semconv tracing + a Grafana dashboard (TTFT / TPOT /
  queue depth / cost attribution).
- FINDINGS wrap-up + Retrospective.

## Backlog (moved out of the main README on purpose)

These are explicit non-goals for the current pass; each has a trigger to
reconsider (SPEC.md §"移入 backlog", §Non-goals):

| Item | Trigger to reconsider |
|---|---|
| KServe + HPA on queue depth | Phases 1–3 done and still interested |
| TensorRT-LLM head-to-head vs vLLM at 7–8B | same |
| Multi-LoRA scheduling + per-LoRA cost attribution + fairness | same |
| Cost-aware multi-model gateway (prefix-aware routing + semantic cache) | same |
| Llama-3-8B production-parity numbers | 8B GPU budget approved |
| SGLang as primary engine | W2 SGLang benchmark shows >40% TTFT win on RAG-shaped prompts (ADR-001 revisit gate) |

## Non-goals (won't do, even in backlog)

- Multi-model routing as a product
- Fine-tuning
- Chasing public leaderboard SOTA
