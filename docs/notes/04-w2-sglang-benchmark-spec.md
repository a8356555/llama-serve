# W2 Task 13 — SGLang vs vLLM Benchmark (ADR-001 Validation Gate)

> **Purpose:** Produce the empirical data ADR-001 promised to ground its engine choice on. Either confirms ADR-001 (vLLM stays primary) or **forces a reopen before W5-6** (>40% SGLang TTFT win on RAG-shaped workload).
>
> **Time budget:** 1 working day (8 hr). Run on Colab Pro+ — no burst rental for this gate.
> **Cost budget:** ≤ NT$200 (Colab Pro+ A10 hours, no external API).

---

## Decision rule (the only thing that matters)

| W2 result on **Workload B (RAG-shaped)** | Action |
|---|---|
| SGLang TTFT-p95 ≤ vLLM × 1.40 | ADR-001 stands. Document numbers in BENCHMARKS.md. |
| SGLang TTFT-p95 < vLLM × 0.60 (i.e. SGLang >40% faster) | **Reopen ADR-001 before W5-6.** Re-evaluate engine choice with these numbers as primary evidence. |
| In between | Document, note for W11 multi-LoRA risk section, ADR-001 stands. |

Throughput, ITL, prefix-cache-hit rate are reported but do not trigger the reopen — only RAG-shaped TTFT does, because that's the one workload the rejection in ADR-001 explicitly identified.

---

## Setup (locked — change ≠ valid comparison)

| Knob | Value | Rationale |
|---|---|---|
| Hardware | Colab Pro+ A10 24 GB | Fits Llama-3.2-3B with KV headroom; only common-denominator GPU both engines run cleanly on at this price |
| Model | `meta-llama/Llama-3.2-3B-Instruct` | A+ §5 W1-2 primary; 8B benchmark deferred to dedicated burst day |
| Precision | FP16 (no quantization) | Quantization variance is W7's job, not here |
| vLLM version | 0.7.x (pinned in `pyproject.toml`) | Locked; record exact commit |
| SGLang version | 0.4.x latest as of W2 | Record exact commit; install via `pip install "sglang[all]"` |
| Chunked prefill | ON in both | De facto standard since Sarathi-Serve (related-work §3); turning off would be a confound |
| Prefix caching | **ON in both** (vLLM `--enable-prefix-caching`, SGLang default) | This is the comparison we care about |
| Max tokens | 100 output / request, max 4096 context | Conservative; avoids OOM on shared-prefix |
| Concurrency | 16 in-flight requests | Mid-load — neither saturates nor idle |
| Reseeds | 3 per workload (seeds 0, 1, 2) | Per ADR-003 variance discipline; report 95% CI |
| Warm-up | 20 throwaway requests per engine before measurement | Drops cold-start tax from numbers |

Both engines launched as OpenAI-compat servers, hit via the same `httpx.AsyncClient` loop. Hitting the engine through OpenAI API surface (not Python embedding) is intentional — it's what production looks like.

---

## Three workloads

### Workload A — Random short (baseline throughput)

- 200 prompts, uniformly random from a 1k-prompt pool (mix of factual QA, code completion, short instructions).
- Prompt length 50-200 tokens, output 100 tokens.
- Expectation: **near-identical** TTFT and throughput between engines. Confirms both engines are healthy; no prefix-sharing advantage activates.

### Workload B — Shared-prefix (RAG-shaped) — **this is the gate**

- 200 prompts sharing:
  - 400-token system prompt (fixed).
  - 100-token "retrieved doc" prefix (fixed across all 200, like RAG with the same retriever hit).
  - 50-token per-request suffix (the actual user query, varies).
- Output 100 tokens.
- Expectation: **SGLang wins materially** via RadixAttention auto-prefix-sharing; vLLM also benefits via `--enable-prefix-caching` but at block granularity. The interesting question is: **by how much?**

### Workload C — Multi-turn chat (sustained prefix sharing)

- 50 conversations × 4 turns each = 200 requests.
- 200-token shared system prompt across all conversations.
- Per-turn: 100-token user message + (previous assistant turns appended).
- Output 100 tokens per turn.
- Tests whether SGLang's prefix tree wins extend to **growing** prefixes (within a conversation), not just static-prefix RAG.

---

## Metrics (all logged per request, aggregated per workload × engine × reseed)

| Metric | Definition | Aggregation |
|---|---|---|
| TTFT | request-send → first-token-received (ms) | median, p95, p99 |
| ITL | inter-token latency between successive tokens (ms) | median |
| Throughput | output tokens / sec across the whole workload | mean |
| Request throughput | completed requests / sec | mean |
| Prefix-cache hit rate | engine-reported via `/metrics` or log scrape | mean (engine native) |
| GPU memory peak | `nvidia-smi --query-gpu=memory.used` snapshot every 1s | max |
| Total cost | GPU hr × NT$30 (Colab Pro+ A10 equivalent) | sum |

95% CI on each metric across 3 reseeds via bootstrap (1000 resamples).

---

## Output artefacts

1. **`docs/BENCHMARKS.md`** row update — table format:
   `| W2 | Llama-3.2-3B | A10 | vLLM 0.7.x | TTFT-p95 (workload B): XX ms | Tput: YY t/s | SGLang 0.4.x | XX ms | YY t/s | Decision: stand / reopen |`
2. **`docs/notes/05-w2-bench-results.md`** — 1-page writeup: workload-by-workload table, decision rule outcome, surprises observed.
3. **`inference/bench/results/w2-{date}.json`** — raw per-request latencies for reproducibility.
4. **PROGRESS.md** entry — link to (2).

If decision rule triggers reopen: **add `docs/decisions/ADR-001b-reopen-after-w2.md`** documenting the reopened ADR, do not edit ADR-001 in place (preserve decision history).

---

## Anti-patterns (things this benchmark must not do)

- **No "vibe latency check."** Every number comes from `inference/bench/sglang_vs_vllm.py` with seed-pinned reproducibility. Manual `curl` doesn't count.
- **No single-seed numbers in BENCHMARKS.md.** Always report median ± 95% CI.
- **No tuning one engine and not the other.** If we apply a vLLM flag, we apply the SGLang equivalent.
- **No comparing different GPU instances.** Both engines on the same A10, same session, same warmup.
- **No reporting "wins" without statistical significance.** A 5% TTFT delta with overlapping CIs is noise, not a win.

---

## Open questions (resolve at W2 start, log decision inline)

1. **Sampling parameters.** Match `temperature=0.7, top_p=0.95` across both engines? Or pin `temperature=0` for determinism? **Default: `temperature=0`** — engine-comparison concerns dominate; output diversity is W3-4's problem.
2. **Tokenizer.** Both engines use HF tokenizer for Llama-3.2 — confirm tokens-per-sec is comparable (it is, both report decoded output tokens).
3. **Connection pool sizing.** `httpx.AsyncClient(limits=Limits(max_connections=64))` — does not constrain 16 concurrent.

---

## What this benchmark is NOT

- Not a leaderboard. Not for publication. Internal calibration for ADR-001 only.
- Not a W7 quantization comparison (different study, different scope).
- Not a comparison with TRT-LLM (W8 separately).
- Not a multi-LoRA workload (W11 separately, will exercise prefix-sharing under per-LoRA contention).
