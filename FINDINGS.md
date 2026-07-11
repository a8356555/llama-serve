# FINDINGS

> Numbers, surprises, and interpretation. The README's first screen cites this file.
>
> **Rule (portfolio-wide):** every finding must be one of — (1) a counter-intuitive
> number, (2) a trade-off curve nobody bothers to measure, or (3) "my measurement
> explains why *system X* is designed the way it is" — and must **name a
> production system** it explains or challenges. A finding that merely confirms
> common sense does not go here.
>
> **Data tables are filled by the harness; every _Interpretation_ block is
> hand-written by Alan.** Do not let an agent write the interpretation — the
> interview defense comes from Alan having reasoned through these himself.

Status: **no GPU runs yet.** Tables below are the shapes Phase 1 / Phase 2 fill.

---

## Phase 1 — serving core

### 1.1 Concurrency sweep (per knob configuration)

Source: `results/phase1_sweep.csv` via `inference/bench/sweep_cli.py`.
Workload: `d_shared_prefix_2k` (2k-token shared prefix, the headline) unless
noted; `b_shared_prefix` (500-tok) is an optional sensitivity check.
TPOT column = **per-request mean inter-token latency** (operator SLO view),
distinct from the engine-A/B harness's **pooled ITL** — always read the header.

| knob_label | concurrency | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (per-req mean ITL, ms) | throughput (tok/s) | success |
|---|---|---|---|---|---|---|
| _(pending run)_ | 1 | | | | | |
| _(pending run)_ | 4 | | | | | |
| _(pending run)_ | 16 | | | | | |
| _(pending run)_ | 64 | | | | | |
| _(pending run)_ | 256 | | | | | |

**Measurement caveats (read before trusting a number):**
- **`output_tokens` counts SSE content chunks, not verified token counts.** Under
  vLLM's default (one token per streamed chunk) this equals the token count, so
  tokens/s is correct — but that is an assumption, not a guarantee. It is not
  cross-checked against `usage.completion_tokens`; a server that batches multiple
  tokens per chunk would make throughput read low. Validate once on the real
  server before quoting tokens/s.
- **Throughput is goodput, not offered load.** The denominator is total wall-clock
  including time spent on requests that later errored. At concurrency 256, if
  requests time out (a deliberately measured regime, see phase-1-plan.md), that
  time still counts, so throughput there reads *lower* than a
  successful-requests-only rate would. Read throughput next to `success` in the
  same row; a high error count means the throughput number is a floor.

### 1.2 The three A/B comparisons

| Comparison | Expected direction | Measured | Delta |
|---|---|---|---|
| Continuous batching on vs off | throughput up, TTFT tail up under load | _(pending)_ | |
| Prefix caching on vs off (shared-prefix workload) | TTFT down on cache hit | _(pending)_ | |
| fp16 vs AWQ/GPTQ | throughput up, quality down (see Phase 2) | _(pending)_ | |

**Interpretation (Alan — hand-write; do not auto-fill).**
`TODO(Alan)`: For each comparison — was the measured direction/magnitude what you
predicted? Which one surprised you? Name the production system it explains, e.g.
"prefix-cache hit-rate curve -> this is the curve vLLM's APC and Anthropic prompt
caching both bill against." Answer the defense questions before writing:
- What decides TTFT vs TPOT, and which does prefix cache help?
- Why does continuous batching raise throughput, and what's the cost?
- How is $/1M tokens computed, and which factor dominates?

---

## Phase 2 — quantization quality drop + judge calibration (the main dish)

### 2.1 Quality drop by task type x quantization

| Task type | fp16 pass rate | AWQ pass rate | Delta (abs) | 95% CI |
|---|---|---|---|---|
| Summarization | | | | |
| Extraction | | | | |
| QA | | | | |

### 2.2 Judge calibration

| Metric | Value | Notes |
|---|---|---|
| Judge<->human agreement (F1) | | on the 60-item hand-labeled subset |
| Position bias | | swap-order disagreement rate |
| Length bias | | correlation of score with response length |

**Interpretation (Alan — hand-write).**
`TODO(Alan)`: The headline sentence — "my judge agrees with humans X% and has a
Y length bias, so uncalibrated eval numbers should be discounted by Z." Tie to a
named system (LMSYS Chatbot Arena uses human votes *because* of judge bias; you
quantified how large that bias is on your tasks).

---

## Retrospective (fill at project end)

`TODO(Alan)`: If you redid this, what would you change? (Required by the
portfolio's "如果重做會改什麼" defense question.)
