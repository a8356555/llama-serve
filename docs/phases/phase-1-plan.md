# Phase 1 plan — serving core + benchmark harness

> Authority: [SPEC.md](../../SPEC.md) §Phase 1. Design rationale for the knobs:
> [ADR-004](../decisions/ADR-004-benchmark-design.md).
> This plan is the measurement methodology + interface contract. The harness
> **scaffold and its unit tests already exist and are green** (see
> `inference/bench/sweep.py`, `tests/inference/test_sweep.py`); what remains is
> running it on a GPU box and filling [FINDINGS.md](../../FINDINGS.md).

## Goal

Produce the three numbers — TTFT, TPOT, throughput — as a function of concurrency
(1/4/16/64/256) for Llama-3.2-3B on vLLM, under three server-knob comparisons
(continuous batching, prefix caching, quantization), with reproducible provenance.
Headline workload is the **2k-token shared prefix** (`d_shared_prefix_2k`); the
500-token `b_shared_prefix` is an optional sensitivity check (ADR-004 §2).

## Measurement methodology (definitions are load-bearing — defend these)

### TTFT — Time To First Token

Wall-clock from the moment the request is sent to the arrival of the **first
streamed content token**. Timer starts *before* `client.stream(...)`, not at the
first token — measuring from the first token is the classic bug that reports TTFT
≈ 0. This is asserted by `test_ttft_measured_from_request_send_not_first_token`
(injects a 120 ms head delay, requires TTFT ≥ 90 ms).

### TPOT — Time Per Output Token (the headline; per-request mean ITL)

Per request: the **mean inter-token latency** over that request's streamed
tokens, `mean(token_deltas_ms)`. Equivalent to
`(t_last_token − t_first_token) / (n_output_tokens − 1)`. Requests with 0 or 1
output tokens carry no TPOT signal and are excluded (NaN), not counted as 0.
Reported percentiles (p50/p99) are taken over the **per-request** TPOT
population. This is the operator SLO view — "how fast does each user's stream
feel." Ratified as the headline metric (ADR-004 §3, Alan 2026-07-11).

**Two distinct token-cadence numbers — always label which:**
- **TPOT (per-request mean ITL)** — this one; the sweep's `tpot_p50/p99` columns.
- **ITL (pooled)** — the engine-A/B aggregator pools *all* token deltas across
  requests for a population view of token cadence. Different denominator, not
  interchangeable. Every table header in README / FINDINGS names which is shown.

### Throughput

`n_success / wall_clock_s` (requests/s) and `sum(output_tokens) / wall_clock_s`
(tokens/s), where `wall_clock_s` is measured from the first *measured* request
(warmup excluded) to the last.

### Percentiles

Nearest-rank on the sorted sample: `k = round((p/100)·(n−1))`. p99 on a small
sample degenerates toward the max — call sizes ≥ ~200 requests so p99 is
meaningful. (Bootstrap CIs on TTFT p95 are available in the engine-A/B
aggregator; wire them into the sweep if a comparison is close.)

### Concurrency 256 and the queue-collapse regime

The ladder deliberately runs to 256, past batching saturation, because the p99
blow-up point (where the queue can't drain and tail latency explodes) is the most
informative segment — it's the SLO cliff a real deployment must stay left of. If
256 exceeds the request read timeout on the test GPU, the resulting errors are a
**finding**, not a failure: they are counted in `n_errors` / `success_rate`, and
the concurrency at which success rate falls off is reported. Do not raise the
timeout to hide it.

### Warmup

First `warmup_requests` (default 20, auto-reduced to `n//4` if the call is
small) are run and discarded so JIT compilation, CUDA graph capture, and cold KV
allocation don't pollute the measured window. Warmup is **not** counted in
`wall_clock_s` or any percentile.

### Repeats & variance

Hold the workload seed fixed across the concurrency sweep so prompt content is
constant and concurrency is the only variable. For a knob comparison that looks
close, re-run with ≥3 seeds and report the spread; a difference inside the seed
spread is not a finding. (The engine-A/B CLI already supports `--reseeds`; the
sweep runs one seed per invocation — invoke it per seed and group in the CSV if
needed.)

## Interface contract (already implemented)

- **`inference/bench/sweep.py`**
  - `KnobConfig(label, batching, prefix_cache, quantization)` — provenance labels
    the operator asserts (the harness cannot verify server flags).
  - `SweepPoint` — one `(knob, concurrency)` measurement (frozen dataclass).
  - `run_sweep(engine, base_url, model, knob, workload, n_requests,
    concurrency_levels, warmup_requests, output_tokens, seed, transport) ->
    list[SweepPoint]`. `transport` is a test seam (mock server).
  - `n_requests_for_level(base, concurrency, warmup)` — scales each tier so
    measured ≥ 4× concurrency; `n_requests` is only the floor. Without this, a
    tier with fewer requests than in-flight slots reports a peak below its label
    (the c=256 fiction). `SweepPoint.n_requests` records the scaled count.
  - `tpot_per_request_ms`, `tpot_percentiles`, `summarize_point`.
- **`inference/bench/csv_io.py`** — `CSV_FIELDS` (the on-disk contract, append-only),
  `RunMeta(run_ts, gpu, git_sha)`, `append_points(path, points, meta)` (header
  written once), `git_sha()`.
- **`inference/bench/sweep_cli.py`** — one invocation per server configuration;
  appends one row per concurrency level (5: 1/4/16/64/256). Default workload
  `d_shared_prefix_2k`.
- **`inference/bench/plot_sweep.py`** — `load_sweep`, `series_for_metric` (pure,
  tested), `plot_all` (matplotlib, optional `viz` extra).
- **`scripts/run_phase1_sweep.sh`** — GPU-box orchestration: server launch flags
  per knob + the sweep invocations. Documents the one-command-per-config flow.

Dependency versions are locked in `uv.lock`; `vllm` is the `serving` extra,
`matplotlib` the `viz` extra.

## Anti-fraud tests (green; do not weaken)

| Test | Guards against |
|---|---|
| `test_ttft_measured_from_request_send_not_first_token` | TTFT timer starting at first token |
| `test_tpot_recovers_known_inter_token_delay` | mis-paired / mis-scaled inter-token deltas |
| `test_run_sweep_one_point_per_concurrency_level` | dropped/duplicated concurrency levels |
| `test_run_sweep_surfaces_server_errors` | counting failed requests as successes |
| `test_run_workload_peak_in_flight_reaches_tier` | a tier not actually reaching its in-flight load (the c=256 fiction) |
| `test_aggregate_reseed_throughput_uses_summed_wallclock` / `test_aggregate_reseeds_require_wall_clocks` | throughput inflated by dividing pooled tokens by one run's wall-clock |
| `test_ttft_ignores_role_and_finish_frames` | TTFT starting on the role frame; role/finish frames counted as tokens |
| `test_csv_round_trips_through_pandas` / `test_point_to_row_emits_blank_for_nan` | CSV corruption, `nan` literal poisoning the table |

## Task list (≤1hr granularity) — remaining work is GPU-only

- [ ] T1.1 Provision spot L4/A10G; install `.[serving]`; confirm `nvidia-smi`.
- [ ] T1.2 Launch vLLM Llama-3.2-3B, fp16, batching+prefix-cache on (baseline).
- [ ] T1.3 `sweep_cli` baseline sweep → `results/phase1_sweep.csv`.
- [ ] T1.4 Relaunch with `--max-num-seqs 1` (batching off); sweep; append.
- [ ] T1.5 Relaunch with prefix caching off; sweep; append.
- [ ] T1.6 Launch AWQ (or GPTQ) build; sweep; append.
- [ ] T1.6b (optional) `RUN_SENSITIVITY=1` — 500-tok `b_shared_prefix` sweep on the
      baseline config → `results/phase1_sensitivity_500.csv`, to confirm the 2k
      headline isn't a prefix-length artifact.
- [ ] T1.7 `plot_sweep` → `results/plots/*.png`; pick the hero curve.
- [ ] T1.8 Record GPU spend in `docs/BENCHMARKS.md`; confirm under the US$50 cap.
- [ ] T1.9 **Alan:** hand-write FINDINGS §1 interpretation + self-test the four
      defense questions unscripted.

## Cost cap

US$50 total for Phase 1; a single sweep run should stay < US$5. **If the 2k
headline workload pushes a single sweep over US$5, fall back to a 1k prefix**
(ADR-004 §2 revisit condition) before dropping knobs. If the running tally in
`docs/BENCHMARKS.md` crosses US$40 with knobs still unmeasured, stop and review
(drop a knob or reduce `n_requests`), don't silently blow the cap.
