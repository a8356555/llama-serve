# PagedAttention — Notes

> **Source:** Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023.
> https://arxiv.org/abs/2309.06180
>
> **Companion reads:** vLLM source — `vllm/attention/backends/abstract.py`, `vllm/core/scheduler.py`, `vllm/core/block_manager.py`.
>
> **Reading time:** paper ~90 min + source skim ~45 min.

---

## TL;DR (3 sentences)

LLM inference is KV-cache-bound, not compute-bound, at production batch sizes. Naive contiguous KV-cache allocation wastes 60-80% of GPU memory through internal + external fragmentation. PagedAttention adapts OS virtual-memory paging — fixed-size blocks (16 tokens default), per-sequence block tables, on-demand allocation — yielding 2-4× throughput at the same SLA.

---

## Problem: KV cache is the bottleneck

Per-token KV cache size at FP16 for Llama-7B = `2 (K+V) × 32 layers × 32 heads × 128 dim × 2 bytes ≈ 0.5 MB/token`. A single 2k-token sequence eats 1 GB. An A100-40GB serving Llama-7B has only ~26 GB free for KV after weights — that's enough headroom for ~26 sequences at 2k tokens, **if you could pack them perfectly**. You can't:

**Internal fragmentation:** You don't know the output length in advance, so you reserve the worst case (`max_seq_len`). For a 2k-output budget but actual output of 200 tokens, ~90% of the reservation is wasted.

**External fragmentation:** Variable-length sequences finishing at different times leave holes between live allocations. You can't slot a new 1.5k sequence into 1k + 500-byte holes.

Paper §2 Figure 2 measures: ~60-80% of allocated KV is unused in pre-vLLM systems (FasterTransformer, Orca).

<!-- TODO after reading §2: my own one-liner on which of {internal, external} surprised me more, and why -->

---

## Solution: borrow OS virtual memory

| OS concept | PagedAttention equivalent |
|---|---|
| Virtual address space | Logical token positions in a sequence |
| Page (e.g., 4 KB) | KV block (default 16 tokens) |
| Page table | Per-sequence block table (logical block → physical block id) |
| Page fault → allocator | Block manager allocates on `append_token` |
| Page sharing (copy-on-write) | Prefix block sharing across sequences |
| Swap to disk | Swap to CPU (or recompute on resume) |

Key insight: token positions are **logically contiguous** (sequence order) but **physically scattered** (any free block). Attention computation reads through the block table indirection; the GPU kernel handles the lookup.

<!-- TODO after reading §3: sketch on whiteboard the data flow for a single attention op — sequence S has block table [B7, B23, B41], reading K/V from physical blocks — does this match my mental model? -->

---

## Why this unlocks continuous batching

Pre-PagedAttention: batching requires same-length sequences OR aggressive padding. Padding wastes both compute and KV memory. So most production systems used **static batching** — wait for B requests, run them together, return them all when the slowest finishes. Latency tax: short requests wait for long ones.

PagedAttention enables **continuous batching** (a.k.a. iteration-level scheduling, from Orca paper):

1. After every decode step, the scheduler can swap finished sequences out and pull new ones in.
2. Different sequences can sit in the same batch with totally different lengths — no padding needed, because the block table handles indirection.
3. New requests join the running batch on the next iteration, not after waiting for the whole batch to finish.

This is the single biggest production-throughput win. Continuous batching alone is ~2× throughput vs static batching; PagedAttention makes continuous batching memory-feasible at high concurrency.

<!-- TODO after reading source: which file in vllm/core/ actually implements the "swap finished sequences in/out" loop? trace one decode step in my head. -->

---

## Three operational features unlocked by paging

### 1. Prefix sharing (copy-on-write)

If 100 requests share a system prompt of 500 tokens, the 500-token prefix lives in **one** set of physical blocks. Per-sequence block tables point at the shared blocks until one diverges (then COW: copy the diverging block, update that sequence's table).

Production impact: RAG (long retrieved context shared across users querying same doc), few-shot prompting (shared examples), system prompts in chat apps.

vLLM exposes this via `--enable-prefix-caching`. Hit rate matters a lot — measure it (W11 LoRA work depends on this).

<!-- TODO after source skim: in vllm/core/block_manager.py — find where COW actually happens. Is it a fork-on-write of the block table or of the physical block? -->

### 2. Preemption + recompute

Under memory pressure, scheduler can preempt a running sequence. Two strategies:

- **Swap:** copy the sequence's blocks to CPU pinned memory, free GPU blocks. On resume, swap back. Cheaper if sequence is short or interconnect is fast.
- **Recompute:** drop the blocks. On resume, recompute the prefill from the original prompt. Cheaper if sequence is long (prefill is parallel — recomputing 2k tokens of prefill is much faster than decoding 2k tokens).

Paper §4.5 reports vLLM defaults to recompute. The threshold for when swap beats recompute is workload-dependent.

<!-- TODO after reading §4.5: under what condition does the paper say swap wins? note the specific Llama size / sequence length / hardware. -->

### 3. Beam search & parallel sampling, cheaper

Beam search with N beams used to allocate N separate KV caches diverging from the prompt. With paging, all N beams share the prompt blocks (and any common ancestor) until they diverge at the suffix. ~3-4× memory reduction at beam=4. Useful for code generation (multiple candidates) and CoT decoding.

---

## What this means for ADR-001 (vLLM vs SGLang)

**vLLM:** PagedAttention is the foundational primitive. Whole engine, scheduler, KV cache, swap/recompute, prefix caching, OpenAI-compat server, helm charts, KServe integration — all built around it. Mature ecosystem in 2026: vendor support (NVIDIA NIM uses vLLM-like kernels, Anyscale Ray Serve has first-class vLLM integration, every Helm chart for self-host LLM defaults to vLLM).

**SGLang:** Built on PagedAttention-style block management *plus* **RadixAttention** — automatic prefix-tree caching at the inference-engine level. Whereas vLLM prefix caching needs explicit `enable-prefix-caching` and works at block level, SGLang's RadixAttention auto-detects shared prefixes via a radix-tree index across **all** in-flight requests. Bigger wins on workloads with high prefix overlap (RAG with shared retrievers, multi-turn chat with system prompt).

**Trade-off:**
- SGLang wins more on repeat-prefix workloads. vLLM wins on operational maturity and ecosystem.
- For LlamaServe (single-engineer reference platform), vLLM's ecosystem maturity matters more than SGLang's RadixAttention advantage — the W7 quantization, W8 TRT-LLM head-to-head, W9 LiteLLM gateway, and W10 OTel work all assume vLLM as the stable reference engine.
- We will still measure SGLang in W2 Task 13 (3B Colab compare) so the ADR has real numbers, not just narrative.

<!-- TODO after reading SGLang docs Architecture: am I correctly characterising RadixAttention as "prefix caching but automatic via radix tree across all requests"? or am I missing something — like is it also doing something on the scheduler / attention-kernel side? -->

---

## What I want to verify experimentally

These get logged as ROADMAP candidates:

1. **(W2 Task 13)** vLLM `--enable-prefix-caching` ON vs OFF, on prompts that share a 200-token prefix. Expected: 30-50% TTFT reduction at high prefix overlap; near-zero at random prompts. Measure both.
2. **(W11 multi-LoRA)** Prefix-cache hit rate under realistic mixed workload — system prompt shared, per-user query unique. Want: ≥60% hit rate when ≥10 concurrent users share system prompt.
3. **(W7 quantization)** Does paged eviction (recompute path) interact with FP8/INT4 quantization stability? Hypothesis: no, because recompute uses the same quantized weights. But worth confirming numerically.
4. **(W8 TRT-LLM)** TRT-LLM has its own paged KV cache (TensorRT-LLM block manager). Compare block size choice (vLLM defaults 16; TRT-LLM defaults vary by version) for the same 7-8B workload.

---

## Open questions (resolve later, don't block)

- vLLM's block size = 16 tokens is an experimental sweet spot. What breaks if we drop to 8 or push to 32? (Smaller blocks → less internal frag but more block-table overhead; larger blocks → reverse.)
- How does block size interact with quantization? Smaller blocks mean more boundary effects in INT4 group-wise quantization.
- Paper preemption analysis assumes uniform request size. Real production traffic is heavy-tailed. Does the recompute-vs-swap threshold shift under bursty long-tail workloads? (Tangentially relevant to W9 gateway routing decisions.)

<!-- TODO: any others I want to add after the read -->

---

## Glossary (for ADR-001 + blog post #1)

- **KV cache** — stored Key & Value tensors from past tokens; reused at each decode step so we don't recompute attention over the full prefix.
- **Block** — fixed-size chunk of KV cache (default 16 tokens × num_layers × num_heads × head_dim).
- **Block table** — per-sequence array: logical block index → physical block id.
- **Continuous batching** — scheduler swaps finished sequences out / new ones in at each decode iteration, not at batch boundaries.
- **Prefix caching** — multiple sequences sharing the same physical blocks for a common prompt prefix.
- **Preemption** — under memory pressure, kick a running sequence's blocks out (swap to CPU or drop and recompute on resume).
- **RadixAttention (SGLang)** — automatic prefix sharing via a radix-tree index over all in-flight requests; supersets vLLM's per-block prefix caching.
