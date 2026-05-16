# Related Work Survey — LLM Inference Systems 2023-2026

> **Scope:** Papers / systems materially relevant to LlamaServe scope (single-replica + distributed inference, KV cache, scheduling, attention algorithms). Not training, not pretraining-era model architecture.
>
> **Goal:** When asked at an interview "how does your eval / scheduling / quantization / multi-LoRA work compare to X paper" — have one-paragraph answer ready for every X below.
>
> **Anchor (already covered in notes/01):** Kwon et al., *PagedAttention*, SOSP 2023.

---

## 1. KV-cache memory management (the PagedAttention lineage)

The space PagedAttention defined. Six relevant systems.

### vAttention — Prabhu et al., MSR India, 2024
- arXiv: 2405.04437
- **Idea:** PagedAttention's logical→physical indirection is implemented in software (block tables). vAttention argues: just use CUDA's built-in virtual memory (`cuMemMap`, `cuMemCreate`) so that contiguous **virtual** addresses back onto non-contiguous **physical** GPU pages. Attention kernels stay unmodified (no block-table lookup in the kernel).
- **Result claim:** ~10-15% kernel throughput improvement on the same workload as vLLM, simpler integration with custom attention kernels (FlashAttention variants).
- **LlamaServe implication:** Mention in ADR-001 as an "alternative within the same design space"; vLLM is moving toward vAttention-style backends in 2025+.

### Mooncake — Qin et al., Moonshot AI, FAST 2025
- arXiv: 2407.00079
- **Idea:** KVCache-centric **disaggregated** architecture. Prefill cluster + decode cluster + dedicated KV cache cluster (CPU DRAM + SSD + remote replicas). KV cache is treated like a distributed object store, not a per-replica detail. Kimi (their chat product) reports >50% cost reduction.
- **LlamaServe implication:** Foundational reference for W9 gateway + W11 multi-tenancy story. Even if we don't implement disaggregation, the ADR should explain why we don't (single-replica scope, no 2×H100).

### LMCache — Tensormesh / Chicago, 2024-2025
- https://lmcache.ai
- **Idea:** Tiered KV cache extending vLLM's GPU HBM (Tier 1) to CPU RAM (Tier 2) and SSD (Tier 3). Hit-ratio focused: under chat workloads with re-visits, total cache size matters more than fastest tier. Now production-integrated on Google Cloud GKE.
- **LlamaServe implication:** Relevant for W11 (multi-LoRA / multi-tenant — large effective KV working sets) and as a benchmark target for ragq's RAG eval workloads. **Not** in LlamaServe scope but reference it in ROADMAP.

### kvcached — UCSD/Berkeley, 2025
- ML library for **virtualised, elastic** KV cache for serving on shared GPUs (multiple models co-located). Block-table style but designed for elasticity, shrinking/growing per tenant.
- **LlamaServe implication:** W11 prior-art citation; demonstrates the multi-tenant KV problem is alive.

### CacheBlend — Yao et al., EuroSys 2025
- **Idea:** For RAG, multiple retrieved chunks are concatenated into the prompt. Naively, the whole prompt must be re-prefilled even if each chunk has been seen before. CacheBlend caches per-chunk KV and **selectively recomputes** only the cross-chunk attention edges that differ — typically ~10-20% of attention compute.
- **LlamaServe implication:** Direct relevance to RAG-side workloads (= ragq territory). Worth a paragraph in Blog Post #1 or in the LlamaServe × ragq integration note.

### TurboQuant / PolarQuant — Google Research, ICLR 2026
- Two-stage KV-cache quantization: random orthogonal rotation (Polar) then quantize. Addresses systematic bias in standard per-token quantization. Reported memory ~50% reduction with near-lossless accuracy on long context.
- **LlamaServe implication:** Reference in W7 (quantization × per-task × per-size). Probably not implement-it material; cite as state-of-art comparison point.

---

## 2. KV-cache token-level eviction & compression

Different from §1 (which is about *where* KV lives). This is about *which tokens to keep*.

### H2O (Heavy-Hitter Oracle) — Zhang et al., NeurIPS 2023
- arXiv: 2306.14048
- **Idea:** Empirically, a small fraction of past tokens dominate attention scores throughout decoding ("heavy hitters"). Keep only heavy hitters + the most recent window; evict the rest. ~5× memory reduction with marginal quality loss on summarization / long QA.
- **Limitation:** Greedy heuristic; per-layer-per-head heavy hitter identification adds overhead; long-context quality cliffs reported in 2024 follow-ups.

### StreamingLLM (attention sinks) — Xiao et al., ICLR 2024
- arXiv: 2309.17453
- **Idea:** The first few tokens of any sequence are disproportionately attended to (attention sinks). Keep the first 4 tokens + sliding window of recent N. Enables effectively infinite-context decoding without quality collapse, with bounded KV.
- **Status:** Widely deployed (vLLM, HF transformers, TGI all support attention sinks). Practical and simple.
- **LlamaServe implication:** Mention in observability / KV pressure context (W10). Not directly implemented.

### SnapKV / Quest / KIVI / KVQuant — 2024 cluster
- **SnapKV** (Li et al., 2024): observe query patterns at the end of the prompt to select which past tokens stay.
- **Quest** (Tang et al., 2024): query-aware sparse attention — only attend to KV pages with high relevance score.
- **KIVI** (Liu et al., 2024): per-channel asymmetric INT2 quantization for KV cache.
- **KVQuant** (Hooper et al., 2024): mixed-precision KV quantization with outlier handling.
- **LlamaServe implication:** These belong in the W7 quantization matrix as comparison points. We probably won't implement them — cite numbers, report our vLLM `--kv-cache-dtype fp8` results, contrast.

### ChunkKV — ICLR 2025
- Compress at **semantic chunk** boundaries instead of token boundaries. Preserves linguistic structure for long-context reasoning.
- **LlamaServe implication:** Roadmap-only. Interesting if we revisit RAG eval drift in W12+.

### DeepMind 2× faster inference (mid-2025)
- 2× inference speed + ~50% KV memory reduction claim. Not yet verified which specific paper this references; likely a Gemini-line internal optimization (latent-space compression or learnable KV projection). Track but don't over-cite.

---

## 3. Scheduling (the Orca lineage)

Scheduling determines *which* sequences are in the batch each iteration.

### Orca — Yu et al., OSDI 2022
- Foundational: **iteration-level scheduling**. New requests can join the batch mid-decode. Pre-requisite for everything in §1-§2 to be useful.

### Sarathi / Sarathi-Serve — Agrawal et al., MSR India, OSDI 2024
- arXiv: 2403.02310 (Serve), 2308.16369 (original Sarathi)
- **Idea:** Chunked prefill. Prefill is compute-bound and blocks decode (which is memory-bound). Split a long prefill into chunks of ~512-2048 tokens; **piggyback** decode tokens onto every prefill-chunk batch. Result: stall-free schedule, higher GPU utilisation, much better tail latency under mixed workloads.
- **Status:** Now integrated into vLLM (`--enable-chunked-prefill`), SGLang, TensorRT-LLM. **De facto standard in 2025**.
- **LlamaServe implication:** Mention chunked prefill is ON in our benchmark setup (W1-2). Don't claim novelty — claim awareness.

### FastServe — Wu et al., 2023
- arXiv: 2305.05920
- **Idea:** Preemptive scheduling with multi-level feedback queue to avoid head-of-line blocking from long prefills.
- **Status:** Some ideas absorbed into vLLM's preemption logic; not a separately deployed system.

### DeepSpeed-FastGen / DeepSpeed-MII — MSR, 2023-2024
- Dynamic SplitFuse — similar idea to Sarathi (split long prefills). Closer to first commercial deployment of this idea.

---

## 4. Disaggregated prefill / decode

The big architectural shift of 2024-2025. *Prefill is compute-bound, decode is memory-bound — running them on the same GPU is a bad fit.*

### Splitwise — Patel et al., MSR + UWashington, ISCA 2024
- arXiv: 2311.18677
- **Idea:** Run prefill on a high-FLOPS GPU (H100), decode on a memory-bandwidth-optimised GPU (A100). KV cache transferred via NVLink/InfiniBand. Energy-efficiency framing.

### DistServe — Zhong et al., UCSD (Hao AI Lab), OSDI 2024
- arXiv: 2401.09670
- **Idea:** Same disaggregation as Splitwise, **goodput** (not throughput) as the optimisation target — # requests/sec meeting SLO, not raw tokens/sec.
- **Adoption timeline (from haoailab.com 2025 blog):** *Pushed back on by OSS community throughout 2024; suddenly became default in 2025. Now in NVIDIA Dynamo, llm-d, Ray Serve LLM, SGLang, vLLM, LMCache, Mooncake.*

### Mooncake — see §1.

### DuetServe — 2025 (arXiv 2511.04791)
- **Idea:** Harmonise prefill/decode without strict disaggregation; dynamic allocation under varying request mix. Treats the prefill-vs-decode trade-off as a continuous control problem.

### FlowKV — 2025 (arXiv 2504.03775)
- **Idea:** Disaggregated inference with low-latency KV transfer + load-aware scheduling. Addresses the inter-cluster KV transfer bottleneck explicitly.

### LlamaServe implication for §4
- We're single-replica through W11. Disaggregation belongs in ROADMAP / Blog post #6 (state-of-art retrospective). The W8 NVIDIA Stack chapter is a good place to discuss why TRT-LLM started supporting disaggregation in 2024 (`executor.cpp` / Dynamo).

---

## 5. Speculative decoding (acceleration via parallelism in tokens)

The other big throughput lever, orthogonal to scheduling / KV mgmt.

### Speculative Decoding (canonical) — Leviathan et al., Google, ICML 2023
- arXiv: 2211.17192
- **Idea:** A small "draft" model generates K candidate tokens cheaply; the target model verifies all K in one parallel forward pass. Accepted tokens are committed; on rejection, fall back to one token. **2-3× wall-clock speedup**, exact same output distribution.

### Medusa — Cai et al., 2024
- arXiv: 2401.10774
- **Idea:** No separate draft model. Attach multiple decoding heads to the target model's final layer; each head predicts one of the next K tokens. Tree-attention verification. Simpler training (just self-distill).

### Lookahead Decoding — Fu et al., 2024
- **Idea:** No draft model and no extra training. Maintain an n-gram cache from past generations; predict ahead by re-using n-grams. Better for repetitive workloads (code, structured output).

### EAGLE-1 / 2 / 3 — Li et al., 2024-2025
- arXiv: 2401.15077 (E1, ICML'24), 2406.16858 (E2, EMNLP'24), E3 (NeurIPS'25)
- **Idea:** Speculative decoding done at the **feature** level (second-to-top hidden state) instead of token level. E2 dynamically grows/prunes the draft tree using confidence scores; E3 fuses low/mid/high features instead of only the top.
- **Benchmark:** On MT-bench, EAGLE is **3× vanilla, 2× Lookahead, 1.6× Medusa**.
- **Status (2026):** EAGLE-3 is the strongest open speculative-decoding family. vLLM has an open issue for first-class EAGLE support (#2791 thread).

### LlamaServe implication
- We don't ship speculative decoding (out of scope). But the W8 TRT-LLM chapter must show awareness — TRT-LLM has native EAGLE/Medusa support. One sentence in BENCHMARKS.md: *"Speculative decoding disabled in all runs to keep comparisons clean."*

---

## 6. Attention algorithm innovations (kernel-level)

### FlashAttention v1/v2/v3 — Tri Dao et al.
- v1 (2022, NeurIPS): IO-aware tiled attention. Made long-context training tractable.
- v2 (2023, arXiv 2307.08691): better warp partitioning, ~2× v1 on A100.
- v3 (2024, arXiv 2407.08608): Hopper-specific (FP8, async TMA, async warp groups). ~1.5-2× v2 on H100; FP8 throughput close to FP16 on H100.
- **LlamaServe implication:** vLLM uses FlashAttention-2 by default; FA-3 on H100. We mention this in BENCHMARKS.md GPU-version table. **W8 TRT-LLM chapter** must note TRT-LLM has its own attention kernels (`flashinfer` integration).

### RadixAttention — Zheng et al., SGLang, 2024
- arXiv: 2312.07104
- **Idea:** Automatic prefix sharing across **all** in-flight requests via a radix tree. Supersets vLLM's per-block prefix caching.
- **LlamaServe implication:** Covered in ADR-001 vs vLLM. Real numbers from W2 Task 13 (3B Colab compare).

### Ring Attention — Liu et al., Berkeley, 2023
- arXiv: 2310.01889
- **Idea:** Distribute attention computation across devices in a ring topology. Each device holds a Q/K/V shard; KVs rotate around the ring. Memory scales with #devices, not sequence length.
- **LlamaServe implication:** Long-context territory, beyond W11 scope. Roadmap-only.

### Infini-attention — Munkhdalai et al., Google, 2024
- arXiv: 2404.07143
- **Idea:** Compress past KV into a fixed-size compressive memory; concatenate compressive memory + local attention. Infinite context with bounded compute.
- **LlamaServe implication:** Architectural — affects model design, not serving. Not in scope.

---

## 7. Frameworks / serving stacks (not papers, but you need to name them)

| Framework | Key trait | Used in LlamaServe? |
|---|---|---|
| **vLLM** | PagedAttention; OpenAI-compat; most-deployed OSS in 2026 | ✅ primary engine |
| **SGLang** | RadixAttention; lightweight; lower mind share | ✅ W2 Task 13 compare |
| **TensorRT-LLM** | NVIDIA-stack, hand-tuned kernels, hardest to deploy | ✅ W8 chapter |
| **NVIDIA Dynamo** | NVIDIA's 2025 disaggregated stack; supersedes Triton-TensorRT-LLM | ⚠️ context only |
| **NVIDIA NIM** | NVIDIA's managed/containerised inference | ⚠️ context only |
| **Ray Serve LLM** | Anyscale; production deployment + autoscaling | reference for KServe vs Ray decision (W5-6) |
| **Modal / BentoML / Anyscale** | Serverless GPU inference | benchmark target for cost analysis |
| **Together / Fireworks / Bedrock** | Managed LLM APIs | benchmark target for cost-quality analysis |
| **llm-d** | 2025 OSS distributed serving (Red Hat / IBM) | ⚠️ context only |
| **LiteLLM** | OpenAI-compat gateway | ✅ W9 fork |
| **KServe** | Kubernetes inference standard | ✅ W5-6 |
| **DeepSpeed-FastGen / MII** | Microsoft | reference for chunked-prefill lineage |

---

## What to cite where (cheat sheet)

| Section / blog | Must-cite |
|---|---|
| ADR-001 (vLLM vs SGLang) | PagedAttention §1, RadixAttention §6, Sarathi-Serve §3 |
| ADR-002 (judge vs heuristic) | (not from this survey — eval-side, see W3-4) |
| ADR-003 (calibration) | (not from this survey) |
| W7 quantization | KIVI, KVQuant, SnapKV, TurboQuant, FlashAttention-3 |
| W8 TRT-LLM | FlashAttention-3, DistServe, Mooncake, Splitwise |
| W9 gateway | LMCache, CacheBlend, Mooncake |
| W10 observability | Sarathi-Serve (chunked prefill metrics) |
| W11 multi-LoRA | kvcached, Mooncake, CacheBlend |
| Blog Post #1 (judge calibration) | (eval-side) |
| Blog Post #6 (retrospective) | the full §4 disaggregation arc — DistServe pushback→adoption story |

---

## What I haven't covered (intentional)

- **Quantization at weight side** (AWQ, GPTQ, BitsAndBytes, FP8) — separate W7 reading list.
- **Mixture-of-Experts serving** (Switch, Mixtral, DeepSeek-V2/V3) — different scaling story; cite only if MoE comes up in W11.
- **Training-side** (FSDP, ZeRO, Megatron-style TP/PP, DeepSeek MLA training) — explicitly out of scope per A+ spec §16 (FSDP write-up only).
- **Tool use / agent serving** (function calling latency, structured output enforcement) — adjacent to ragq, not LlamaServe.

---

## Sources

- [PagedAttention paper](https://arxiv.org/abs/2309.06180)
- [Sarathi-Serve OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/agrawal)
- [DistServe arXiv 2401.09670](https://arxiv.org/abs/2401.09670)
- [DistServe retrospective blog (Hao AI Lab, 2025)](https://haoailab.com/blogs/distserve-retro/)
- [Mooncake FAST 2025 / arXiv](https://arxiv.org/abs/2407.00079)
- [EAGLE-1 paper](https://arxiv.org/abs/2401.15077)
- [EAGLE GitHub (v1/v2/v3)](https://github.com/SafeAILab/EAGLE)
- [Speculative Decoding (Leviathan, Google, ICML 2023)](https://arxiv.org/abs/2211.17192)
- [FlashAttention-3 paper](https://arxiv.org/abs/2407.08608)
- [vAttention paper](https://arxiv.org/abs/2405.04437)
- [SGLang / RadixAttention paper](https://arxiv.org/abs/2312.07104)
- [StreamingLLM paper](https://arxiv.org/abs/2309.17453)
- [H2O paper](https://arxiv.org/abs/2306.14048)
- [Infini-attention paper](https://arxiv.org/abs/2404.07143)
- [LMCache tech report](https://lmcache.ai/tech_report.pdf)
- [Awesome-LLM-KV-Cache curated list](https://github.com/Zefan-Cai/Awesome-LLM-KV-Cache)
- [KV Cache Management Survey arXiv 2412.19442](https://arxiv.org/abs/2412.19442)
- [TurboQuant / Google Research ICLR 2026](https://www.marktechpost.com/2026/04/29/top-10-kv-cache-compression-techniques-for-llm-inference-reducing-memory-overhead-across-eviction-quantization-and-low-rank-methods/)
