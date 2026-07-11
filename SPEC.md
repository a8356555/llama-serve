# Spec: llama-serve — 降 scope 完工計畫

> Status: 既有 repo，W1 進行中；README 是 11 週宏大計畫但 Quickstart 空白
> 預算：Phase 0 = 半天、Phase 1 = 2 週末、Phase 2 = 2 週末、Phase 3 = 1 週末
> 原則：**砍到可完成的核心切片**。Aspirational README 比沒有 README 更傷。

## 命題（README 第一屏）

> 「LLM 推理服務的三個數字：TTFT、TPOT、$/1M tokens——本 repo 量測 continuous batching / prefix caching / quantization 對它們的實際影響，並用校準過的 LLM-as-judge 回答『量化之後品質掉了多少』。」

要證明的判斷力：
- LLM serving 貴在哪、怎麼量、怎麼省（**量出來的，不是背出來的**）
- Eval 的 eval：LLM-as-judge 本身怎麼校準——與其他 repo 共享同一個貫穿問題「你怎麼知道它是對的」

## Phase 0 — README 止血（半天，立刻做）

1. README 砍到只描述已完成的部分；11 週計畫全文移到 `docs/roadmap.md` 並標注「roadmap, not status」
2. 已有的 W1 數字（若有）放進 BENCHMARKS.md；沒有就寫「in progress, no numbers yet」
3. 這一步不依賴任何 GPU，先做

## Phase 1 — Serving 核心 + Benchmark harness（2 週末）

- vLLM 服務 Llama-3.2-3B（單模型即可，8B 是 backlog）
- Benchmark harness：固定 prompt 集（含長 system prompt 場景），量測併發 1/4/16/64 下的 TTFT/TPOT/throughput
- 三組對照：①continuous batching on/off（用 max_num_seqs=1 模擬 off）②prefix caching on/off（長共享前綴場景）③fp16 vs AWQ/GPTQ 量化
- 產出 FINDINGS 第一批：三張曲線圖 + 解讀（預期 vs 實測）

硬體與成本：spot GPU（如 L4/A10G）或本地卡；**cost cap $50**，harness 設計成單次 run < $5。

## Phase 2 — Eval harness + judge 校準（2 週末）

- 任務集：3 個任務類型（摘要/抽取/QA）× 每類 30 題，fp16 與量化模型各跑一遍
- LLM-as-judge 打分 → **校準**：自己人工標 60 題子集，量測 judge 與人工的 agreement / 系統性偏差（位置偏差、長度偏差）
- FINDINGS 第二批：「量化在哪類任務掉分、掉多少；judge 的可信度本身是多少」——這是本 repo 最差異化的段落，幾乎沒人做 judge 校準

## 主菜/配菜聲明（surprise 定位）

**vLLM benchmark 是紅海**（幾百篇部落格做過同樣的曲線）——它是配菜，證明基本功。**本 repo 的主菜是 Phase 2 的 judge 校準**：「我的 judge 與人工標註 agreement 只有 X%，且有系統性長度偏差——所以其他人未校準的 eval 數字該打幾折？」這個角度幾乎沒人做。README 第一屏與 writeup 都以校準為主軸。

**Hero artifact**：任務類型 × 量化方法的品質衰退熱力圖（哪類任務掉分、掉多少），角落標注 judge 的校準係數。

**生產系統連結（範例）**：
- 量化品質衰退 → 「這解釋了為什麼 Together/Fireworks 對外提供 fp8 而對品質敏感客戶保留 bf16 端點」
- prefix caching → 「vLLM 的 APC 與 Anthropic prompt caching 的計費模型都建立在這條命中率曲線上」
- judge 校準 → 「LMSYS Chatbot Arena 用人類投票就是因為 judge 偏差；我量化了這個偏差在我的任務上有多大」

**Writeup 題目方向**：「你的 LLM eval 數字該打幾折？——LLM-as-judge 校準實測」

## Phase 3 — 可觀測性收尾（1 週末）

- OTel GenAI semconv tracing + 一個 Grafana dashboard（TTFT/TPOT/queue depth/成本歸因）
- FINDINGS 收尾 + Retrospective

## 移入 backlog（docs/roadmap.md）

KServe + HPA、TensorRT-LLM 對比、multi-LoRA 調度、cost-aware gateway、semantic cache、8B parity——**全部移出主 README**。觸發條件：Phase 1–3 完成且仍有興趣。

## 必交付 Artifacts

- SPEC.md、FINDINGS.md（含三批數字）、CI（harness 的單元測試；GPU benchmark 不進 CI，本地跑結果入庫）
- ADR 至少：①為什麼 vLLM ②judge 校準方法 ③benchmark 設計（為什麼這些併發檔位/prompt 形狀）
- Non-goals：不做多模型路由、不做 fine-tuning、不追 SOTA 榜單

## 面試防守題

- TTFT 和 TPOT 分別被什麼決定？prefix cache 救哪一個？
- Continuous batching 為什麼能提吞吐？代價是什麼？
- 量化掉多少品質你怎麼量？你的 judge 可信嗎？（→ 指著校準數字回答）
- $/1M tokens 怎麼算？哪個因素影響最大？
