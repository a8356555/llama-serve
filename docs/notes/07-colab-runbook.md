# Colab-First Runbook — Path 1 / 2 / 3 端到端

> **Date:** 2026-05-24
> **Purpose:** 不需要本地 GPU，用 Colab Free + Mac + Modal 完成 W5-W10 的核心 inference / gateway / observability 工作。
> **預期總時間:** Path 1 (1.5 hr) + Path 2 (2-3 days) + Path 3 (2-3 days)
> **預期成本:** Colab Free + Modal $30/月 free credits + ngrok free = NT$0

---

## Why 這份 Runbook 存在（真實 driver，不是 portfolio padding）

LlamaServe 不是獨立的學習 project — 它是**我手上幾個既有 LLM-based 專案共用的 infra**：

- **ragq**（OSS RAG quality eval CLI，Phase 7 distribution 中）— LLM-as-judge × 用戶 × 每日 evals 會讓 API 帳單線性放大，自架 8B judge 能省 75%+
- **eval harness**（本 repo W3-4）— 需要 SUT (system under test) 讓 50-prompt golden set 跑得起來
- **agentic-music-stack**（concept isolation / suno prompt grammar / arrangement density）— 每個 skill 都打 LLM
- 個人日常 RAG / 工具 — 隱私 + 成本 + 低延遲

Path 1-3 對應到的真實痛點：

| Path | 解的真實問題 |
|---|---|
| **Path 1 vLLM** | ragq judge 跑哪、eval harness 打哪、music skills 路由到哪 |
| **Path 2 Gateway** | multi-project 共用 model 不踩彼此 / 加 ragq 即時 quality gate / fallback 不讓 ragq 用戶看到 outage |
| **Path 3 Observability** | 看跨專案 LLM 跑多少錢 / quality drift / SLO 守不守得住 |

> **Interview narrative 寫得起來不是「我做了這個 project」**，而是「我有 4 個 LLM 專案共用這個 infra，這是 cost / quality dashboard」。Anchor 是已經存在的需求，不是面試前生出來的。

---

## 整體架構

```
                                  你的 Mac
       ┌─────────────────────────────────────────────────────────┐
       │                                                         │
       │  ┌─── Path 2 LiteLLM Gateway (port 4000) ────────────┐  │
       │  │                                                   │  │
       │  │   Routes → cache → backpressure → ragq quality   │  │
       │  │                                                   │  │
       │  └──────────────────────┬────────────────────────────┘  │
       │                         │                                │
       │  ┌────────────────────  ▼  ────────────────────────────┐│
       │  │ Eval Harness (Python) — calls Gateway              ││
       │  └──────────────────────┬────────────────────────────┘  │
       │                         │                                │
       │  ┌────────── Path 3 docker-compose ─────────────────┐   │
       │  │  otel-collector (4317) ← LiteLLM + vLLM 推 trace  │   │
       │  │  ClickHouse (9000)                                │   │
       │  │  Grafana (3000)                                   │   │
       │  └───────────────────────────────────────────────────┘   │
       │                                                         │
       └───────────────────────────┬─────────────────────────────┘
                                   │ HTTPS via ngrok tunnel
                                   ▼
                       ┌─────────────────────────┐
                       │ Colab Free T4 16GB      │
                       │  Path 1 vLLM 0.7        │
                       │  + Llama-3.2-3B/Qwen   │
                       │  + ngrok tunnel         │
                       └─────────────────────────┘
```

---

## Prerequisites 一次性設定（30 分鐘）

### 1. HuggingFace
- 註冊帳號 → https://huggingface.co
- 接受 Llama-3.2 license → https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct
- 拿 access token → Settings → Access Tokens → "read" 等級即可

### 2. ngrok（讓 Mac 能連 Colab）
- 註冊 → https://ngrok.com
- 拿 authtoken → Dashboard → Your Authtoken

### 3. Modal（Path 1 second-stage 用）
- 註冊 → https://modal.com（送 $30/月 free credits）
- `pip install modal` 在 Mac 上
- `modal token new`

### 4. Mac 端 Python venv（你已經有）
```bash
cd ~/Projects/alan/llama-serve
source .venv/bin/activate
```

### 5. Docker Desktop（Path 3 用）
- 已裝過跳過。沒裝 → https://docker.com/products/docker-desktop

---

# PATH 1 ─ Colab vLLM + Mac Harness 端到端

> **目標：** 拿到第一份真實 EvalReport.json，驗證整個 Phase 1 pipeline 通。
> **時間：** 1.5 hr（包含設定）

## Phase 1A · Colab 啟動 vLLM（30 min）

### Step 1.1 開新 Colab notebook
- https://colab.research.google.com → 新筆記本
- 命名：`llama-serve-vllm-bench`
- **重要**：Runtime → Change runtime type → **T4 GPU**
- 驗證：
```python
!nvidia-smi
# 應該看到 Tesla T4, 15GB VRAM
```

### Step 1.2 Clone repo + 設環境變數

```python
!git clone https://github.com/a8356555/llama-serve.git
%cd llama-serve

import os
os.environ["HF_TOKEN"] = "hf_..."           # huggingface.co/settings/tokens
os.environ["NGROK_AUTH_TOKEN"] = "..."      # dashboard.ngrok.com/get-started/your-authtoken
```

> **備案**：如果 Llama-3.2 還沒被你 HF 帳號 approve，後面 Step 1.4 設 `MODEL=Qwen/Qwen2.5-3B-Instruct`（不需 license approval）。

### Step 1.3 一次性 setup（~2 min）

```python
!bash scripts/colab_setup.sh
```

預期輸出：印出 GPU info、安裝 vLLM、HF 登入。

### Step 1.4 啟 vLLM + ngrok（cell 持續執行 = server 活著）

```python
!python scripts/colab_serve.py
```

或換模型：
```python
!MODEL=Qwen/Qwen2.5-3B-Instruct python scripts/colab_serve.py
```

預期輸出（3-5 分鐘後）：
```
============================================================
PUBLIC URL: https://xxxx.ngrok-free.app
MODEL:      meta-llama/Llama-3.2-3B-Instruct
============================================================

On your Mac, run:
  python -m scripts.run_eval_against_endpoint \
    --base-url https://xxxx.ngrok-free.app \
    --model meta-llama/Llama-3.2-3B-Instruct \
    --engine-version vllm-0.7.0
```

> **這個 cell 不會結束** — 它在持續餵 vLLM server。要關掉就按 cell 的 ⏹️ stop。

### ✅ Checkpoint 1A
- Colab cell 還在跑（左邊小圓圈轉中）
- 拿到一個 `https://xxxx.ngrok-free.app` URL
- 從 Mac 測：
```bash
curl https://xxxx.ngrok-free.app/v1/models
```
有回應 = 通了

---

## Phase 1B · Mac 端執行 eval（5 min）

> **代碼已就緒** — `inference/clients/openai_compat.py` 和 `scripts/run_eval_against_endpoint.py` 已 land 在 repo（commit `8b48455` + audit fix `244b9c2`），不需要再寫。直接跳到 Step 1.6 跑。
>
> 想知道 client / driver 內部長什麼樣，看 [client source](../../inference/clients/openai_compat.py) / [driver source](../../scripts/run_eval_against_endpoint.py)。

### Step 1.6 跑！

```bash
cd ~/Projects/alan/llama-serve
source .venv/bin/activate

python -m scripts.run_eval_against_endpoint \
    --base-url https://xxxx.ngrok-free.app \
    --model meta-llama/Llama-3.2-3B-Instruct \
    --engine-version vllm-0.7.0
```

預期：
- ~3-5 分鐘跑完 50 cases × 3 seeds（T4 不是飛快）
- 印出 pass rate + per-category
- 存出 `reports/<sha>-Llama-3.2-3B-Instruct.json`

### ✅ Checkpoint 1B
- 第一份真實 EvalReport.json 在 `reports/` 裡
- pass rate 可能介於 50-80%（model 不大，golden set 有難度）
- 拍照存證 — interview narrative anchor

---

## Phase 1C · 第一次 insight + commit（15 min）

### Step 1.11 開 report 看
```bash
.venv/bin/python -c "
import json
r = json.load(open('reports/<檔名>.json'))
# 找 fail 的 case 看 response
for c in r['cases'][:5]:
    print(c['case_id'], 'pass=', c['passed'], 'response=', c['response'][:80])
"
```

### Step 1.12 寫 ADR-001 verification

新增 `docs/decisions/ADR-001c-w2-bench-result-3b.md`（簡短）：

```markdown
# ADR-001c: W2 baseline benchmark — Llama-3.2-3B on Colab T4

- Date: 2026-05-24
- Status: Recorded
- Source: reports/<sha>-Llama-3.2-3B-Instruct.json

## Result

| Metric | Value |
|---|---|
| Aggregate pass rate | X% [CI low%, high%] |
| Factual | X% |
| Instruction | X% |
| JSON mode | X% |
| Refusal | X% |
| Code | X% |
| Total runs | 150 (50 × 3 seeds) |
| Total time | ~X min |
| Hardware | Colab Free T4 16GB |
| Engine | vLLM 0.7.0, prefix-caching ON, T=0 |

## Observations

- (fill in: which categories struggled, any obvious patterns)
- (fill in: TTFT estimate from latency_ms in runs)

## Next

- Re-run with Qwen2.5-3B-Instruct for cross-model baseline
- Run SGLang side-by-side per docs/notes/04 spec (W2 Task 13)
```

### Step 1.13 Commit

```bash
git add inference/clients/ scripts/run_eval_against_endpoint.py \
    docs/decisions/ADR-001c-w2-bench-result-3b.md
git add reports/  # 如果想存 report 進 repo（建議）
git commit -m "feat(inference): OpenAI-compat client + first end-to-end eval on Colab T4"
```

### ✅ Path 1 完成
- 你現在有：可重複使用的 `OpenAICompatClient`、可 commit 的 driver script、第一份真實 EvalReport、ADR-001c 紀錄
- 之後任何時候只要 ngrok URL 給對，就能再跑

---

# PATH 2 ─ LiteLLM Gateway

> **目標：** 在 Mac 跑一個 gateway 接 Colab vLLM 上游，加 cache + 真實使用場景。
> **時間：** 2-3 days
> **真實 driver：** ragq 後端的 multi-model routing + cache + cost tracking。

## Phase 2A · LiteLLM proxy 設定（1 hr）

### Step 2.1 安裝
```bash
.venv/bin/pip install 'litellm[proxy]>=1.40.0'
```

### Step 2.2 寫 config 指到 Colab vLLM

建立 `gateway/litellm_config.yaml`：

```yaml
model_list:
  - model_name: llama-3-3b
    litellm_params:
      model: openai/meta-llama/Llama-3.2-3B-Instruct
      api_base: https://xxxx.ngrok-free.app/v1
      api_key: dummy  # vLLM 不檢查
  - model_name: llama-3-3b-fallback
    litellm_params:
      model: openai/gpt-4o-mini
      api_key: os.environ/OPENAI_API_KEY

router_settings:
  routing_strategy: simple-shuffle
  num_retries: 2
  timeout: 30
  fallbacks:
    - llama-3-3b: ["llama-3-3b-fallback"]

litellm_settings:
  cache: true
  cache_params:
    type: local  # 之後可換 redis
    ttl: 600

general_settings:
  master_key: sk-local-dev-only
```

### Step 2.3 啟動
```bash
.venv/bin/litellm --config gateway/litellm_config.yaml --port 4000
```

### Step 2.4 測
```bash
curl http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer sk-local-dev-only" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-3-3b",
    "messages": [{"role":"user","content":"What is 2+2?"}],
    "max_tokens": 50
  }'
```

→ 第二次同樣請求應該 cache hit（看 LiteLLM log）

### ✅ Checkpoint 2A
- Gateway 在 port 4000 跑
- Cache 生效
- Fallback 設好（如果 ngrok 斷會自動掉 GPT）

---

## Phase 2B · 改 Harness 走 Gateway（30 min）

### Step 2.5 driver 加參數
跑：
```bash
.venv/bin/python scripts/run_eval_against_endpoint.py \
    --base-url http://localhost:4000 \
    --model llama-3-3b
```

→ 一模一樣的 50-prompt eval，但這次經過 gateway，可以驗 cache 效率 / fallback 行為

### ✅ Checkpoint 2B
- Pass rate 跟 Path 1 直接打 vLLM **應該幾乎一樣**（不一樣就 debug gateway 沒亂改 prompt）
- 第二次跑同樣 eval 速度應該快很多（cache hit）

---

## Phase 2C · Prefix-aware routing（1 day）

### Step 2.6 寫 custom router

建立 `gateway/prefix_router.py`：

```python
"""Custom LiteLLM router that hashes the prompt prefix to consistently route
shared-prefix requests to the same upstream replica, improving KV-cache hit rate.

References:
- vLLM --enable-prefix-caching
- docs/notes/01-paged-attention.md §"Prefix sharing"
"""

from __future__ import annotations

import hashlib
from typing import Any


PREFIX_LEN = 200  # tokens; ~800 chars


def select_upstream(prompt: str, replicas: list[str]) -> str:
    if not replicas:
        raise ValueError("no replicas")
    prefix = prompt[:PREFIX_LEN * 4]  # rough char-token ratio
    h = int(hashlib.sha256(prefix.encode()).hexdigest(), 16)
    return replicas[h % len(replicas)]
```

### Step 2.7 接到 LiteLLM 的 custom routing hook
LiteLLM 1.40+ 支援 pre-call hook。寫 `gateway/custom_handler.py`：

```python
# https://docs.litellm.ai/docs/proxy/call_hooks
from litellm.integrations.custom_logger import CustomLogger


class PrefixAwareLogger(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        from gateway.prefix_router import select_upstream
        prompt = data["messages"][-1]["content"]
        # Tag the request with a routing hint your model_list can use
        data["metadata"] = data.get("metadata", {})
        data["metadata"]["prefix_hash"] = select_upstream(prompt, ["a", "b", "c"])
        return data


proxy_handler = PrefixAwareLogger()
```

加進 `litellm_config.yaml`：
```yaml
general_settings:
  custom_handler: gateway.custom_handler.proxy_handler
```

### Step 2.8 寫 ADR-008

`docs/decisions/ADR-008-router-policy.md`：

```markdown
# ADR-008: Router policy for LlamaServe gateway

## Decision
- Strategy: prefix-aware hash routing for high-prefix-overlap workloads (RAG, multi-turn chat); simple-shuffle for random short.
- Fallback: gpt-4o-mini when Colab vLLM unreachable (ngrok flake or session disconnect).
- Cache: local LRU, TTL 10 min, scope per-tenant.

## Why
- KV-cache hit rate scales with consistent routing of shared-prefix sequences (PagedAttention paper §3).
- Fallback to commercial API prevents ragq users seeing failures during dev disconnects.

## Trade-offs
- Hash router has cold-replica problem when prefix distribution is skewed → benchmark needed.
- Cache invalidation on prompt edit is "wait for TTL", not push-based — acceptable for our QPS.
```

### Step 2.9 寫 ADR-009 cache strategy
類似格式，記錄 cache key 是什麼、命中率怎麼量、什麼時候停用。

### ✅ Checkpoint 2C
- Prefix router 接好（即使只有 1 個 upstream 也接著，之後加更多 replica 才 meaningful）
- 兩個 ADR 落地

---

## Phase 2D · ragq quality gate integration（1 day，等 ragq Phase 7 ship 後做）

當 ragq 有 Python 套件後：

### Step 2.10 ragq 當 runtime quality gate
寫 `gateway/quality_gate.py`：

```python
"""Post-call hook: run ragq judge on the response. If quality score < threshold,
return a retry-with-fallback signal. Tied to ADR-009b (TODO write).
"""

from litellm.integrations.custom_logger import CustomLogger


class RagqQualityGate(CustomLogger):
    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        # Import only when used (ragq is heavy)
        # from ragq import score_response  # actual import once ragq pypi ships
        # score = score_response(prompt=data["messages"][-1]["content"],
        #                        response=response.choices[0].message.content)
        # if score < 0.6:
        #     # signal LiteLLM to retry on fallback
        #     raise Exception("quality_low_retry")
        return response
```

→ 這是 **ragq + LlamaServe 兩專案互相加分**的核心整合點。寫一篇 blog 講這個 = 直接是 Anthropic / Cresta 等公司面試素材。

### ✅ Path 2 完成（不含 ragq 部分）
- Gateway 在跑、cache 生效、ADR-008/009 寫好
- ragq 整合等 ragq Phase 7 ship 再做

---

# PATH 3 ─ Observability (OTel + ClickHouse + Grafana)

> **目標：** 把 vLLM + LiteLLM + Harness 的請求全部 trace 進 ClickHouse，Grafana 出 SLO + cost dashboard。
> **時間：** 2-3 days
> **真實 driver：** ragq 用戶要看自己的 cost、你要 SLO gate deploy、你的 DE 經驗放大鏡。

## Phase 3A · docker-compose stack（1 hr）

### Step 3.1 建檔
建 `observability/docker-compose.yml`：

```yaml
services:
  otel-collector:
    image: otel/opentelemetry-collector-contrib:0.95.0
    command: ["--config=/etc/otel-collector-config.yaml"]
    volumes:
      - ./otel-config.yaml:/etc/otel-collector-config.yaml:ro
    ports:
      - "4317:4317"   # OTLP gRPC
      - "4318:4318"   # OTLP HTTP

  clickhouse:
    image: clickhouse/clickhouse-server:24.3
    ports:
      - "8123:8123"   # HTTP
      - "9000:9000"   # native
    environment:
      CLICKHOUSE_USER: default
      CLICKHOUSE_PASSWORD: clickhouse
    volumes:
      - clickhouse-data:/var/lib/clickhouse
      - ./schema.sql:/docker-entrypoint-initdb.d/schema.sql:ro

  grafana:
    image: grafana/grafana:10.4.0
    ports:
      - "3000:3000"
    environment:
      GF_SECURITY_ADMIN_PASSWORD: admin
    volumes:
      - grafana-data:/var/lib/grafana
      - ./grafana-datasources.yaml:/etc/grafana/provisioning/datasources/datasources.yaml:ro

volumes:
  clickhouse-data:
  grafana-data:
```

### Step 3.2 寫 otel-collector config
建 `observability/otel-config.yaml`：

```yaml
receivers:
  otlp:
    protocols:
      grpc:
        endpoint: 0.0.0.0:4317
      http:
        endpoint: 0.0.0.0:4318

processors:
  batch:

exporters:
  clickhouse:
    endpoint: tcp://clickhouse:9000
    database: otel
    username: default
    password: clickhouse
    ttl: 720h
  debug:
    verbosity: detailed

service:
  pipelines:
    traces:
      receivers: [otlp]
      processors: [batch]
      exporters: [clickhouse, debug]
    metrics:
      receivers: [otlp]
      processors: [batch]
      exporters: [clickhouse]
```

### Step 3.3 ClickHouse schema
建 `observability/schema.sql`：

```sql
CREATE DATABASE IF NOT EXISTS otel;

-- 簡化版；正式版讓 collector 的 clickhouse exporter 自動建
CREATE TABLE IF NOT EXISTS otel.llm_requests
(
  ts DateTime DEFAULT now(),
  trace_id String,
  span_id String,
  model String,
  engine String,
  prompt_tokens UInt32,
  completion_tokens UInt32,
  ttft_ms Float64,
  total_ms Float64,
  cost_usd Float64,
  category String,        -- factual / instruction / ...
  cache_hit UInt8,
  status String,
  error_msg String DEFAULT ''
)
ENGINE = MergeTree
ORDER BY (model, ts);
```

### Step 3.4 Grafana datasource
建 `observability/grafana-datasources.yaml`：

```yaml
apiVersion: 1
datasources:
  - name: ClickHouse
    type: grafana-clickhouse-datasource
    access: proxy
    url: http://clickhouse:8123
    secureJsonData:
      password: clickhouse
    jsonData:
      defaultDatabase: otel
      username: default
```

### Step 3.5 起來
```bash
cd ~/Projects/alan/llama-serve/observability
docker-compose up -d
```

驗證：
- http://localhost:3000 → Grafana login (admin / admin)
- http://localhost:8123/play → ClickHouse SQL playground

### ✅ Checkpoint 3A
- 三個 service 都跑
- Grafana 能看到 ClickHouse 為 datasource

---

## Phase 3B · Instrument LiteLLM（1 hr）

### Step 3.6 LiteLLM OTel 接線
LiteLLM 內建 OTel。在 `litellm_config.yaml` 加：

```yaml
litellm_settings:
  callbacks: ["otel"]

environment_variables:
  OTEL_EXPORTER_OTLP_ENDPOINT: http://localhost:4317
  OTEL_SERVICE_NAME: litellm-gateway
```

重啟 LiteLLM → 跑一個 request → otel-collector log 應該看到 trace。

### Step 3.7 自定義 metric — cost / category
在 Path 2 的 `custom_handler.py` 加 post-call hook，把 `model / tokens / cost / category` 寫進 OTel span attributes，collector 那邊抓出來進 ClickHouse `llm_requests` 表。

### ✅ Checkpoint 3B
- 在 ClickHouse 跑 `SELECT count() FROM otel.llm_requests` 看到大於 0

---

## Phase 3C · Grafana dashboard（1 day）

### Step 3.8 建三個 panel
1. **TTFT p50 / p95 / p99 over time**
   ```sql
   SELECT ts,
     quantile(0.5)(ttft_ms) p50,
     quantile(0.95)(ttft_ms) p95,
     quantile(0.99)(ttft_ms) p99
   FROM otel.llm_requests
   WHERE ts > now() - INTERVAL 1 HOUR
   GROUP BY ts ORDER BY ts
   ```
2. **Cost burn rate**
   ```sql
   SELECT toStartOfHour(ts) hr, sum(cost_usd) cost
   FROM otel.llm_requests
   GROUP BY hr ORDER BY hr
   ```
3. **Per-category pass rate**（接 EvalReport 進 ClickHouse 表）

### Step 3.9 寫 SLO 定義

建 `docs/decisions/ADR-013-slo-framework.md`:

```markdown
# ADR-013: SLO framework for LlamaServe

## Service Level Objectives
- TTFT p99 ≤ 500ms (over rolling 7-day window)
- Cost per request p95 ≤ NT$0.05
- Availability ≥ 99.5%（excluding planned downtime）
- Quality regression ≤ 5% absolute drop in eval CI

## Error Budget
- TTFT p99: 0.5% of requests can violate → if more than 0.5% in 7d, freeze new deploys
- Cost: hourly burn rate alert if >NT$50/hr

## Why these levels
- 99.5% (not 99.9%): LLM has irreducible non-determinism + Colab/ngrok flakiness; 99.9% is theatre at this scale
- TTFT 500ms: based on first-run measurements showing T4 p95 ≈ 400ms
```

### ✅ Checkpoint 3C
- Grafana 有三個 panel 在動
- SLO ADR 落地

---

## Phase 3D · 接 Harness 進 OTel（半天）

### Step 3.10 Harness 推 trace
改 `eval/harness.py`：每個 `_run_one` 開一個 span，attribute 帶 case_id / category / runner_scores。

```python
# 在 harness.py 加：
from opentelemetry import trace
tracer = trace.get_tracer("llama-serve.eval")

# 在 _run_one：
with tracer.start_as_current_span("eval.case") as span:
    span.set_attribute("case_id", case.id)
    span.set_attribute("category", case.category)
    span.set_attribute("seed", seed)
    response, latency_ms = await self.client.generate(case.prompt, seed)
    span.set_attribute("latency_ms", latency_ms)
    span.set_attribute("passed", run.passed)
```

→ 你跑 `scripts/run_eval_against_endpoint.py` 時，每個 case 都進 OTel。

### ✅ Path 3 完成
- 三個 panel 動起來
- SLO ADR 寫好
- Eval run 全部進 trace
- **interview narrative**：「我有 production-grade observability，跑一次 eval 就在 ClickHouse 看得到 per-category p99、cost / 1k tokens、quality regression」

---

# 全部走完的成果

跑完 Path 1 + 2 + 3 後你會擁有：

| 證據 | 在哪 |
|---|---|
| 真實 vLLM 跑出的 EvalReport.json | `reports/*.json` |
| OpenAI-compat client（可重用）| `inference/clients/openai_compat.py` |
| LiteLLM gateway config + prefix router + cache | `gateway/` |
| ADR-008（router）+ ADR-009（cache）+ ADR-013（SLO）| `docs/decisions/` |
| ClickHouse trace data | docker-compose volume |
| Grafana dashboard JSON export | `observability/dashboards/` |
| Per-category SLO 定義 | ADR-013 |
| Eval 進 OTel span，端到端可追 | code |

**Interview narrative 端到端打通**：
> 「我 self-host Llama-3.2-3B 在 Colab T4，前端 LiteLLM gateway 加 prefix-aware router + cache，全部 instrument 進 OTel + ClickHouse + Grafana，SLO 是 p99 TTFT < 500ms + 退步 ≥ 5% 自動 block deploy。所有設定都有 ADR 紀錄 trade-off。」

---

# 常見問題

**Q: Colab T4 session 斷了怎麼辦？**
A: 重開 notebook → 重跑 Step 1.4-1.6 → ngrok URL 變 → 在 LiteLLM config 改新 URL → 重啟 gateway。約 5 分鐘。

**Q: ngrok 免費版 URL 每次重啟都變，怎麼辦？**
A: 對 dev 還好，每次改 config。若想永久 URL → ngrok paid（US$8/月）或 Cloudflare Tunnel（免費永久）。

**Q: Llama-3.2 HF approval 還沒下來？**
A: 用 `Qwen/Qwen2.5-3B-Instruct` 替代（無需 license approval、品質相近）。所有步驟一樣。

**Q: Mac 16GB RAM 跑 docker stack 會不會卡？**
A: ClickHouse + Grafana + otel-collector 約吃 1-2GB。沒問題。

**Q: vLLM 啟動就 OOM？**
A: 降 `--gpu-memory-utilization 0.7`、加 `--max-model-len 2048`、或換 1B 模型。

**Q: 每天都要重設 Colab 一次嗎？**
A: 對。Colab Free 是「玩」不是「永久 serving」。要 24/7 → 改 Modal serverless（見 Prerequisites）。
