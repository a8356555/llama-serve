-- Schema for LlamaServe observability. The OTel ClickHouse exporter will create
-- its own `otel_*` tables; this file adds a denormalised view-table for the
-- Grafana dashboards in `observability/dashboards/`.

CREATE DATABASE IF NOT EXISTS otel;

-- High-cardinality per-request metrics, populated by LiteLLM custom_handler
-- post-call hook + downstream OTel pipeline.
CREATE TABLE IF NOT EXISTS otel.llm_requests
(
    ts                 DateTime DEFAULT now(),
    trace_id           String,
    span_id            String,
    parent_span_id     String DEFAULT '',
    service            LowCardinality(String),    -- 'litellm-gateway' / 'vllm' / 'eval-harness'
    model              LowCardinality(String),
    engine             LowCardinality(String),    -- 'vllm' / 'sglang' / 'openai' / 'gemini'
    upstream_replica   LowCardinality(String) DEFAULT '',
    prefix_hash        String DEFAULT '',         -- prefix-aware routing bucket
    prompt_tokens      UInt32,
    completion_tokens  UInt32,
    ttft_ms            Float64,
    total_ms           Float64,
    cost_usd           Float64,
    cache_hit          UInt8 DEFAULT 0,
    category           LowCardinality(String) DEFAULT '',  -- 'factual' / etc for eval-harness traffic
    case_id            String DEFAULT '',
    user_key           String DEFAULT '',
    status             LowCardinality(String),    -- 'ok' / 'error' / 'fallback'
    error_msg          String DEFAULT ''
)
ENGINE = MergeTree
PARTITION BY toYYYYMM(ts)
ORDER BY (service, model, ts)
TTL ts + INTERVAL 30 DAY;

-- Aggregated eval reports (Path 1+3 integration). Populated by harness or
-- eval/cli.py when a report is generated.
CREATE TABLE IF NOT EXISTS otel.eval_reports
(
    ts                       DateTime DEFAULT now(),
    git_sha                  String,
    model                    LowCardinality(String),
    engine_version           LowCardinality(String),
    n_cases                  UInt32,
    n_runs_per_case          UInt8,
    aggregate_pass_rate      Float64,
    aggregate_ci_low         Float64,
    aggregate_ci_high        Float64,
    factual_pass_rate        Float64 DEFAULT 0,
    instruction_pass_rate    Float64 DEFAULT 0,
    json_mode_pass_rate      Float64 DEFAULT 0,
    refusal_pass_rate        Float64 DEFAULT 0,
    code_pass_rate           Float64 DEFAULT 0,
    judge_cost_usd           Float64 DEFAULT 0
)
ENGINE = MergeTree
PARTITION BY toYYYYMM(ts)
ORDER BY (model, ts);
