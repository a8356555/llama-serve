# Observability stack — OTel + ClickHouse + Grafana

> **Companion to:** Path 3 of `docs/notes/07-colab-runbook.md`.
> **What it does:** receives OTel spans from `litellm-gateway` (and optionally `eval-harness` / `vllm`), persists to ClickHouse, surfaces in Grafana.

## Start / stop

```bash
cd observability
docker-compose up -d        # boot
docker-compose down         # tear down (data persists in named volumes)
docker-compose down -v      # tear down + wipe data
```

## Endpoints (after up)

| Service | URL | Login |
|---|---|---|
| Grafana | http://localhost:3000 | `admin` / `admin` |
| ClickHouse HTTP / Play | http://localhost:8123/play | `default` / `clickhouse` |
| OTel collector OTLP gRPC | localhost:4317 | — |
| OTel collector OTLP HTTP | localhost:4318 | — |

## What ships in spans

Per `observability/schema.sql`:

- **`llm_requests`** — every LLM API call: ts, trace_id, model, engine, ttft_ms, total_ms, cost_usd, category, prefix_hash, cache_hit, status. Populated by LiteLLM custom handler + downstream OTel pipeline.
- **`eval_reports`** — every full eval run: pass_rate + CI + per-category breakdown + judge cost. Populated by `eval/cli.py` (TODO) or `scripts/run_eval_against_endpoint.py`.

## Sanity check after first run

```sql
-- 應該看到 > 0 rows after any traffic
SELECT count() FROM otel.llm_requests;

-- 最近一小時 TTFT 分位數
SELECT
    toStartOfMinute(ts) AS minute,
    quantile(0.5)(ttft_ms) p50,
    quantile(0.95)(ttft_ms) p95,
    quantile(0.99)(ttft_ms) p99
FROM otel.llm_requests
WHERE ts > now() - INTERVAL 1 HOUR
GROUP BY minute
ORDER BY minute;

-- Cost burn over time
SELECT
    toStartOfHour(ts) AS hour,
    sum(cost_usd) AS cost
FROM otel.llm_requests
GROUP BY hour
ORDER BY hour;
```

## SLO definitions (per ADR-013, TODO)

| SLO | Target | Window |
|---|---|---|
| TTFT p99 | ≤ 500ms | rolling 7-day |
| Cost per request p95 | ≤ NT$0.05 | rolling 7-day |
| Availability | ≥ 99.5% | calendar-month |
| Quality regression | ≤ 5% absolute drop | per release |

## What's not here

- Per-tenant cost rollups → C1 (W5-6 log+replay) territory
- Alerting (PagerDuty etc) → W10 deliverable
- Distributed tracing across multiple replicas → real production, not portfolio scope
