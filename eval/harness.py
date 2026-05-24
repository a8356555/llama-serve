"""Harness orchestration — drives cases x seeds through the inference client,
applies runners, aggregates with bootstrap CIs.

Pass logic (per ADR-002):
- Each Runner returns a RunnerScore; NaN means "not applicable" (skipped).
- An EvalRun passes when all applicable runner scores >= pass_threshold (AND).
- A case passes when majority of its n_runs_per_case seeds pass.
"""

from __future__ import annotations

import asyncio
import math
from collections import defaultdict
from typing import Protocol, get_args

from .metadata import default_metadata
from .stats.ci import aggregate_pass_rate
from .types import Category, EvalCase, EvalReport, EvalRun, RunMetadata, RunnerScore


class Runner(Protocol):
    name: str

    def score(self, case: EvalCase, response: str) -> RunnerScore: ...


class InferenceClient(Protocol):
    async def generate(self, prompt: str, seed: int) -> tuple[str, float]: ...


class Harness:
    def __init__(
        self,
        client: InferenceClient,
        runners: list[Runner],
        pass_threshold: float = 0.7,
        n_runs_per_case: int = 3,
        seeds: tuple[int, ...] = (0, 1, 2),
        bootstrap_resamples: int = 1000,
        bootstrap_seed: int = 42,
    ) -> None:
        if len(seeds) != n_runs_per_case:
            raise ValueError("seeds length must equal n_runs_per_case")
        if not runners:
            raise ValueError("at least one runner required")
        self.client = client
        self.runners = runners
        self.pass_threshold = pass_threshold
        self.n_runs_per_case = n_runs_per_case
        self.seeds = seeds
        self.bootstrap_resamples = bootstrap_resamples
        self.bootstrap_seed = bootstrap_seed

    async def run(
        self,
        cases: list[EvalCase],
        metadata: RunMetadata | None = None,
    ) -> EvalReport:
        tasks = [self._run_one(case, seed) for case in cases for seed in self.seeds]
        eval_runs: list[EvalRun] = await asyncio.gather(*tasks)

        by_case: dict[str, list[EvalRun]] = defaultdict(list)
        for run in eval_runs:
            by_case[run.case_id].append(run)

        case_passes: dict[str, bool] = {
            cid: sum(1 for r in runs if r.passed) * 2 > len(runs)
            for cid, runs in by_case.items()
        }

        all_passes = [1.0 if case_passes[c.id] else 0.0 for c in cases]
        agg_rate, agg_ci = aggregate_pass_rate(
            all_passes, n_resamples=self.bootstrap_resamples, rng_seed=self.bootstrap_seed
        )

        per_cat_rate: dict[Category, float] = {}
        per_cat_ci: dict[Category, tuple[float, float]] = {}
        for cat in get_args(Category):
            cat_passes = [1.0 if case_passes[c.id] else 0.0 for c in cases if c.category == cat]
            if cat_passes:
                rate, ci = aggregate_pass_rate(
                    cat_passes,
                    n_resamples=self.bootstrap_resamples,
                    rng_seed=self.bootstrap_seed,
                )
                per_cat_rate[cat] = rate
                per_cat_ci[cat] = ci

        return EvalReport(
            cases=eval_runs,
            case_passes=case_passes,
            n_cases=len(cases),
            n_runs_per_case=self.n_runs_per_case,
            aggregate_pass_rate=agg_rate,
            aggregate_ci_95=agg_ci,
            per_category_pass_rate=per_cat_rate,
            per_category_ci_95=per_cat_ci,
            judge_cost_usd=0.0,
            metadata=metadata if metadata is not None else default_metadata(),
        )

    async def _run_one(self, case: EvalCase, seed: int) -> EvalRun:
        response, latency_ms = await self.client.generate(case.prompt, seed)
        scores = [runner.score(case, response) for runner in self.runners]
        applicable = [s.score for s in scores if not math.isnan(s.score)]
        passed = bool(applicable) and all(s >= self.pass_threshold for s in applicable)
        return EvalRun(
            case_id=case.id,
            seed=seed,
            response=response,
            latency_ms=latency_ms,
            runner_scores=scores,
            passed=passed,
        )
