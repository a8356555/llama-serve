"""Bootstrap confidence intervals + regression-verdict rule.

Per docs/notes/03-eval-harness-design.md §"Statistical rigour layer":
- 95% CI on aggregate pass rate via 1000-sample bootstrap.
- Regression gate fires when current CI upper bound < baseline CI lower bound
  (statistically distinguishable) AND |delta| >= abs_drop_threshold (default 0.05)
  to avoid noise-triggered failures on the 50-prompt set.

Pure stdlib — no numpy. Seeds are honoured for reproducibility.
"""

from __future__ import annotations

import random

from ..types import EvalReport, RegressionVerdict


def bootstrap_ci(
    values: list[float],
    n_resamples: int = 1000,
    ci_level: float = 0.95,
    rng_seed: int = 42,
) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(rng_seed)
    n = len(values)
    statistics: list[float] = []
    for _ in range(n_resamples):
        sample = rng.choices(values, k=n)
        statistics.append(sum(sample) / n)
    statistics.sort()
    alpha = (1 - ci_level) / 2
    lo_idx = int(alpha * n_resamples)
    hi_idx = int((1 - alpha) * n_resamples) - 1
    hi_idx = max(hi_idx, lo_idx)
    return (statistics[lo_idx], statistics[hi_idx])


def aggregate_pass_rate(
    case_passes: list[float],
    n_resamples: int = 1000,
    rng_seed: int = 42,
) -> tuple[float, tuple[float, float]]:
    if not case_passes:
        return (0.0, (0.0, 0.0))
    rate = sum(case_passes) / len(case_passes)
    ci = bootstrap_ci(case_passes, n_resamples=n_resamples, rng_seed=rng_seed)
    return (rate, ci)


def regression_verdict(
    current: EvalReport,
    baseline: EvalReport,
    abs_drop_threshold: float = 0.05,
) -> RegressionVerdict:
    delta = current.aggregate_pass_rate - baseline.aggregate_pass_rate
    statistically_significant = current.aggregate_ci_95[1] < baseline.aggregate_ci_95[0]
    sufficient_drop = -delta >= abs_drop_threshold

    if statistically_significant and sufficient_drop:
        passed = False
        reason = (
            f"REGRESSION: current pass rate {current.aggregate_pass_rate:.3f} statistically "
            f"below baseline {baseline.aggregate_pass_rate:.3f} (delta={delta:+.3f}, "
            f"current CI {current.aggregate_ci_95} vs baseline CI {baseline.aggregate_ci_95})"
        )
    elif statistically_significant and not sufficient_drop:
        passed = True
        reason = (
            f"Statistically distinguishable but delta={delta:+.3f} within abs_drop_threshold "
            f"+/-{abs_drop_threshold:.3f} — noise, not regression"
        )
    elif not statistically_significant and sufficient_drop:
        passed = True
        reason = (
            f"Numerically large drop delta={delta:+.3f} but CIs overlap "
            f"({current.aggregate_ci_95} vs {baseline.aggregate_ci_95}) — not significant"
        )
    else:
        passed = True
        reason = f"Within tolerance: delta={delta:+.3f}, no significant change"

    return RegressionVerdict(
        passed=passed,
        reason=reason,
        current_pass_rate=current.aggregate_pass_rate,
        baseline_pass_rate=baseline.aggregate_pass_rate,
        delta=delta,
        statistically_significant=statistically_significant,
    )
