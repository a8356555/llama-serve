"""Bootstrap confidence intervals + regression-verdict rule + paired McNemar + escalation.

Per docs/notes/03-eval-harness-design.md §"Statistical rigour layer" and
docs/notes/06-eval-state-of-art-2026.md §4 audit action items A1/A2:
- 95% CI on aggregate pass rate via 1000-sample bootstrap.
- regression_verdict: CI-non-overlap AND |delta|>=threshold gate (legacy from §03).
- escalation_decision (A1): when CIs overlap, return ambiguous_rerun so the harness
  reruns with 2x sample size before committing pass/fail.
- mcnemar_test (A2): paired binary test on per-case outcomes vs baseline. Industry-
  standard significance test for paired binary; closes the largest single weakness
  in the §03 design.

Pure stdlib — no numpy / scipy. Seeds honoured for reproducibility.
"""

from __future__ import annotations

import math
import random
import statistics
from math import comb

from ..types import EscalationVerdict, EvalReport, McNemarResult, RegressionVerdict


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


def escalation_decision(current: EvalReport, baseline: EvalReport) -> EscalationVerdict:
    """Sample-size escalation gate (audit §A1).

    Decision rule:
    - clear_pass:  current CI fully above baseline CI (cur_lo > base_hi).
    - clear_fail:  current CI fully below baseline CI (cur_hi < base_lo).
    - ambiguous_rerun: CIs overlap — call site should rerun with 2x sample
      before commiting pass/fail. Common case at n=50.
    """
    cur_lo, cur_hi = current.aggregate_ci_95
    base_lo, base_hi = baseline.aggregate_ci_95

    if cur_hi < base_lo:
        return EscalationVerdict(
            decision="clear_fail",
            reason=f"Current CI {current.aggregate_ci_95} fully below baseline CI {baseline.aggregate_ci_95}.",
            current_ci=current.aggregate_ci_95,
            baseline_ci=baseline.aggregate_ci_95,
        )
    if cur_lo > base_hi:
        return EscalationVerdict(
            decision="clear_pass",
            reason=f"Current CI {current.aggregate_ci_95} fully above baseline CI {baseline.aggregate_ci_95}.",
            current_ci=current.aggregate_ci_95,
            baseline_ci=baseline.aggregate_ci_95,
        )
    return EscalationVerdict(
        decision="ambiguous_rerun",
        reason=(
            f"CIs overlap (current={current.aggregate_ci_95}, baseline={baseline.aggregate_ci_95}); "
            "rerun with 2x sample to disambiguate."
        ),
        current_ci=current.aggregate_ci_95,
        baseline_ci=baseline.aggregate_ci_95,
    )


def mcnemar_test(
    current_case_passes: dict[str, bool],
    baseline_case_passes: dict[str, bool],
    alpha: float = 0.05,
) -> McNemarResult:
    """Paired McNemar test on per-case pass/fail vs baseline (audit §A2).

    For each case_id present in BOTH reports:
        b = current passes, baseline fails
        c = current fails, baseline passes
        (concordant cases — both pass or both fail — are uninformative for the test.)

    P-value:
    - n = b + c == 0: return 1.0 (no evidence of change).
    - n < 25: exact two-tailed binomial test on max(b, c) successes in n trials at p=0.5.
    - n >= 25: chi-squared(1) with Edwards' continuity correction,
                z = (|b - c| - 1) / sqrt(n), p = 2 * (1 - Φ(z)).
    """
    common = set(current_case_passes) & set(baseline_case_passes)
    if not common:
        raise ValueError("no overlapping case IDs between current and baseline reports")

    b = sum(1 for cid in common if current_case_passes[cid] and not baseline_case_passes[cid])
    c = sum(1 for cid in common if not current_case_passes[cid] and baseline_case_passes[cid])
    n_disc = b + c
    n_total = len(common)
    delta_paired = (b - c) / n_total if n_total else 0.0

    if n_disc == 0:
        return McNemarResult(
            b=b, c=c, n_discordant=0, n_compared=n_total,
            delta_paired=0.0, p_value=1.0,
            statistically_significant=False,
            method="exact_binomial",
        )

    if n_disc < 25:
        k = max(b, c)
        upper_tail = sum(comb(n_disc, i) for i in range(k, n_disc + 1)) / (2**n_disc)
        p_value = min(1.0, 2 * upper_tail)
        method = "exact_binomial"
    else:
        z = max((abs(b - c) - 1) / math.sqrt(n_disc), 0.0)
        p_value = 2 * (1 - statistics.NormalDist().cdf(z))
        method = "chi_squared_cc"

    return McNemarResult(
        b=b, c=c, n_discordant=n_disc, n_compared=n_total,
        delta_paired=delta_paired,
        p_value=p_value,
        statistically_significant=p_value < alpha,
        method=method,  # type: ignore[arg-type]
    )
