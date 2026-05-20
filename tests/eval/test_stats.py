"""Tests for eval/stats/ci.py — bootstrap CI + regression verdict."""

from __future__ import annotations

import pytest

from eval.stats.ci import aggregate_pass_rate, bootstrap_ci, regression_verdict
from eval.types import EvalReport, RegressionVerdict


def _report(rate: float, ci: tuple[float, float], n_cases: int = 50) -> EvalReport:
    return EvalReport(
        cases=[],
        n_cases=n_cases,
        n_runs_per_case=3,
        aggregate_pass_rate=rate,
        aggregate_ci_95=ci,
        per_category_pass_rate={},
        per_category_ci_95={},
        judge_cost_usd=0.0,
    )


# ---------------- bootstrap_ci ----------------


def test_bootstrap_ci_empty():
    assert bootstrap_ci([]) == (0.0, 0.0)


def test_bootstrap_ci_all_ones():
    lo, hi = bootstrap_ci([1.0] * 50)
    assert lo == 1.0 and hi == 1.0


def test_bootstrap_ci_all_zeros():
    lo, hi = bootstrap_ci([0.0] * 50)
    assert lo == 0.0 and hi == 0.0


def test_bootstrap_ci_brackets_mean():
    values = [1.0] * 40 + [0.0] * 10
    lo, hi = bootstrap_ci(values, n_resamples=1000, rng_seed=42)
    assert lo < 0.80 < hi
    assert 0.65 <= lo <= 0.80
    assert 0.80 <= hi <= 0.92


def test_bootstrap_ci_deterministic_with_seed():
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    a = bootstrap_ci(values, rng_seed=7)
    b = bootstrap_ci(values, rng_seed=7)
    assert a == b


def test_bootstrap_ci_differs_across_seeds():
    values = [1.0] * 35 + [0.0] * 15
    a = bootstrap_ci(values, rng_seed=1)
    b = bootstrap_ci(values, rng_seed=99)
    assert a != b


# ---------------- aggregate_pass_rate ----------------


def test_aggregate_pass_rate_basic():
    rate, ci = aggregate_pass_rate([1.0, 1.0, 0.0, 1.0])
    assert rate == pytest.approx(0.75)
    assert 0.0 <= ci[0] <= rate <= ci[1] <= 1.0


def test_aggregate_pass_rate_empty():
    rate, ci = aggregate_pass_rate([])
    assert rate == 0.0 and ci == (0.0, 0.0)


# ---------------- regression_verdict ----------------


def test_regression_significant_and_large_drop_fails():
    current = _report(0.70, (0.60, 0.78))
    baseline = _report(0.90, (0.82, 0.96))
    v = regression_verdict(current, baseline)
    assert v.passed is False
    assert v.statistically_significant is True
    assert "REGRESSION" in v.reason
    assert v.delta == pytest.approx(-0.20)


def test_regression_significant_but_small_delta_passes():
    current = _report(0.86, (0.82, 0.89))
    baseline = _report(0.90, (0.90, 0.94))
    v = regression_verdict(current, baseline, abs_drop_threshold=0.05)
    assert v.passed is True
    assert v.statistically_significant is True
    assert "noise" in v.reason.lower()


def test_regression_large_drop_but_overlapping_cis_passes():
    current = _report(0.75, (0.60, 0.92))
    baseline = _report(0.90, (0.75, 0.99))
    v = regression_verdict(current, baseline)
    assert v.passed is True
    assert v.statistically_significant is False
    assert "not significant" in v.reason.lower()


def test_regression_within_tolerance_passes():
    current = _report(0.88, (0.82, 0.93))
    baseline = _report(0.90, (0.85, 0.94))
    v = regression_verdict(current, baseline)
    assert v.passed is True
    assert v.statistically_significant is False


def test_regression_improvement_passes():
    current = _report(0.95, (0.91, 0.98))
    baseline = _report(0.80, (0.72, 0.86))
    v = regression_verdict(current, baseline)
    assert v.passed is True
    assert v.delta > 0


def test_regression_verdict_is_pydantic_model():
    current = _report(0.9, (0.85, 0.94))
    baseline = _report(0.9, (0.85, 0.94))
    v = regression_verdict(current, baseline)
    assert isinstance(v, RegressionVerdict)
