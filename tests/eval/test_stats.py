"""Tests for eval/stats/ci.py — bootstrap CI + regression verdict."""

from __future__ import annotations

import pytest

from eval.stats.ci import (
    aggregate_pass_rate,
    bootstrap_ci,
    escalation_decision,
    mcnemar_test,
    regression_verdict,
)
from eval.types import EscalationVerdict, EvalReport, McNemarResult, RegressionVerdict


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


# ---------------- escalation_decision (audit §A1) ----------------


def test_escalation_clear_pass():
    current = _report(0.95, (0.91, 0.98))
    baseline = _report(0.80, (0.72, 0.86))
    v = escalation_decision(current, baseline)
    assert v.decision == "clear_pass"
    assert isinstance(v, EscalationVerdict)


def test_escalation_clear_fail():
    current = _report(0.70, (0.60, 0.78))
    baseline = _report(0.90, (0.82, 0.96))
    v = escalation_decision(current, baseline)
    assert v.decision == "clear_fail"


def test_escalation_ambiguous_overlapping_cis():
    current = _report(0.78, (0.70, 0.85))
    baseline = _report(0.82, (0.74, 0.89))
    v = escalation_decision(current, baseline)
    assert v.decision == "ambiguous_rerun"
    assert "rerun" in v.reason.lower()


def test_escalation_touching_cis_is_ambiguous():
    current = _report(0.80, (0.75, 0.85))
    baseline = _report(0.85, (0.80, 0.90))
    v = escalation_decision(current, baseline)
    assert v.decision == "ambiguous_rerun"


# ---------------- mcnemar_test (audit §A2) ----------------


def test_mcnemar_no_overlap_raises():
    with pytest.raises(ValueError, match="no overlapping"):
        mcnemar_test({"a": True}, {"b": True})


def test_mcnemar_identical_outcomes_p_one():
    passes = {f"c{i}": True for i in range(20)} | {f"c{i}": False for i in range(20, 40)}
    r = mcnemar_test(passes, passes)
    assert r.b == 0 and r.c == 0
    assert r.p_value == 1.0
    assert r.statistically_significant is False


def test_mcnemar_all_flipped_small_n_exact_binomial():
    current = {f"c{i}": True for i in range(8)}
    baseline = {f"c{i}": False for i in range(8)}
    r = mcnemar_test(current, baseline)
    assert r.b == 8 and r.c == 0
    assert r.method == "exact_binomial"
    # Exact two-tailed P at n=8, k=8: 2 * (1/256) = 1/128 ≈ 0.0078
    assert r.p_value == pytest.approx(2 / 256, rel=0.01)
    assert r.statistically_significant is True


def test_mcnemar_equal_b_c_passes_check():
    current = {f"c{i}": True for i in range(5)} | {f"c{i}": False for i in range(5, 10)}
    baseline = {f"c{i}": False for i in range(5)} | {f"c{i}": True for i in range(5, 10)}
    r = mcnemar_test(current, baseline)
    assert r.b == 5 and r.c == 5
    # Exact binomial, max(b,c)=5 in n=10, p>>0.05
    assert r.p_value > 0.5
    assert r.statistically_significant is False


def test_mcnemar_large_n_uses_chi_squared():
    current = {f"c{i}": True for i in range(30)} | {f"c{i}": False for i in range(30, 50)}
    baseline = {f"c{i}": False for i in range(40)} | {f"c{i}": True for i in range(40, 50)}
    r = mcnemar_test(current, baseline)
    # b: i in 0..29 current True, baseline (i in 0..39 False) so 30 cases of (T, F)
    # c: i in 30..49 current False, baseline (i in 40..49 True) so 10 cases of (F, T) for 40..49
    assert r.b == 30 and r.c == 10
    assert r.n_discordant == 40
    assert r.method == "chi_squared_cc"
    assert r.statistically_significant is True


def test_mcnemar_delta_paired_sign():
    current = {f"c{i}": True for i in range(10)} | {f"c{i}": False for i in range(10, 20)}
    baseline = {f"c{i}": False for i in range(10)} | {f"c{i}": True for i in range(10, 20)}
    r = mcnemar_test(current, baseline)
    assert r.delta_paired == pytest.approx(0.0)


def test_mcnemar_intersect_only_common_ids():
    current = {"a": True, "b": False, "extra": True}
    baseline = {"a": False, "b": False, "missing": True}
    r = mcnemar_test(current, baseline)
    assert r.n_compared == 2
    assert r.b == 1 and r.c == 0


def test_mcnemar_result_is_pydantic_model():
    r = mcnemar_test({"a": True}, {"a": True})
    assert isinstance(r, McNemarResult)
