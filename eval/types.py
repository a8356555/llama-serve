from typing import Literal

from pydantic import BaseModel, Field

Category = Literal["factual", "instruction", "json_mode", "refusal", "code"]
EscalationDecision = Literal["clear_pass", "clear_fail", "ambiguous_rerun"]


class EvalCase(BaseModel):
    id: str
    category: Category
    prompt: str
    rubric: dict = Field(default_factory=dict)
    expected: dict | None = None
    notes: str | None = None
    adversarial: bool = False


class RunnerScore(BaseModel):
    runner_name: str
    score: float
    detail: dict = Field(default_factory=dict)


class EvalRun(BaseModel):
    case_id: str
    seed: int
    response: str
    latency_ms: float
    runner_scores: list[RunnerScore]
    passed: bool


class RunMetadata(BaseModel):
    """Run provenance — pinned per EvalReport so we can answer 'which engine / model / commit
    produced these numbers' months after the fact. Per audit notes/06 §A3.
    """

    timestamp: str
    engine_version: str = "unknown"
    model_version: str = "unknown"
    system_fingerprint: str | None = None
    git_sha: str | None = None


class EvalReport(BaseModel):
    cases: list[EvalRun]
    case_passes: dict[str, bool] = Field(default_factory=dict)
    n_cases: int
    n_runs_per_case: int
    aggregate_pass_rate: float
    aggregate_ci_95: tuple[float, float]
    per_category_pass_rate: dict[Category, float]
    per_category_ci_95: dict[Category, tuple[float, float]]
    judge_cost_usd: float
    metadata: RunMetadata | None = None


class CalibrationReport(BaseModel):
    judge_provider: str
    judge_model: str
    n_known_good: int
    n_known_bad: int
    precision: float
    recall: float
    f1: float
    disagreement_case_ids: list[str]
    reseed_variance_sigma: float
    cost_usd: float


class RegressionVerdict(BaseModel):
    passed: bool
    reason: str
    current_pass_rate: float
    baseline_pass_rate: float
    delta: float
    statistically_significant: bool


class EscalationVerdict(BaseModel):
    """Per audit notes/06 §A1: when CIs overlap the regression decision is ambiguous —
    the gate should rerun with 2x sample before committing to pass/fail.
    """

    decision: EscalationDecision
    reason: str
    current_ci: tuple[float, float]
    baseline_ci: tuple[float, float]


class McNemarResult(BaseModel):
    """Per audit notes/06 §A2: paired binary test on per-case pass/fail vs baseline.

    b = cases where current passes AND baseline fails.
    c = cases where current fails AND baseline passes.
    Discordant total n = b + c. p-value via exact two-tailed binomial for n<25,
    chi-squared(1) with continuity correction otherwise.
    """

    b: int
    c: int
    n_discordant: int
    n_compared: int
    delta_paired: float
    p_value: float
    statistically_significant: bool
    method: Literal["exact_binomial", "chi_squared_cc"]
