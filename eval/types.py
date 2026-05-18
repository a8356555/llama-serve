from typing import Literal

from pydantic import BaseModel, Field

Category = Literal["factual", "instruction", "json_mode", "refusal", "code"]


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


class EvalReport(BaseModel):
    cases: list[EvalRun]
    n_cases: int
    n_runs_per_case: int
    aggregate_pass_rate: float
    aggregate_ci_95: tuple[float, float]
    per_category_pass_rate: dict[Category, float]
    per_category_ci_95: dict[Category, tuple[float, float]]
    judge_cost_usd: float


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
