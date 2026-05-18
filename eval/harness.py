from typing import Protocol

from .types import EvalCase, EvalReport, RunnerScore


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
    ) -> None:
        if len(seeds) != n_runs_per_case:
            raise ValueError("seeds length must equal n_runs_per_case")
        self.client = client
        self.runners = runners
        self.pass_threshold = pass_threshold
        self.n_runs_per_case = n_runs_per_case
        self.seeds = seeds

    async def run(self, cases: list[EvalCase]) -> EvalReport:
        raise NotImplementedError("W3-4 deliverable — see docs/notes/03-eval-harness-design.md")
