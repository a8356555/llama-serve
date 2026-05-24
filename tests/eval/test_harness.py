"""Tests for eval/harness.py — end-to-end orchestration with a fake client."""

from __future__ import annotations

import pytest

from eval.harness import Harness
from eval.runners.heuristic import ExactMatch
from eval.types import EvalCase


class FakeClient:
    """Returns canned responses keyed on (prompt, seed). Missing keys raise."""

    def __init__(self, responses: dict[tuple[str, int], str], latency_ms: float = 10.0) -> None:
        self.responses = responses
        self.latency_ms = latency_ms
        self.calls: list[tuple[str, int]] = []

    async def generate(self, prompt: str, seed: int) -> tuple[str, float]:
        self.calls.append((prompt, seed))
        return self.responses[(prompt, seed)], self.latency_ms


def _case(case_id: str, category: str, exact_match: str) -> EvalCase:
    return EvalCase(
        id=case_id,
        category=category,  # type: ignore[arg-type]
        prompt=f"prompt-for-{case_id}",
        rubric={},
        expected={"exact_match": exact_match},
    )


@pytest.mark.asyncio
async def test_harness_all_cases_pass_all_seeds():
    cases = [
        _case("f1", "factual", "16"),
        _case("c1", "code", "lru_cache"),
    ]
    responses = {(c.prompt, s): c.expected["exact_match"] for c in cases for s in (0, 1, 2)}
    client = FakeClient(responses)
    harness = Harness(client=client, runners=[ExactMatch()])

    report = await harness.run(cases)

    assert report.aggregate_pass_rate == 1.0
    assert report.n_cases == 2
    assert report.n_runs_per_case == 3
    assert len(report.cases) == 6
    assert len(client.calls) == 6
    assert all(r.passed for r in report.cases)
    # Audit §A2: case_passes populated for downstream paired tests
    assert report.case_passes == {"f1": True, "c1": True}
    # Audit §A3: metadata captured
    assert report.metadata is not None
    assert "T" in report.metadata.timestamp


@pytest.mark.asyncio
async def test_harness_accepts_explicit_metadata():
    from eval.types import RunMetadata

    cases = [_case("f1", "factual", "16")]
    responses = {(cases[0].prompt, s): "16" for s in (0, 1, 2)}
    harness = Harness(client=FakeClient(responses), runners=[ExactMatch()])

    explicit = RunMetadata(
        timestamp="2026-05-24T00:00:00+00:00",
        engine_version="vllm-0.7.0",
        model_version="Llama-3.2-3B",
        git_sha="0" * 40,
    )
    report = await harness.run(cases, metadata=explicit)

    assert report.metadata == explicit


@pytest.mark.asyncio
async def test_harness_majority_vote_2_of_3_passes():
    cases = [_case("f1", "factual", "16")]
    responses = {
        (cases[0].prompt, 0): "16",
        (cases[0].prompt, 1): "16",
        (cases[0].prompt, 2): "WRONG",
    }
    harness = Harness(client=FakeClient(responses), runners=[ExactMatch()])

    report = await harness.run(cases)

    assert report.aggregate_pass_rate == 1.0
    seed_passes = {r.seed: r.passed for r in report.cases}
    assert seed_passes == {0: True, 1: True, 2: False}


@pytest.mark.asyncio
async def test_harness_majority_vote_1_of_3_fails_case():
    cases = [_case("f1", "factual", "16")]
    responses = {
        (cases[0].prompt, 0): "16",
        (cases[0].prompt, 1): "WRONG",
        (cases[0].prompt, 2): "WRONG",
    }
    harness = Harness(client=FakeClient(responses), runners=[ExactMatch()])

    report = await harness.run(cases)

    assert report.aggregate_pass_rate == 0.0


@pytest.mark.asyncio
async def test_harness_per_category_breakdown():
    cases = [
        _case("f1", "factual", "16"),
        _case("f2", "factual", "32"),
        _case("c1", "code", "lru_cache"),
    ]
    responses = {}
    for c in cases:
        for s in (0, 1, 2):
            responses[(c.prompt, s)] = c.expected["exact_match"] if c.id != "f2" else "WRONG"
    harness = Harness(client=FakeClient(responses), runners=[ExactMatch()])

    report = await harness.run(cases)

    assert report.aggregate_pass_rate == pytest.approx(2 / 3)
    assert report.per_category_pass_rate["factual"] == pytest.approx(0.5)
    assert report.per_category_pass_rate["code"] == 1.0
    assert "instruction" not in report.per_category_pass_rate


@pytest.mark.asyncio
async def test_harness_no_runner_applies_fails_run():
    case = EvalCase(
        id="f1", category="factual", prompt="p", rubric={}, expected=None
    )
    responses = {("p", s): "anything" for s in (0, 1, 2)}
    harness = Harness(client=FakeClient(responses), runners=[ExactMatch()])

    report = await harness.run([case])

    assert report.aggregate_pass_rate == 0.0
    assert all(not r.passed for r in report.cases)


def test_harness_seeds_length_must_match_n_runs():
    with pytest.raises(ValueError, match="seeds length"):
        Harness(client=FakeClient({}), runners=[ExactMatch()], n_runs_per_case=3, seeds=(0, 1))


def test_harness_requires_at_least_one_runner():
    with pytest.raises(ValueError, match="at least one runner"):
        Harness(client=FakeClient({}), runners=[])
