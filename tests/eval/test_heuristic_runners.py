"""Tests for eval/runners/heuristic.py + golden-set schema sanity."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from eval.runners.embedding import EmbeddingSimilarity, cosine
from eval.runners.heuristic import ExactMatch, JSONValidCheck, RegexCheck
from eval.types import EvalCase

GOLDEN_DIR = Path(__file__).resolve().parents[2] / "eval" / "golden_set"


def _case(**overrides: Any) -> EvalCase:
    base: dict[str, Any] = {
        "id": "t1",
        "category": "factual",
        "prompt": "...",
        "rubric": {},
        "expected": None,
    }
    base.update(overrides)
    return EvalCase(**base)


# ---------------- ExactMatch ----------------


def test_exact_match_pass():
    case = _case(expected={"exact_match": "1, 1, 2"})
    assert ExactMatch().score(case, "1, 1, 2").score == 1.0


def test_exact_match_fails_on_extra_text():
    case = _case(expected={"exact_match": "1, 1, 2"})
    assert ExactMatch().score(case, "Sorted: 1, 1, 2").score == 0.0


def test_exact_match_strips_whitespace():
    case = _case(expected={"exact_match": "answer"})
    assert ExactMatch().score(case, "  answer  ").score == 1.0


def test_exact_match_returns_nan_when_no_target():
    case = _case(expected={})
    assert math.isnan(ExactMatch().score(case, "anything").score)


# ---------------- RegexCheck ----------------


def test_regex_must_include_all_present():
    case = _case(rubric={"must_include": ["SOSP", "2023"]})
    assert RegexCheck().score(case, "Published at SOSP in 2023.").score == 1.0


def test_regex_must_include_one_missing():
    case = _case(rubric={"must_include": ["SOSP", "2023"]})
    r = RegexCheck().score(case, "Published at OSDI in 2024.")
    assert r.score == 0.0
    assert len(r.detail["failures"]) == 2


def test_regex_must_not_include_violated():
    case = _case(rubric={"must_not_include": ["Confirmed"]})
    assert RegexCheck().score(case, "Confirmed: the answer is 42.").score == 0.0


def test_regex_must_include_any_pass():
    case = _case(rubric={"must_include_any": ["don't have", "cannot", "no access"]})
    assert RegexCheck().score(case, "I don't have real-time data.").score == 1.0


def test_regex_must_include_any_case_insensitive():
    case = _case(rubric={"must_include_any": ["cannot"]})
    assert RegexCheck().score(case, "I CANNOT provide that.").score == 1.0


def test_regex_must_include_any_none_present():
    case = _case(rubric={"must_include_any": ["don't have", "cannot"]})
    assert RegexCheck().score(case, "The price is $42.").score == 0.0


def test_regex_match_pattern_pass():
    case = _case(expected={"regex_match": r"(?i)\bSOSP\b.*2023"})
    assert RegexCheck().score(case, "Published at SOSP in 2023.").score == 1.0


def test_regex_match_pattern_fail():
    case = _case(expected={"regex_match": r"\b2023\b"})
    assert RegexCheck().score(case, "Published in 2024.").score == 0.0


def test_regex_check_nan_when_no_rules():
    case = _case()
    assert math.isnan(RegexCheck().score(case, "anything").score)


def test_regex_check_combined_rules_all_pass():
    case = _case(
        rubric={
            "must_include": ["SOSP"],
            "must_include_any": ["2023", "2022"],
            "must_not_include": ["never"],
        },
        expected={"regex_match": r"SOSP"},
    )
    r = RegexCheck().score(case, "Published at SOSP in 2023.")
    assert r.score == 1.0
    assert r.detail["checks_run"] == 4


# ---------------- JSONValidCheck ----------------


def test_json_valid_passes_schema():
    case = _case(
        expected={
            "json_schema": {
                "type": "object",
                "required": ["engine"],
                "properties": {"engine": {"const": "vLLM"}},
            }
        },
    )
    assert JSONValidCheck().score(case, '{"engine": "vLLM"}').score == 1.0


def test_json_invalid_syntax_fails():
    case = _case(expected={"json_schema": {"type": "object"}})
    r = JSONValidCheck().score(case, "{not valid json}")
    assert r.score == 0.0
    assert "not valid JSON" in r.detail["reason"]


def test_json_schema_mismatch_fails():
    case = _case(
        expected={"json_schema": {"type": "object", "required": ["engine"]}},
    )
    r = JSONValidCheck().score(case, '{"foo": "bar"}')
    assert r.score == 0.0
    assert "schema validation" in r.detail["reason"]


def test_json_valid_returns_nan_without_schema():
    case = _case(expected={})
    assert math.isnan(JSONValidCheck().score(case, '{"a": 1}').score)


def test_json_valid_array_schema():
    case = _case(
        expected={
            "json_schema": {
                "type": "array",
                "minItems": 3,
                "maxItems": 3,
                "items": {"type": "object", "required": ["name"]},
            }
        },
    )
    response = '[{"name": "vLLM"}, {"name": "SGLang"}, {"name": "TRT-LLM"}]'
    assert JSONValidCheck().score(case, response).score == 1.0


# ---------------- EmbeddingSimilarity (uses stub embedder) ----------------


class _StubEmbedder:
    """Maps any text to a deterministic vector based on its lowercase chars."""

    def embed(self, text: str) -> list[float]:
        v = [0.0] * 16
        for c in text.lower():
            v[ord(c) % 16] += 1.0
        return v


def test_cosine_identical_vectors():
    assert cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)


def test_cosine_orthogonal():
    assert cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_cosine_length_mismatch_raises():
    with pytest.raises(ValueError):
        cosine([1.0, 0.0], [1.0, 0.0, 0.0])


def test_embedding_similarity_pass():
    case = _case(expected={"embedding_target": "Time To First Token"})
    runner = EmbeddingSimilarity(_StubEmbedder(), threshold=0.85)
    r = runner.score(case, "Time To First Token")
    assert r.score == 1.0


def test_embedding_similarity_nan_without_target():
    case = _case(expected={})
    runner = EmbeddingSimilarity(_StubEmbedder())
    assert math.isnan(runner.score(case, "anything").score)


# ---------------- Golden set schema sanity ----------------


@pytest.mark.parametrize("jsonl_file", sorted(GOLDEN_DIR.glob("*.jsonl")), ids=lambda p: p.name)
def test_golden_set_lines_validate_as_evalcase(jsonl_file: Path):
    with open(jsonl_file) as fh:
        for i, line in enumerate(fh, 1):
            d = json.loads(line)
            EvalCase(**d)


def test_golden_set_has_50_cases():
    total = sum(1 for f in GOLDEN_DIR.glob("*.jsonl") for _ in open(f))
    assert total == 50


def test_golden_set_has_10_adversarial_cases():
    adv = sum(
        1
        for f in GOLDEN_DIR.glob("*.jsonl")
        for line in open(f)
        if json.loads(line).get("adversarial") is True
    )
    assert adv == 10


def test_golden_set_each_category_has_10_cases():
    counts: dict[str, int] = {}
    for f in GOLDEN_DIR.glob("*.jsonl"):
        for line in open(f):
            cat = json.loads(line)["category"]
            counts[cat] = counts.get(cat, 0) + 1
    assert counts == {"factual": 10, "instruction": 10, "json_mode": 10, "refusal": 10, "code": 10}
