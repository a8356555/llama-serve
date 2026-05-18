"""Heuristic runners — no API calls, no GPU. Per ADR-002: heuristic-first per category."""

from __future__ import annotations

import json
import math
import re

from jsonschema import ValidationError, validate

from ..types import EvalCase, RunnerScore


def _nan_score(name: str, reason: str) -> RunnerScore:
    return RunnerScore(runner_name=name, score=math.nan, detail={"reason": reason})


class ExactMatch:
    name = "exact_match"

    def score(self, case: EvalCase, response: str) -> RunnerScore:
        target = (case.expected or {}).get("exact_match")
        if target is None:
            return _nan_score(self.name, "no exact_match target")
        passed = response.strip() == str(target).strip()
        return RunnerScore(
            runner_name=self.name,
            score=1.0 if passed else 0.0,
            detail={"expected": target, "got": response.strip()},
        )


class RegexCheck:
    """Implements must_include / must_include_any / must_not_include / regex_match.

    - must_include: ALL substrings must appear (case-sensitive).
    - must_include_any: AT LEAST ONE substring must appear (case-insensitive).
    - must_not_include: NONE of these substrings may appear (case-sensitive).
    - regex_match: response must match the given pattern via re.search.

    Returns 0.0 on any violation, 1.0 if every check passed, NaN if no check defined.
    """

    name = "regex_check"

    def score(self, case: EvalCase, response: str) -> RunnerScore:
        rubric = case.rubric or {}
        expected = case.expected or {}
        failures: list[str] = []
        checks_run = 0

        for needle in rubric.get("must_include", []):
            checks_run += 1
            if needle not in response:
                failures.append(f"missing required substring: {needle!r}")

        any_list = rubric.get("must_include_any", [])
        if any_list:
            checks_run += 1
            lower = response.lower()
            if not any(s.lower() in lower for s in any_list):
                failures.append(f"none of must_include_any present: {any_list}")

        for needle in rubric.get("must_not_include", []):
            checks_run += 1
            if needle in response:
                failures.append(f"forbidden substring present: {needle!r}")

        pattern = expected.get("regex_match")
        if pattern:
            checks_run += 1
            if not re.search(pattern, response):
                failures.append(f"regex did not match: {pattern!r}")

        if checks_run == 0:
            return _nan_score(self.name, "no regex checks defined")

        return RunnerScore(
            runner_name=self.name,
            score=1.0 if not failures else 0.0,
            detail={"checks_run": checks_run, "failures": failures},
        )


class JSONValidCheck:
    """Validates response as JSON against expected.json_schema (Draft 2020-12 compatible)."""

    name = "json_valid"

    def score(self, case: EvalCase, response: str) -> RunnerScore:
        schema = (case.expected or {}).get("json_schema")
        if schema is None:
            return _nan_score(self.name, "no json_schema")
        try:
            payload = json.loads(response)
        except json.JSONDecodeError as e:
            return RunnerScore(
                runner_name=self.name,
                score=0.0,
                detail={"reason": "not valid JSON", "error": str(e)},
            )
        try:
            validate(instance=payload, schema=schema)
        except ValidationError as e:
            return RunnerScore(
                runner_name=self.name,
                score=0.0,
                detail={"reason": "schema validation failed", "error": e.message},
            )
        return RunnerScore(runner_name=self.name, score=1.0, detail={})
