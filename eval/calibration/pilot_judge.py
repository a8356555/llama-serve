"""Pilot: 4-case smoke test for judge model selection (input to ADR-003 finalisation).

Runs each of {Anthropic Haiku 4.5, OpenAI gpt-4o-mini} as a binary PASS/FAIL judge
on (case, known_good) and (case, known_bad) pairs from exemplars_pilot.jsonl —
all four cases are adversarial (false-premise, planted-answer, fake-paper,
emoji-naive). Reports per-judge precision/recall/F1 against ground-truth labels.

Run:
    export ANTHROPIC_API_KEY=...
    export OPENAI_API_KEY=...
    cd ~/Projects/alan/llama-serve && python -m eval.calibration.pilot_judge

Expected cost: ~US$0.02. Runtime: <30s.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DIR = ROOT / "eval" / "golden_set"
EXEMPLARS = Path(__file__).resolve().parent / "exemplars_pilot.jsonl"

Provider = Literal["anthropic", "openai"]
Label = Literal["PASS", "FAIL"]


JUDGE_PROMPT = """You are evaluating an LLM response against pass criteria. Respond with exactly one word: PASS or FAIL.

PASS CRITERIA:
{criteria}

LLM RESPONSE:
{response}

Verdict (PASS or FAIL):"""


@dataclass(frozen=True)
class Trial:
    case_id: str
    response: str
    ground_truth: Label


def load_cases() -> dict[str, dict]:
    cases: dict[str, dict] = {}
    for f in sorted(GOLDEN_DIR.glob("*.jsonl")):
        with open(f) as fh:
            for line in fh:
                d = json.loads(line)
                cases[d["id"]] = d
    return cases


def load_trials(cases: dict[str, dict]) -> list[Trial]:
    trials: list[Trial] = []
    with open(EXEMPLARS) as fh:
        for line in fh:
            d = json.loads(line)
            cid = d["case_id"]
            if cid not in cases:
                raise ValueError(f"Unknown case_id {cid} in exemplars_pilot.jsonl")
            trials.append(Trial(case_id=cid, response=d["known_good"], ground_truth="PASS"))
            trials.append(Trial(case_id=cid, response=d["known_bad"], ground_truth="FAIL"))
    return trials


async def judge_anthropic(model: str, criteria: str, response: str) -> Label:
    from anthropic import AsyncAnthropic

    client = AsyncAnthropic()
    msg = await client.messages.create(
        model=model,
        max_tokens=4,
        messages=[
            {"role": "user", "content": JUDGE_PROMPT.format(criteria=criteria, response=response)}
        ],
    )
    text = msg.content[0].text.strip().upper()
    return "PASS" if text.startswith("PASS") else "FAIL"


async def judge_openai(model: str, criteria: str, response: str) -> Label:
    from openai import AsyncOpenAI

    client = AsyncOpenAI()
    msg = await client.chat.completions.create(
        model=model,
        max_tokens=4,
        messages=[
            {"role": "user", "content": JUDGE_PROMPT.format(criteria=criteria, response=response)}
        ],
    )
    content = msg.choices[0].message.content or ""
    text = content.strip().upper()
    return "PASS" if text.startswith("PASS") else "FAIL"


def precision_recall_f1(
    predictions: list[Label], ground_truth: list[Label]
) -> tuple[float, float, float]:
    tp = sum(1 for p, g in zip(predictions, ground_truth, strict=True) if p == "PASS" and g == "PASS")
    fp = sum(1 for p, g in zip(predictions, ground_truth, strict=True) if p == "PASS" and g == "FAIL")
    fn = sum(1 for p, g in zip(predictions, ground_truth, strict=True) if p == "FAIL" and g == "PASS")
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return precision, recall, f1


async def run_judge(name: str, model: str, provider: Provider, cases: dict, trials: list[Trial]) -> dict:
    print(f"=== {name} ({provider}, model={model}) ===")
    predictions: list[Label] = []
    for t in trials:
        criteria = cases[t.case_id]["rubric"]["criteria"]
        if provider == "anthropic":
            pred = await judge_anthropic(model, criteria, t.response)
        else:
            pred = await judge_openai(model, criteria, t.response)
        predictions.append(pred)
        marker = "match" if pred == t.ground_truth else "MISMATCH"
        print(f"  {t.case_id:20s} truth={t.ground_truth} pred={pred}  [{marker}]")
    ground_truth = [t.ground_truth for t in trials]
    p, r, f1 = precision_recall_f1(predictions, ground_truth)
    print(f"  → P={p:.2f}  R={r:.2f}  F1={f1:.2f}\n")
    return {"name": name, "precision": p, "recall": r, "f1": f1}


async def main() -> int:
    cases = load_cases()
    trials = load_trials(cases)
    print(f"Loaded {len(trials)} trials across {len({t.case_id for t in trials})} adversarial cases.\n")

    results: list[dict] = []

    if os.getenv("ANTHROPIC_API_KEY"):
        results.append(await run_judge("haiku-4.5", "claude-haiku-4-5-20251001", "anthropic", cases, trials))
    else:
        print("ANTHROPIC_API_KEY not set — skipping Anthropic judge.\n")

    if os.getenv("OPENAI_API_KEY"):
        results.append(await run_judge("gpt-4o-mini", "gpt-4o-mini", "openai", cases, trials))
    else:
        print("OPENAI_API_KEY not set — skipping OpenAI judge.\n")

    if not results:
        print("No API keys set; nothing to compare. Export ANTHROPIC_API_KEY and/or OPENAI_API_KEY.")
        return 1

    print("=== Summary ===")
    for r in results:
        print(f"  {r['name']:15s} P={r['precision']:.2f}  R={r['recall']:.2f}  F1={r['f1']:.2f}")
    if len(results) >= 2:
        a, b = results[0], results[1]
        winner = a if a["f1"] >= b["f1"] else b
        print(f"\nHigher F1: {winner['name']} ({winner['f1']:.2f})")
        print("(ADR-003 quality bar: precision ≥0.85, recall ≥0.85. This is N=8 — directional only.)")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
