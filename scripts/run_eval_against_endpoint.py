"""Drive the eval harness against any OpenAI-compatible endpoint.

Usage examples:

    # Local vLLM
    python scripts/run_eval_against_endpoint.py \\
        --base-url http://localhost:8000/v1 \\
        --model meta-llama/Llama-3.2-3B-Instruct \\
        --engine-version vllm-0.7.0

    # vLLM on Colab via ngrok
    python scripts/run_eval_against_endpoint.py \\
        --base-url https://xxxx.ngrok-free.app/v1 \\
        --model meta-llama/Llama-3.2-3B-Instruct

    # LiteLLM proxy (Path 2)
    python scripts/run_eval_against_endpoint.py \\
        --base-url http://localhost:4000/v1 \\
        --model llama-3-3b

    # Gemini API (requires GEMINI_API_KEY)
    python scripts/run_eval_against_endpoint.py \\
        --base-url https://generativelanguage.googleapis.com/v1beta/openai \\
        --model gemini-2.5-flash \\
        --engine-version gemini-api

    # Restrict to subset of categories
    python scripts/run_eval_against_endpoint.py \\
        --base-url http://localhost:8000/v1 \\
        --model llama-3-3b \\
        --categories factual code
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.harness import Harness
from eval.metadata import default_metadata
from eval.runners.heuristic import ExactMatch, JSONValidCheck, RegexCheck
from eval.types import EvalCase
from inference.clients.openai_compat import OpenAICompatClient

GOLDEN = ROOT / "eval" / "golden_set"
REPORTS = ROOT / "reports"


def load_cases(categories: list[str] | None = None) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for f in sorted(GOLDEN.glob("*.jsonl")):
        if categories and f.stem not in categories:
            continue
        for line in f.read_text().splitlines():
            if line.strip():
                cases.append(EvalCase(**json.loads(line)))
    return cases


async def main(
    base_url: str,
    model: str,
    engine_version: str,
    categories: list[str] | None,
    output_dir: Path,
) -> None:
    cases = load_cases(categories)
    if not cases:
        raise SystemExit("No cases loaded — check --categories")
    print(f"Loaded {len(cases)} cases from {GOLDEN}")

    client = OpenAICompatClient(base_url=base_url, model=model)
    runners = [ExactMatch(), RegexCheck(), JSONValidCheck()]
    harness = Harness(client=client, runners=runners)

    metadata = default_metadata(
        engine_version=engine_version,
        model_version=model,
        repo_path=str(ROOT),
    )

    print(f"Running {len(cases)} cases x 3 seeds = {len(cases) * 3} generations...")
    try:
        report = await harness.run(cases, metadata=metadata)
    finally:
        await client.aclose()

    output_dir.mkdir(exist_ok=True)
    sha = (metadata.git_sha or "untracked")[:8]
    model_safe = model.split("/")[-1].replace(":", "-")
    out = output_dir / f"{sha}-{model_safe}.json"
    out.write_text(report.model_dump_json(indent=2))

    print(f"\nPass rate: {report.aggregate_pass_rate:.2%}")
    print(f"95% CI: [{report.aggregate_ci_95[0]:.2%}, {report.aggregate_ci_95[1]:.2%}]")
    print("\nPer-category:")
    for cat, rate in report.per_category_pass_rate.items():
        ci = report.per_category_ci_95[cat]
        print(f"  {cat:12s}  {rate:.2%}  [{ci[0]:.2%}, {ci[1]:.2%}]")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--base-url", required=True, help="OpenAI-compat endpoint base URL (incl. /v1 or /v1beta/openai)")
    p.add_argument("--model", required=True)
    p.add_argument("--engine-version", default="unknown")
    p.add_argument("--categories", nargs="*", help="restrict to subset, e.g. --categories factual code")
    p.add_argument("--output-dir", type=Path, default=REPORTS)
    args = p.parse_args()
    asyncio.run(
        main(args.base_url, args.model, args.engine_version, args.categories, args.output_dir)
    )
