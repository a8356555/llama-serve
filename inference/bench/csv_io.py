"""CSV persistence for sweep results.

One SweepPoint -> one row. The header is fixed and stable so multiple sweep runs
(one per knob config) can append to the same file and a downstream plotting pass
reads a single tidy table. Provenance columns (run_ts, git_sha, gpu) are carried
alongside the measurement columns so a row is self-describing.
"""

from __future__ import annotations

import csv
import subprocess
from dataclasses import dataclass
from pathlib import Path

from inference.bench.sweep import SweepPoint

# Column order is the on-disk contract. Append-only: never reorder or rename an
# existing column (would silently corrupt older CSVs); add new columns at the end.
CSV_FIELDS: tuple[str, ...] = (
    "run_ts",
    "git_sha",
    "gpu",
    "engine",
    "model",
    "knob_label",
    "batching",
    "prefix_cache",
    "quantization",
    "workload",
    "concurrency",
    "n_requests",
    "n_success",
    "n_errors",
    "success_rate",
    "ttft_p50_ms",
    "ttft_p99_ms",
    "tpot_p50_ms",
    "tpot_p99_ms",
    "throughput_tok_s",
    "throughput_req_s",
    "wall_clock_s",
)


@dataclass(frozen=True)
class RunMeta:
    """Per-invocation provenance stamped onto every row of one sweep."""

    run_ts: str
    gpu: str
    git_sha: str = ""


def git_sha(default: str = "unknown") -> str:
    """Short git SHA of the working tree, or `default` if not a git repo."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip() or default
    except (subprocess.CalledProcessError, FileNotFoundError):
        return default


def point_to_row(point: SweepPoint, meta: RunMeta) -> dict[str, object]:
    """Flatten a SweepPoint + run metadata into a CSV row dict."""
    return {
        "run_ts": meta.run_ts,
        "git_sha": meta.git_sha,
        "gpu": meta.gpu,
        "engine": point.engine,
        "model": point.model,
        "knob_label": point.knob.label,
        "batching": point.knob.batching,
        "prefix_cache": point.knob.prefix_cache,
        "quantization": point.knob.quantization,
        "workload": point.workload,
        "concurrency": point.concurrency,
        "n_requests": point.n_requests,
        "n_success": point.n_success,
        "n_errors": point.n_errors,
        "success_rate": round(point.success_rate, 4),
        "ttft_p50_ms": _round_nan(point.ttft_p50_ms),
        "ttft_p99_ms": _round_nan(point.ttft_p99_ms),
        "tpot_p50_ms": _round_nan(point.tpot_p50_ms),
        "tpot_p99_ms": _round_nan(point.tpot_p99_ms),
        "throughput_tok_s": round(point.throughput_tok_s, 2),
        "throughput_req_s": round(point.throughput_req_s, 4),
        "wall_clock_s": round(point.wall_clock_s, 3),
    }


def _round_nan(x: float, ndigits: int = 2) -> object:
    """Round, but emit "" for NaN so the CSV stays free of the literal `nan`."""
    if x != x:  # NaN
        return ""
    return round(x, ndigits)


def append_points(path: Path, points: list[SweepPoint], meta: RunMeta) -> None:
    """Append rows to `path`, writing the header only when the file is new.

    Idempotent header handling: a fresh (or empty) file gets the header first; an
    existing non-empty file is appended to without a duplicate header.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        for point in points:
            writer.writerow(point_to_row(point, meta))
