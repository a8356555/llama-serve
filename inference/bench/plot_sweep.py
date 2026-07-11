"""Plot Phase 1 sweep CSVs into the three comparison curves.

Reads a CSV produced by `sweep_cli.py` and, for a chosen metric, draws one line
per `knob_label` against concurrency — the on/off comparison the sweep exists to
show. Loading/grouping (pandas) is separated from rendering (matplotlib) so the
data path is unit-testable without a display backend.

    python -m inference.bench.plot_sweep \\
        --csv results/phase1_sweep.csv \\
        --out-dir results/plots

matplotlib is an optional dependency (`pip install -e '.[viz]'`); it is imported
lazily so importing this module never requires it.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# (metric column, human label, filename stem). These are the Phase 1 hero curves.
PLOT_SPECS: tuple[tuple[str, str, str], ...] = (
    ("throughput_tok_s", "Throughput (output tok/s)", "throughput_vs_concurrency"),
    ("ttft_p99_ms", "TTFT p99 (ms)", "ttft_p99_vs_concurrency"),
    ("tpot_p50_ms", "TPOT p50 (ms)", "tpot_p50_vs_concurrency"),
)


def load_sweep(path: Path) -> pd.DataFrame:
    """Load a sweep CSV, validating the required columns are present."""
    df = pd.read_csv(path)
    required = {"knob_label", "concurrency"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV {path} missing required columns: {sorted(missing)}")
    return df


def series_for_metric(df: pd.DataFrame, metric: str) -> dict[str, list[tuple[int, float]]]:
    """Group rows into {knob_label: [(concurrency, value), ...]} sorted by concurrency.

    Pure and matplotlib-free — this is the plotting logic worth unit-testing. Rows
    with a blank/NaN metric (e.g. TPOT for a run that produced no multi-token
    responses) are dropped from that series rather than plotted as 0.
    """
    if metric not in df.columns:
        raise ValueError(f"metric {metric!r} not in CSV columns: {list(df.columns)}")
    series: dict[str, list[tuple[int, float]]] = {}
    for label, group in df.groupby("knob_label"):
        pairs = [
            (int(c), float(v))
            for c, v in zip(group["concurrency"], group[metric], strict=True)
            if pd.notna(v)
        ]
        pairs.sort()
        series[str(label)] = pairs
    return series


def plot_metric(df: pd.DataFrame, metric: str, ylabel: str, out_path: Path) -> Path:
    """Render one metric-vs-concurrency figure, one line per knob_label."""
    import matplotlib

    matplotlib.use("Agg")  # headless: never require a display
    import matplotlib.pyplot as plt

    series = series_for_metric(df, metric)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, pairs in sorted(series.items()):
        if not pairs:
            continue
        xs, ys = zip(*pairs, strict=True)
        ax.plot(xs, ys, marker="o", label=label)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Concurrency")
    ax.set_ylabel(ylabel)
    ax.set_title(ylabel + " vs concurrency")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def plot_all(csv_path: Path, out_dir: Path) -> list[Path]:
    """Draw all PLOT_SPECS present in the CSV; return the written paths."""
    df = load_sweep(csv_path)
    written: list[Path] = []
    for metric, ylabel, stem in PLOT_SPECS:
        if metric not in df.columns:
            continue
        written.append(plot_metric(df, metric, ylabel, out_dir / f"{stem}.png"))
    return written


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, default=Path("results/phase1_sweep.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/plots"))
    args = p.parse_args()
    for path in plot_all(args.csv, args.out_dir):
        print(f"Wrote {path}")
