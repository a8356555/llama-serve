"""Rendering test for plot_sweep — skipped when matplotlib (the optional viz
extra) is not installed. The data-path logic (load_sweep, series_for_metric) is
covered matplotlib-free in test_sweep.py."""

from __future__ import annotations

from pathlib import Path

import pytest

matplotlib = pytest.importorskip("matplotlib")

from inference.bench.csv_io import RunMeta, append_points  # noqa: E402
from inference.bench.plot_sweep import plot_all  # noqa: E402
from tests.inference.test_sweep import _point  # noqa: E402


def test_plot_all_writes_png_per_metric(tmp_path: Path):
    csv_path = tmp_path / "sweep.csv"
    meta = RunMeta(run_ts="2026-07-11T00:00:00+00:00", gpu="L4", git_sha="abc123")
    points = [
        _point("batching_on", 1),
        _point("batching_on", 4),
        _point("batching_off", 1),
        _point("batching_off", 4),
    ]
    append_points(csv_path, points, meta)

    out_dir = tmp_path / "plots"
    written = plot_all(csv_path, out_dir)

    assert len(written) == 3  # throughput, ttft_p99, tpot_p50
    for path in written:
        assert path.exists()
        assert path.stat().st_size > 0
