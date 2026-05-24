"""Tests for eval/metadata.py — run provenance capture (audit §A3)."""

from __future__ import annotations

import re
import tempfile

from eval.metadata import capture_git_sha, default_metadata
from eval.types import RunMetadata


def test_capture_git_sha_in_llama_serve_repo():
    import pathlib

    here = pathlib.Path(__file__).resolve()
    sha = capture_git_sha(repo_path=str(here.parent))
    assert sha is not None
    assert re.fullmatch(r"[0-9a-f]{40}", sha)


def test_capture_git_sha_outside_repo_returns_none():
    with tempfile.TemporaryDirectory() as td:
        assert capture_git_sha(repo_path=td) is None


def test_default_metadata_minimal_fields():
    m = default_metadata()
    assert isinstance(m, RunMetadata)
    assert m.engine_version == "unknown"
    assert m.model_version == "unknown"
    assert m.system_fingerprint is None
    assert m.timestamp.endswith("+00:00") or m.timestamp.endswith("Z")


def test_default_metadata_custom_fields():
    m = default_metadata(
        engine_version="vllm-0.7.0",
        model_version="meta-llama/Llama-3.2-3B-Instruct",
        system_fingerprint="fp_abc123",
    )
    assert m.engine_version == "vllm-0.7.0"
    assert m.model_version == "meta-llama/Llama-3.2-3B-Instruct"
    assert m.system_fingerprint == "fp_abc123"


def test_default_metadata_timestamp_iso8601_utc():
    m = default_metadata()
    assert "T" in m.timestamp
    assert "+00:00" in m.timestamp or m.timestamp.endswith("Z")
