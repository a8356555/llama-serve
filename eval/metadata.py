"""Run metadata capture — git SHA + timestamp + caller-provided engine/model versions.

Per audit `docs/notes/06-eval-state-of-art-2026.md` §A3: every EvalReport must
record provenance so reproducibility audits work months later.
"""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone

from .types import RunMetadata


def capture_git_sha(repo_path: str | None = None) -> str | None:
    """Return the current HEAD commit SHA or None if not a git repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=repo_path,
            timeout=2,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return None


def default_metadata(
    engine_version: str = "unknown",
    model_version: str = "unknown",
    system_fingerprint: str | None = None,
    repo_path: str | None = None,
) -> RunMetadata:
    return RunMetadata(
        timestamp=datetime.now(timezone.utc).isoformat(),
        engine_version=engine_version,
        model_version=model_version,
        system_fingerprint=system_fingerprint,
        git_sha=capture_git_sha(repo_path=repo_path),
    )
