"""Tests for independent verification of collected Hive code patches."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from waypost.swarm.hive.store import HiveStore
from waypost.swarm.hive.verify import verify_collected
from waypost.swarm.hive.workspace import apply_collected, collect_patches, ensure_worktree


def _init_repo(tmp_path: Path) -> str:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=tmp_path, check=True)
    (tmp_path / "README.md").write_text("# Demo\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=tmp_path, check=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def test_verify_allows_apply_after_approval_and_blocks_rejection(tmp_path: Path) -> None:
    base = _init_repo(tmp_path)
    store = HiveStore(tmp_path)
    wt = ensure_worktree(tmp_path, "dev", base)
    store.save_state(
        {
            "goal": "Add helper",
            "base": base,
            "accept": None,
            "check": None,
            "verify": None,
            "roster": {"dev": {"role": "dev", "worktree": str(wt), "inherits": []}},
        }
    )
    (wt / "helper.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")

    collect_patches(store, ["dev"], accept="true", check_fn=lambda cmd, cwd: (True, "ok"))

    rejected = verify_collected(store, reviewer_fn=lambda p, g, a: (False, "missing edge test"))
    assert rejected["ok"] is False
    with pytest.raises(RuntimeError, match="missing edge test"):
        apply_collected(store, force=True)

    approved = verify_collected(store, reviewer_fn=lambda p, g, a: (True, "looks clean"))
    assert approved["ok"] is True
    apply_collected(store, force=True)
    assert (tmp_path / "helper.py").exists()
