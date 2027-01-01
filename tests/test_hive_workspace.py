"""Tests for Hive git worktrees, diff, sync, collect, and guarded apply."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from waypost.swarm.hive.store import HiveStore
from waypost.swarm.hive.workspace import (
    apply_collected,
    collect_patches,
    ensure_worktree,
    has_code,
    sha256_text,
    sync_files,
    unverified_reason,
    worker_diff,
)


def _init_repo(tmp_path: Path) -> str:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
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


def test_has_code_and_unverified_reason() -> None:
    md_patch = "diff --git a/notes.md b/notes.md\n+++ b/notes.md\n@@ -0,0 +1 @@\n+hi\n"
    py_patch = "diff --git a/app.py b/app.py\n+++ b/app.py\n@@ -0,0 +1 @@\n+x = 1\n"
    assert not has_code(md_patch)
    assert has_code(py_patch)

    assert unverified_reason({}, md_patch) is None
    assert "acceptance" in (unverified_reason({}, py_patch) or "")

    state = {"check": {"accept": "pytest", "ok": True, "patch_sha": sha256_text(py_patch)}}
    assert "independent verification" in (unverified_reason(state, py_patch) or "")

    state["verify"] = {"ok": True, "patch_sha": sha256_text(py_patch)}
    assert unverified_reason(state, py_patch) is None

    state["verify"] = {"ok": False, "reason": "risk too high", "patch_sha": sha256_text(py_patch)}
    assert "risk too high" in (unverified_reason(state, py_patch) or "")


def test_worktree_sync_collect_and_apply_guard(tmp_path: Path) -> None:
    base = _init_repo(tmp_path)
    store = HiveStore(tmp_path)
    wt_a = ensure_worktree(tmp_path, "alpha", base)
    wt_b = ensure_worktree(tmp_path, "beta", base)
    state = {
        "goal": "Build feature",
        "base": base,
        "accept": None,
        "check": None,
        "verify": None,
        "roster": {
            "alpha": {"role": "dev", "worktree": str(wt_a), "inherits": []},
            "beta": {"role": "reviewer", "worktree": str(wt_b), "inherits": []},
        },
    }
    store.save_state(state)

    (wt_a / "notes.md").write_text("decision: use cache\n", encoding="utf-8")
    (wt_b / "app.py").write_text("def answer() -> int:\n    return 42\n", encoding="utf-8")

    stat, diff = worker_diff(store, "alpha")
    assert "notes.md" in stat
    assert "use cache" in diff

    synced = sync_files(store, "alpha", "beta", ["notes.md"])
    assert synced["files"] == ["notes.md"]
    assert (wt_b / "notes.md").read_text(encoding="utf-8") == "decision: use cache\n"

    # Collect text-only patch from alpha -> applies cleanly without verify
    res_md = collect_patches(store, ["alpha"])
    assert res_md["applied"] == ["alpha"]
    applied_md = apply_collected(store)
    assert applied_md["lines"] > 0
    assert (tmp_path / "notes.md").read_text(encoding="utf-8") == "decision: use cache\n"

    # Collect code patch from beta with acceptance check
    res_code = collect_patches(
        store,
        ["beta"],
        accept="pytest",
        check_fn=lambda cmd, cwd: (True, "1 passed"),
    )
    assert res_code["check"]["ok"] is True

    # Must refuse without independent verify unless --unverified
    with pytest.raises(RuntimeError, match="independent verification"):
        apply_collected(store, force=True)

    # Once verify passes, apply succeeds (remove already-applied notes.md first)
    (tmp_path / "notes.md").unlink()
    patch_text = store.result_patch.read_text(encoding="utf-8")
    st = store.load_state()
    st["verify"] = {"ok": True, "patch_sha": sha256_text(patch_text)}
    store.save_state(st)
    apply_collected(store, force=True)
    assert (tmp_path / "app.py").exists()
