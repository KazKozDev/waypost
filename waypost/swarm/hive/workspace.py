"""Git worktree isolation, diffing, patch sync, collect, and guarded apply for Hive."""
from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

from .store import HiveStore

PATCH_FILE_RE = re.compile(r'^diff --git .* "?b/(.+?)"?$', re.M)
TEXT_SUFFIXES = {
    ".md",
    ".markdown",
    ".txt",
    ".rst",
    ".csv",
    ".tsv",
    ".json",
    ".pdf",
    ".docx",
    ".png",
    ".jpg",
    ".svg",
}


def sha256_text(text: str) -> str:
    """Return hex SHA-256 digest for UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main_repo_root(start: Path | None = None) -> Path:
    """Locate the main git repository root even when invoked from a worktree."""
    cwd = Path(start or Path.cwd()).resolve()
    res = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"],
        cwd=cwd,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError(f"not a git repository: {cwd}")
    common = Path(res.stdout.strip())
    if not common.is_absolute():
        common = (cwd / common).resolve()
    return common.parent if common.name == ".git" else common


def ensure_exclude(repo_root: Path) -> None:
    """Add `.waypost/` to `.git/info/exclude` if not already present."""
    res = subprocess.run(
        ["git", "rev-parse", "--git-path", "info/exclude"],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return
    exclude_path = Path(res.stdout.strip())
    if not exclude_path.is_absolute():
        exclude_path = repo_root / exclude_path
    exclude_path.parent.mkdir(parents=True, exist_ok=True)
    current = exclude_path.read_text(encoding="utf-8") if exclude_path.exists() else ""
    if ".waypost/" not in current.splitlines():
        prefix = "\n" if current and not current.endswith("\n") else ""
        exclude_path.write_text(current + prefix + ".waypost/\n", encoding="utf-8")


def ensure_worktree(repo_root: Path, agent_name: str, base: str) -> Path:
    """Return an isolated git worktree at `<repo>/.waypost/wt/<agent_name>`."""
    wt = repo_root / ".waypost" / "wt" / agent_name
    if wt.exists() and (wt / ".git").exists():
        return wt
    wt.parent.mkdir(parents=True, exist_ok=True)
    ensure_exclude(repo_root)
    res = subprocess.run(
        ["git", "worktree", "add", "--detach", "-q", str(wt), base],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"failed to create worktree for `{agent_name}`: {res.stderr.strip()}")
    return wt


def reset_worktree(wt: Path, base: str) -> None:
    """Reset a worktree back to `base`, preserving `.waypost_out`."""
    subprocess.run(["git", "reset", "--hard", "-q", base], cwd=wt, check=True)
    subprocess.run(["git", "clean", "-fd", "-q", "-e", ".waypost_out"], cwd=wt, check=True)


def diff_worktree(wt: Path, base: str) -> str:
    """Produce a binary-safe unified diff of a worktree relative to `base`."""
    subprocess.run(["git", "add", "-A"], cwd=wt, check=True, capture_output=True)
    spec = [
        "--",
        ".",
        ":(exclude,glob)**/.waypost*/**",
        ":(exclude,glob)**/__pycache__/**",
        ":(exclude,glob)**/.pytest_cache/**",
        ":(exclude,glob)**/.ruff_cache/**",
        ":(exclude,glob)**/node_modules/**",
    ]
    res = subprocess.run(
        ["git", "diff", "--cached", "--binary", base, *spec],
        cwd=wt,
        capture_output=True,
        text=True,
        check=True,
    )
    subprocess.run(["git", "reset", "-q"], cwd=wt, capture_output=True)
    return res.stdout


def worker_diff(
    store: HiveStore,
    agent_name: str,
    wt_diff_fn: Callable[[Path, str], str] | None = None,
) -> tuple[str, str]:
    """Return `(stat, diff)` for an agent's worktree relative to the hive base."""
    state = store.load_state()
    if agent_name not in state["roster"]:
        raise RuntimeError(f"`{agent_name}` is not in the hive roster")
    wt = Path(state["roster"][agent_name]["worktree"])
    if not wt.exists():
        raise RuntimeError(f"worktree not found: {wt}")
    differ = wt_diff_fn or diff_worktree
    diff = differ(wt, state["base"])
    if not diff.strip():
        return "", ""
    stat = subprocess.run(
        ["git", "apply", "--stat", "-"],
        cwd=wt,
        input=diff,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return stat, diff


def sync_files(
    store: HiveStore,
    src_agent: str,
    dst_agent: str,
    paths: list[str] | None = None,
) -> dict[str, Any]:
    """Copy selected (or all modified) files from `src_agent` to `dst_agent`."""
    state = store.load_state()
    for name in (src_agent, dst_agent):
        if name not in state["roster"]:
            raise RuntimeError(f"`{name}` is not in the hive roster")
    src_wt = Path(state["roster"][src_agent]["worktree"]).resolve()
    dst_wt = Path(state["roster"][dst_agent]["worktree"]).resolve()

    rel_paths: list[str] = []
    if paths:
        rel_paths = list(paths)
    else:
        diff = diff_worktree(src_wt, state["base"])
        if diff.strip():
            stat = subprocess.run(
                ["git", "apply", "--numstat", "-z", "-"],
                cwd=src_wt,
                input=diff,
                capture_output=True,
                text=True,
            ).stdout
            for entry in stat.split("\0"):
                if not entry:
                    continue
                rel = entry.split("\t", 2)[-1]
                if rel:
                    rel_paths.append(rel)

    if not rel_paths:
        raise RuntimeError(f"`{src_agent}` has no files to sync")

    copied: list[str] = []
    for rel in rel_paths:
        src_f = (src_wt / rel).resolve()
        dst_f = (dst_wt / rel).resolve()
        try:
            src_f.relative_to(src_wt)
            dst_f.relative_to(dst_wt)
        except ValueError as exc:
            raise RuntimeError(f"unsafe path outside worktree: {rel}") from exc
        if not src_f.is_file():
            raise RuntimeError(f"file not found in `{src_agent}`: {rel}")
        dst_f.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_f, dst_f)
        copied.append(rel)
    return {"from": src_agent, "to": dst_agent, "files": copied}


def apply_worker_patch(store: HiveStore, target_agent: str, patch_path: Path) -> dict[str, Any]:
    """Apply a unified diff patch directly into `target_agent`'s worktree."""
    state = store.load_state()
    if target_agent not in state["roster"]:
        raise RuntimeError(f"`{target_agent}` is not in the hive roster")
    if not patch_path.exists():
        raise RuntimeError(f"patch file not found: {patch_path}")
    patch = patch_path.read_text(encoding="utf-8")
    if not patch.strip():
        raise RuntimeError("patch file is empty")
    wt = Path(state["roster"][target_agent]["worktree"]).resolve()
    res = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"],
        cwd=wt,
        input=patch,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        res = subprocess.run(
            ["git", "apply", "--3way", "-"],
            cwd=wt,
            input=patch,
            capture_output=True,
            text=True,
        )
    if res.returncode != 0:
        raise RuntimeError(
            f"patch did not apply cleanly to `{target_agent}`:\n{(res.stderr or res.stdout).strip()}"
        )
    stat = subprocess.run(
        ["git", "apply", "--stat", "-"],
        cwd=wt,
        input=patch,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {"target": target_agent, "patch": str(patch_path), "stat": stat}


def has_code(patch: str) -> bool:
    """Return True if the patch modifies any non-text/data file."""
    return any(Path(f).suffix.lower() not in TEXT_SUFFIXES for f in PATCH_FILE_RE.findall(patch))


def unverified_reason(state: dict[str, Any], patch: str) -> str | None:
    """Return why a collected patch cannot be applied directly, or None if safe."""
    digest = sha256_text(patch)
    check = state.get("check")
    fresh = bool(check) and check.get("patch_sha") == digest
    if fresh and not check.get("ok"):
        return f"acceptance command `{check.get('accept')}` failed"
    if (state.get("accept") or has_code(patch)) and not fresh:
        return (
            "collected result has not passed acceptance: "
            '`waypost-swarm hive collect ... --accept "<command>"`'
        )
    if has_code(patch):
        verify = state.get("verify")
        verify_fresh = bool(verify) and verify.get("patch_sha") == digest
        if verify_fresh and verify.get("ok"):
            return None
        if verify_fresh and not verify.get("ok"):
            return f"independent verification failed: {verify.get('reason', 'rejected')}"
        return (
            "code passed acceptance, but not independent verification: "
            "`waypost-swarm hive verify`"
        )
    return None


def collect_patches(
    store: HiveStore,
    agent_names: list[str],
    wt_diff_fn: Callable[[Path, str], str] | None = None,
    accept: str | None = None,
    check_fn: Callable[[str, Path], tuple[bool, str]] | None = None,
) -> dict[str, Any]:
    """Merge selected agents' worktrees into `result.patch` and optionally run `--accept`."""
    state = store.load_state()
    if not agent_names:
        raise RuntimeError("specify at least one agent for collect")
    for name in agent_names:
        if name not in state["roster"]:
            raise RuntimeError(f"`{name}` is not in the hive roster")

    check_dir = store.root / ".waypost" / "wt" / "_hive_check"
    if not check_dir.exists() or not (check_dir / ".git").exists():
        check_dir.parent.mkdir(parents=True, exist_ok=True)
        ensure_exclude(store.root)
        res = subprocess.run(
            ["git", "worktree", "add", "--detach", "-q", str(check_dir), state["base"]],
            cwd=store.root,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"failed to create check worktree: {res.stderr.strip()}")
    subprocess.run(["git", "reset", "--hard", "-q", state["base"]], cwd=check_dir, check=True)
    subprocess.run(["git", "clean", "-fd", "-q"], cwd=check_dir, check=True)

    differ = wt_diff_fn or diff_worktree
    applied: list[str] = []
    skipped: list[str] = []
    for name in agent_names:
        wt = Path(state["roster"][name]["worktree"])
        diff = differ(wt, state["base"])
        if not diff.strip():
            skipped.append(name)
            continue
        res = subprocess.run(
            ["git", "apply", "--3way", "-"],
            cwd=check_dir,
            input=diff,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"conflict applying patch from `{name}`:\n{(res.stderr or res.stdout).strip()}"
            )
        applied.append(name)

    combined = differ(check_dir, state["base"])
    store.dir.mkdir(parents=True, exist_ok=True)
    store.result_patch.write_text(combined, encoding="utf-8")
    stat = (
        subprocess.run(
            ["git", "apply", "--stat", "-"],
            cwd=check_dir,
            input=combined,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if combined.strip()
        else ""
    )
    accept_cmd = accept or state.get("accept")
    check: dict[str, Any] | None = None
    if accept_cmd and check_fn and combined.strip():
        ok, log = check_fn(accept_cmd, check_dir)
        authors = sorted({a for n in applied for a in (n, *state["roster"][n].get("inherits", []))})
        check = {
            "accept": accept_cmd,
            "ok": bool(ok),
            "log": log,
            "patch_sha": sha256_text(combined),
            "authors": authors,
        }
    with store.locked():
        cur = store.load_state()
        cur["accept"] = accept_cmd
        cur["check"] = check
        if cur.get("verify") and cur["verify"].get("patch_sha") != sha256_text(combined):
            cur["verify"] = None
        store.save_state(cur)
    return {
        "check": check,
        "applied": applied,
        "skipped": skipped,
        "patch": str(store.result_patch),
        "lines": combined.count("\n"),
        "stat": stat,
    }


def apply_collected(
    store: HiveStore,
    force: bool = False,
    unverified: bool = False,
) -> dict[str, Any]:
    """Apply `result.patch` to the main repository working tree."""
    if not store.result_patch.exists():
        raise RuntimeError(
            "no collected patch (.waypost/swarm/result.patch). Run `waypost-swarm hive collect ...`"
        )
    patch = store.result_patch.read_text(encoding="utf-8")
    if not patch.strip():
        raise RuntimeError("collected patch is empty")
    reason = unverified_reason(store.load_state(), patch)
    if reason and not unverified:
        raise RuntimeError(f"{reason}. Pass --unverified only with explicit user approval")
    if not force:
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=store.root,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if dirty:
            raise RuntimeError(
                "working tree has uncommitted changes; commit them or pass --force"
            )
    chk = subprocess.run(
        ["git", "apply", "--check", "-"],
        cwd=store.root,
        input=patch,
        capture_output=True,
        text=True,
    )
    if chk.returncode != 0:
        raise RuntimeError(f"patch does not apply cleanly:\n{chk.stderr.strip()}")
    subprocess.run(["git", "apply", "-"], cwd=store.root, input=patch, check=True, text=True)
    return {"applied": str(store.result_patch), "lines": patch.count("\n")}
