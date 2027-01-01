"""Independent verification of collected Hive code patches before apply."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Callable

from .store import HiveStore
from .worker import call_waypost_chat
from .workspace import has_code, sha256_text


def candidate(store: HiveStore) -> dict[str, Any]:
    """Return the collected patch metadata ready for independent verification."""
    state = store.load_state()
    patch = store.result_patch.read_text(encoding="utf-8") if store.result_patch.exists() else ""
    if not patch.strip():
        raise RuntimeError("no collected patch: run `waypost-swarm hive collect ...` first")
    check = state.get("check")
    if not check or check.get("patch_sha") != sha256_text(patch) or not check.get("ok"):
        raise RuntimeError(
            'collected patch must pass acceptance first: `waypost-swarm hive collect ... --accept "<cmd>"`'
        )
    return {
        "goal": state["goal"],
        "base": state["base"],
        "accept": check["accept"],
        "authors": check["authors"],
        "patch": str(store.result_patch),
        "patch_text": patch,
    }


def _parse_verdict(raw: str) -> tuple[bool, str]:
    """Read the reviewer's JSON, fenced or not. Anything but an explicit
    `"ok": true` is a refusal: this verdict lets code into the repository."""
    match = re.search(r"\{.*\}", raw, re.S)
    try:
        parsed = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        parsed = None
    if not isinstance(parsed, dict):
        return False, f"reviewer gave no readable verdict: {raw[:300]!r}"
    ok = parsed.get("ok") is True
    reason = str(parsed.get("reason") or "").strip()
    return ok, reason or ("approved" if ok else "rejected without a reason")


def _default_review(
    patch_text: str,
    goal: str,
    authors: list[str],
    base_url: str,
    *,
    privacy: str = "default",
) -> tuple[bool, str]:
    prompt = (
        f"Goal: {goal}\n"
        f"Authors: {', '.join(authors) or 'unknown'}\n"
        "Review the unified diff below as an independent verifier. "
        'Reply strictly with JSON: {"ok": true|false, "reason": "short summary"}.\n\n'
        f"```diff\n{patch_text[:18000]}\n```"
    )
    raw = call_waypost_chat(
        base_url=base_url,
        model="auto",
        system="You are a strict independent code reviewer checking correctness and risk.",
        user=prompt,
        session_id="hive-independent-verifier",
        timeout=120.0,
        max_tokens=512,
        privacy=privacy,
    )
    return _parse_verdict(raw)


def verify_collected(
    store: HiveStore,
    *,
    base_url: str = "http://127.0.0.1:8080/v1",
    test_cmd: str | None = None,
    reviewer_fn: Callable[[str, str, list[str]], tuple[bool, str]] | None = None,
) -> dict[str, Any]:
    """Run independent verification on `result.patch` and store the verdict in state."""
    cand = candidate(store)
    patch_text = cand["patch_text"]
    digest = sha256_text(patch_text)

    if test_cmd:
        check_dir = store.root / ".waypost" / "wt" / "_hive_check"
        res = subprocess.run(
            test_cmd,
            shell=True,
            cwd=check_dir if check_dir.exists() else store.root,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            verdict = {
                "ok": False,
                "reason": f"independent test command `{test_cmd}` failed",
                "log": (res.stdout + res.stderr)[-2000:],
                "patch_sha": digest,
                "has_code": has_code(patch_text),
            }
            with store.locked():
                st = store.load_state()
                st["verify"] = verdict
                store.save_state(st)
            return verdict

    if reviewer_fn is not None:
        ok, reason = reviewer_fn(patch_text, cand["goal"], cand["authors"])
    else:
        ok, reason = _default_review(
            patch_text,
            cand["goal"],
            cand["authors"],
            base_url,
            privacy=store.load_state().get("privacy", "default"),
        )

    verdict = {
        "ok": bool(ok),
        "reason": reason,
        "patch_sha": digest,
        "has_code": has_code(patch_text),
    }
    with store.locked():
        st = store.load_state()
        st["verify"] = verdict
        store.save_state(st)
    return verdict
