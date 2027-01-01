"""CLI subcommands for `waypost-swarm hive ...`."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from .bus import (
    assign_worker,
    format_status,
    init_hive,
    post_message,
    run_bus,
    send_wake,
    stop_bus,
    watch_bus,
)
from .quota import WaypostQuotaProvider
from .store import (
    DEFAULT_IDLE_STOP_S,
    DEFAULT_MAX_HOPS,
    DEFAULT_MAX_MESSAGES,
    DEFAULT_MAX_MINUTES,
    DEFAULT_WAIT_POLL_S,
    DEFAULT_WAIT_TIMEOUT_S,
    EXIT_ERR,
    EXIT_OK,
    HiveStore,
)
from .ui_bridge import register_hive_in_ui
from .verify import verify_collected
from .worker import WorkerPool
from .workspace import (
    apply_collected,
    apply_worker_patch,
    collect_patches,
    main_repo_root,
    sync_files,
    worker_diff,
)


def _shell_check(cmd: str, cwd: Path) -> tuple[bool, str]:
    res = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    return res.returncode == 0, (res.stdout + res.stderr)[-2000:]


def _resolve_root(repo: Path | None) -> Path:
    return main_repo_root(repo) if repo else main_repo_root(Path.cwd())


def register_hive_parser(subparsers: Any) -> argparse.ArgumentParser:
    """Attach `hive` and its subcommands to the main `waypost-swarm` parser."""
    hive = subparsers.add_parser("hive", help="Shared-board @mention swarm (herdr-mix analog)")
    hsub = hive.add_subparsers(dest="hive_command", required=True)

    p_init = hsub.add_parser("init", help="Initialize a new Hive board")
    p_init.add_argument("--repo", type=Path)
    p_init.add_argument("--goal", required=True)
    p_init.add_argument("--base", default="HEAD")
    p_init.add_argument("--no-relay", action="store_true")
    p_init.add_argument("--fixed-roster", action="store_true")
    p_init.add_argument("--max-hops", type=int, default=DEFAULT_MAX_HOPS)
    p_init.add_argument("--max-messages", type=int, default=DEFAULT_MAX_MESSAGES)
    p_init.add_argument("--accept")
    p_init.add_argument("--force", action="store_true")
    p_init.add_argument("--no-always-debate", action="store_true")
    p_init.add_argument("--min-debate-messages", type=int)
    p_init.add_argument("--base-url", default=os.getenv("WAYPOST_BASE_URL", "http://127.0.0.1:8080/v1"))
    p_init.add_argument("--privacy", choices=["normal", "strict"], default="normal")
    p_init.add_argument("--ui-dir", type=Path, help="Register this Hive run in the /swarm UI root")

    p_assign = hsub.add_parser("assign", help="Assign a role and brief to a Hive agent")
    p_assign.add_argument("--repo", type=Path)
    p_assign.add_argument("agent")
    p_assign.add_argument("--role", required=True)
    p_assign.add_argument("--model", help="Pin a specific LLM model key to this agent")
    brief_grp = p_assign.add_mutually_exclusive_group(required=True)
    brief_grp.add_argument("--brief")
    brief_grp.add_argument("--brief-file", type=Path)
    p_assign.add_argument("--reset", action="store_true")
    p_assign.add_argument("--pin", action="store_true")
    p_assign.add_argument("--base-url", default=os.getenv("WAYPOST_BASE_URL", "http://127.0.0.1:8080/v1"))

    p_post = hsub.add_parser("post", help="Post a message to the shared board")
    p_post.add_argument("--repo", type=Path)
    p_post.add_argument("--from", dest="sender", required=True)
    p_post.add_argument("--to", default="coordinator")
    p_post.add_argument("--kind", default="post")
    txt_grp = p_post.add_mutually_exclusive_group(required=True)
    txt_grp.add_argument("--text")
    txt_grp.add_argument("--file", type=Path)

    p_wake = hsub.add_parser("wake", help="Wake an agent as coordinator (resets hops)")
    p_wake.add_argument("--repo", type=Path)
    p_wake.add_argument("agent")
    p_wake.add_argument("--text")
    p_wake.add_argument("--base-url", default=os.getenv("WAYPOST_BASE_URL", "http://127.0.0.1:8080/v1"))

    p_run = hsub.add_parser("run", help="Run the Hive bus loop")
    p_run.add_argument("--repo", type=Path)
    p_run.add_argument("--detach", action="store_true")
    p_run.add_argument("--max-minutes", type=float, default=DEFAULT_MAX_MINUTES)
    p_run.add_argument("--idle-stop", type=float, default=DEFAULT_IDLE_STOP_S)
    p_run.add_argument("--poll", type=float, default=DEFAULT_WAIT_POLL_S)
    p_run.add_argument("--quiet", action="store_true")
    p_run.add_argument("--base-url", default=os.getenv("WAYPOST_BASE_URL", "http://127.0.0.1:8080/v1"))

    p_watch = hsub.add_parser("watch", help="Watch a running Hive bus (exit 10/11/13)")
    p_watch.add_argument("--repo", type=Path)
    p_watch.add_argument("--timeout", type=float, default=DEFAULT_WAIT_TIMEOUT_S)
    p_watch.add_argument("--poll", type=float, default=DEFAULT_WAIT_POLL_S)

    p_stop = hsub.add_parser("stop", help="Stop the background Hive bus")
    p_stop.add_argument("--repo", type=Path)

    p_status = hsub.add_parser("status", help="Show Hive roster and bus status")
    p_status.add_argument("--repo", type=Path)

    p_diff = hsub.add_parser("diff", help="Show diff of an agent's worktree")
    p_diff.add_argument("--repo", type=Path)
    p_diff.add_argument("agent")

    p_sync = hsub.add_parser("sync", help="Copy files from one agent worktree to another")
    p_sync.add_argument("--repo", type=Path)
    p_sync.add_argument("src")
    p_sync.add_argument("dst")
    p_sync.add_argument("paths", nargs="*")

    p_patch = hsub.add_parser("patch", help="Apply a patch file to an agent worktree")
    p_patch.add_argument("--repo", type=Path)
    p_patch.add_argument("agent")
    p_patch.add_argument("patch_file", type=Path)

    p_collect = hsub.add_parser("collect", help="Merge agent worktrees into result.patch")
    p_collect.add_argument("--repo", type=Path)
    p_collect.add_argument("agents", nargs="+")
    p_collect.add_argument("--accept")

    p_verify = hsub.add_parser("verify", help="Run independent verification on result.patch")
    p_verify.add_argument("--repo", type=Path)
    p_verify.add_argument("--test-cmd")
    p_verify.add_argument("--base-url", default=os.getenv("WAYPOST_BASE_URL", "http://127.0.0.1:8080/v1"))

    p_apply = hsub.add_parser("apply", help="Apply result.patch to the working tree")
    p_apply.add_argument("--repo", type=Path)
    p_apply.add_argument("--force", action="store_true")
    p_apply.add_argument("--unverified", action="store_true")
    return hive


def handle_hive_args(args: Any) -> int:
    """Dispatch `waypost-swarm hive <subcommand>` and return process exit code."""
    cmd = args.hive_command
    root = _resolve_root(getattr(args, "repo", None))
    store = HiveStore(root)

    if cmd == "init":
        state = init_hive(
            root,
            args.goal,
            base=args.base,
            relay=not args.no_relay,
            fixed_roster=args.fixed_roster,
            max_hops=args.max_hops,
            max_messages=args.max_messages,
            accept=args.accept,
            force=args.force,
            # Strict leaves the choice of models to the router.
            base_url=None if args.privacy == "strict" else args.base_url,
            privacy=args.privacy,
            always_debate=not args.no_always_debate,
            min_debate_messages=args.min_debate_messages,
        )
        out: dict[str, Any] = {"board": str(store.board_md), "base": state["base"]}
        if args.ui_dir:
            out["ui_run_id"] = register_hive_in_ui(args.ui_dir, root)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return EXIT_OK

    if cmd == "assign":
        brief = args.brief if args.brief is not None else args.brief_file.read_text(encoding="utf-8")
        be = WorkerPool(store, base_url=args.base_url)
        qp = WaypostQuotaProvider(base_url=args.base_url)
        res = assign_worker(
            store, be, args.agent, args.role, brief,
            reset=args.reset, pin=args.pin, model=args.model, quota_provider=qp, wake=False,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return EXIT_OK

    if cmd == "post":
        text = args.text if args.text is not None else args.file.read_text(encoding="utf-8")
        res = post_message(store, args.sender, args.to, text, kind=args.kind)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return EXIT_OK

    if cmd == "wake":
        be = WorkerPool(store, base_url=args.base_url)
        res = send_wake(store, be, args.agent, text=args.text)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return EXIT_OK

    if cmd == "run":
        if args.detach:
            proc_cmd = [
                sys.executable, "-m", "waypost.swarm", "hive", "run",
                "--repo", str(root),
                "--max-minutes", str(args.max_minutes),
                "--idle-stop", str(args.idle_stop),
                "--poll", str(args.poll),
                "--base-url", args.base_url,
                "--quiet",
            ]
            store.dir.mkdir(parents=True, exist_ok=True)
            with store.log_path.open("a", encoding="utf-8") as fh:
                proc = subprocess.Popen(
                    proc_cmd, cwd=root, stdout=fh, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL, start_new_session=True,
                )
            print(json.dumps({"pid": proc.pid, "log": str(store.log_path)}))
            return EXIT_OK
        return run_bus(
            store,
            max_minutes=args.max_minutes,
            idle_stop_s=args.idle_stop,
            poll_s=args.poll,
            quiet=args.quiet,
            base_url=args.base_url,
        )

    if cmd == "watch":
        code, reason = watch_bus(store, timeout=args.timeout, poll=args.poll)
        print(reason, flush=True)
        return code

    if cmd == "stop":
        print(json.dumps({"stopped": stop_bus(store)}))
        return EXIT_OK

    if cmd == "status":
        print(format_status(store))
        return EXIT_OK

    if cmd == "diff":
        stat, diff = worker_diff(store, args.agent)
        if stat:
            print(stat)
        if diff:
            print(diff)
        return EXIT_OK

    if cmd == "sync":
        print(json.dumps(sync_files(store, args.src, args.dst, args.paths or None), ensure_ascii=False))
        return EXIT_OK

    if cmd == "patch":
        print(json.dumps(apply_worker_patch(store, args.agent, args.patch_file), ensure_ascii=False))
        return EXIT_OK

    if cmd == "collect":
        res = collect_patches(store, args.agents, accept=args.accept, check_fn=_shell_check)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if res.get("check") and not res["check"]["ok"]:
            return EXIT_ERR
        return EXIT_OK

    if cmd == "verify":
        verdict = verify_collected(store, base_url=args.base_url, test_cmd=args.test_cmd)
        print(json.dumps(verdict, ensure_ascii=False, indent=2))
        return EXIT_OK if verdict.get("ok") else EXIT_ERR

    if cmd == "apply":
        print(json.dumps(apply_collected(store, force=args.force, unverified=args.unverified), ensure_ascii=False))
        return EXIT_OK

    print(f"Error: unknown hive command: {cmd}", file=sys.stderr)
    return EXIT_ERR
