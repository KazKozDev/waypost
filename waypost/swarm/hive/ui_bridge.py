"""Bridge between Hive runs (`.waypost/swarm/`) and the existing `/swarm` UI tab."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .attachments import add_to_run, decode_files, write_files
from .briefing import CRITIC_BRIEF, LEAD_BRIEF
from .bus import assign_worker, init_hive, post_message, stop_bus
from .quota import fetch_distinct_models
from .store import EXIT_DONE, HiveStore, extract_mentions

MAX_HIVE_AGENTS = 5
LEAD = "architect"
UI_MAX_HOPS = 16
UI_MAX_MESSAGES = 60
_EXTRA_AGENT_NAMES = ("architect", "critic", "builder", "researcher", "reviewer")
_EXTRA_AGENT_ROLES = {
    "architect": "Architect — propose structure and challenge trade-offs",
    "critic": "Critic — find flaws, risks, edge cases, and missing evidence",
    "builder": "Builder — implement concrete changes and tests",
    "researcher": "Researcher — verify facts, citations, and assumptions",
    "reviewer": "Reviewer — audit final consistency and open questions",
}


def hive_store_for(directory: Path) -> HiveStore:
    """Resolve the HiveStore inside a UI run directory (or external repo symlink/ref)."""
    ref = directory / "hive_ref.json"
    if ref.exists():
        try:
            data = json.loads(ref.read_text(encoding="utf-8"))
            repo_root = Path(str(data.get("repo_root", directory)))
            state_subdir = str(data.get("state_subdir", ".waypost/swarm"))
            return HiveStore(repo_root, state_subdir=state_subdir)
        except (OSError, ValueError, KeyError):
            pass
    return HiveStore(directory)


def is_hive_run(directory: Path) -> bool:
    """Return True if `directory` hosts or references a Hive swarm run."""
    if (directory / "hive_ref.json").exists():
        return True
    return (directory / ".waypost" / "swarm" / "state.json").exists()


def _map_status(state: dict[str, Any], store: HiveStore, running: bool) -> str:
    if running:
        return "running"
    if store.status_path.exists():
        try:
            st = json.loads(store.status_path.read_text(encoding="utf-8"))
            if int(st.get("exit_code", -1)) == EXIT_DONE:
                return "completed"
            return "partial"
        except (OSError, ValueError):
            pass
    roster = state.get("roster", {})
    if roster and all(i.get("status") in ("done", "spent", "exited") for i in roster.values()):
        return "completed"
    if state.get("closing"):
        return "partial"
    return "idle"


def _stop_reason(store: HiveStore) -> str | None:
    """Why the run ended without an answer, as the bus wrote it."""
    try:
        return str(json.loads(store.status_path.read_text(encoding="utf-8")).get("reason") or "") or None
    except (OSError, ValueError):
        return None


def hive_status(run_id: str, directory: Path, *, full_board: bool = False) -> dict[str, Any]:
    """Return a `SwarmService.status()`-compatible payload for a Hive run."""
    store = hive_store_for(directory)
    state = store.load_state()
    entries = store.load_entries()
    pid = store.running_pid()
    running = pid is not None
    status = _map_status(state, store, running)
    roster = state.get("roster", {})
    stand_ins = state.get("stand_ins", {})

    tasks: list[dict[str, Any]] = []
    agents_detail: list[dict[str, Any]] = []
    for name, info in roster.items():
        queued = info.get("queued") or []
        raw_status = str(info.get("status", "idle"))
        why = ""
        if queued:
            why = "queued: " + ", ".join(queued)
        elif name in stand_ins:
            why = f"replaced by @{stand_ins[name]}"
        elif raw_status == "closing":
            why = "waiting for final [DONE]"
        model_name = str(info.get("model") or "auto")
        tasks.append(
            {
                "id": f"@{name}",
                "goal": str(info.get("role", ""))[:200],
                "kind": "hive",
                "status": "done" if raw_status == "done" else raw_status,
                "phase": "closing" if info.get("closing") else raw_status,
                "attempts": int(info.get("turn") or 0),
                "depth": 0,
                "parent": None,
                "depends_on": [],
                "verified": raw_status == "done",
                "assessment": None,
                "why": why,
                "model": model_name,
            }
        )
        agent_msgs = [
            {
                "id": e.get("id", ""),
                "from": e.get("from", ""),
                "to": list(e.get("to") or []),
                "kind": e.get("kind", "post"),
                "auto": bool(e.get("auto")),
                "text": str(e.get("text", "")),
                "ts": e.get("ts"),
            }
            for e in entries
            if e.get("from") == name or name in (e.get("to") or []) or "all" in (e.get("to") or [])
        ]
        agents_detail.append(
            {
                "name": name,
                "role": str(info.get("role", "")),
                "model": model_name,
                "status": raw_status,
                "queued": list(queued),
                "worktree": str(info.get("worktree", "")),
                "turns": int(info.get("turn") or 0),
                "messages": agent_msgs[-40:],
            }
        )

    board_view: list[dict[str, Any]] = []
    shown = entries if full_board else entries[-60:]
    for idx, entry in enumerate(shown, start=max(1, len(entries) - len(shown) + 1)):
        to_list = entry.get("to") or []
        to_label = ", ".join(f"@{r}" for r in to_list) or "@all"
        board_view.append(
            {
                "id": idx,
                "entry_id": entry.get("id", f"M{idx}"),
                "kind": str(entry.get("kind", "post")),
                "author": f"{entry.get('from', '')} → {to_label}",
                "text": str(entry.get("text", "")),
                "auto": bool(entry.get("auto")),
                "hop": int(entry.get("hop") or 0),
                "ts": entry.get("ts"),
                "tools": entry.get("tools") or [],
            }
        )

    relay_label = (
        f"relay {state.get('hops_since_coord', 0)}/{state.get('max_hops', 12)}"
        if state.get("relay")
        else "coordinator-gated"
    )
    board_md = store.board_md.read_text(encoding="utf-8") if store.board_md.exists() else ""
    artifacts: list[str] = []
    if store.board_md.exists():
        artifacts.append(".waypost/swarm/board.md")
    if store.result_patch.exists():
        artifacts.append(".waypost/swarm/result.patch")

    return {
        "id": run_id,
        "engine": "hive",
        "status": status,
        "phase": relay_label,
        "round": state.get("hops_since_coord", 0),
        "calls": int(state.get("msg_count", 0)),
        "task": str(state.get("goal", "")),
        "draft": board_md,
        "error": _stop_reason(store) if status == "partial" else None,
        "paused": False,
        "pending_messages": [],
        "running": running,
        "monitor": [
            f"messages {state.get('msg_count', 0)}/{state.get('max_messages', 30)}",
            relay_label,
        ],
        "board": board_view,
        "board_total": len(entries),
        "tasks": tasks,
        "agents_detail": agents_detail,
        "max_agents": MAX_HIVE_AGENTS,
        "attachments": state.get("attachments", []),
        "collective": None,
        "tasks_total": len(roster),
        "tasks_done": sum(1 for i in roster.values() if i.get("status") == "done"),
        "tasks_partial": sum(
            1 for i in roster.values() if i.get("status") in ("blocked", "spent", "exited")
        ),
        "artifacts": artifacts,
    }


def hive_events(directory: Path, offset: int = 0) -> dict[str, Any]:
    """Return `SwarmService.events()`-compatible events derived from `run.log` + `board.jsonl`."""
    store = hive_store_for(directory)
    items: list[dict[str, Any]] = []
    if store.log_path.exists():
        for line in store.log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            items.append(
                {
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
                    "event": "hive_log",
                    "text": line,
                }
            )
    if not items and store.board_jsonl.exists():
        for entry in store.load_entries():
            to_label = ", ".join(f"@{r}" for r in entry.get("to") or [])
            items.append(
                {
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(entry.get("ts") or 0)),
                    "event": "board_post",
                    "author": entry.get("from", ""),
                    "text": f"{entry.get('id')} {entry.get('from')} → {to_label}: {entry.get('text', '')}",
                }
            )
    chunk = items[offset : offset + 100]
    return {"events": chunk, "next_offset": min(len(items), offset + 100)}


def hive_message(directory: Path, text: str, *, base_url: str, files: Any = None) -> dict[str, Any]:
    """Post the user's message to the board and make sure somebody answers it.

    A `@mention` addresses one agent, otherwise the whole team. The bus stops
    when a run is finished, so a follow-up starts it again."""
    store = hive_store_for(directory)
    own = hive_is_apps_own(directory)
    attached = decode_files(files)
    if attached and not own:
        raise RuntimeError("Files can be attached only to a run started in the app")
    if attached:
        with store.locked():
            state, names = add_to_run(store, store.load_state(), attached)
            store.save_state(state)
        text = f"{text.strip()}\n\nAttached: {', '.join(names)}"
    mentioned = extract_mentions(text, set(store.load_state().get("available_ops") or []))
    result = post_message(store, sender="coordinator", to=mentioned or ["all"], text=text, route_later=True)
    if own and store.running_pid() is None:
        _launch_hive_bus(store, base_url)
    return result


def hive_stop(directory: Path) -> bool:
    """Stop a Hive bus process attached to this UI run."""
    return stop_bus(hive_store_for(directory))


def hive_is_apps_own(directory: Path) -> bool:
    """A Hive run the app created, as opposed to one registered from a
    terminal, whose bus is not the app's to stop."""
    return is_hive_run(directory) and not (directory / "hive_ref.json").exists()


def hive_running(directory: Path) -> bool:
    return hive_store_for(directory).running_pid() is not None


def hive_terminate(directories: list[Path], grace_s: float) -> None:
    """Stop several buses at once: ask all, wait together, then force."""
    stores = [hive_store_for(d) for d in directories]
    for store in stores:
        if (pid := store.running_pid()) is not None:
            os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline and any(s.running_pid() for s in stores):
        time.sleep(0.1)
    for store in stores:
        if (pid := store.running_pid()) is None:
            continue
        try:
            os.killpg(pid, signal.SIGKILL)  # launched with start_new_session
        except OSError:
            pass
        store.pid_path.unlink(missing_ok=True)


def hive_resume(directory: Path, base_url: str) -> None:
    """Start the bus again. Turns in flight died with the old process:
    queue the latest message for those agents, so the bus wakes them."""
    store = hive_store_for(directory)
    with store.locked():
        state = store.load_state()
        entries = store.load_entries()
        for info in state["roster"].values():
            if info.get("status") == "working":
                info["status"] = "idle"
                if entries and not info.get("queued"):
                    info["queued"] = [entries[-1]["id"]]
        store.save_state(state)
    _launch_hive_bus(store, base_url)


def register_hive_in_ui(ui_runs_root: Path, repo_root: Path, run_id: str | None = None) -> str:
    """Register an existing git-repo Hive swarm so it appears in the `/swarm` UI tab."""
    import uuid

    rid = run_id or uuid.uuid4().hex
    target = Path(ui_runs_root).resolve() / rid
    target.mkdir(parents=True, exist_ok=True)
    ref_file = target / "hive_ref.json"
    ref_file.write_text(
        json.dumps(
            {
                "repo_root": str(Path(repo_root).resolve()),
                "state_subdir": ".waypost/swarm",
                "registered_pid": os.getpid(),
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return rid


class _DeferredBackend:
    name = "deferred"

    def state(self, name: str) -> str:
        _ = name
        return "idle"

    def turn(self, name: str) -> int:
        _ = name
        return 0

    def send(self, name: str, message: str, worktree: Path, model: str = "auto") -> None:
        _ = (name, message, worktree, model)

    def take_reply(self, name: str) -> str:
        _ = name
        return ""

    def last_error(self, name: str) -> str | None:
        _ = name
        return None


def _launch_hive_bus(store: HiveStore, base_url: str, max_minutes: float = 30.0) -> int:
    store.dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "waypost.swarm", "hive", "run",
        "--repo", str(store.root),
        "--base-url", base_url,
        "--max-minutes", str(max_minutes),
        "--quiet",
    ]
    with store.log_path.open("a", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            cmd,
            cwd=Path(__file__).resolve().parents[3],
            stdout=fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    return proc.pid


def hive_create_ui_run(
    directory: Path,
    task: str,
    *,
    base_url: str = "http://127.0.0.1:8080/v1",
    max_hops: int = UI_MAX_HOPS,
    max_messages: int = UI_MAX_MESSAGES,
    start_bus: bool = True,
    privacy: str = "default",
    files: Any = None,
) -> dict[str, Any]:
    """Create a self-contained git-backed Hive run inside `swarm-ui/<run_id>/`."""
    attached = decode_files(files)
    described: list[dict[str, Any]] = []
    directory.mkdir(parents=True, exist_ok=True)
    if not (directory / ".git").exists():
        subprocess.run(["git", "init", "-q"], cwd=directory, check=True)
        subprocess.run(["git", "config", "user.email", "hive@waypost.local"], cwd=directory, check=True)
        subprocess.run(["git", "config", "user.name", "Waypost Hive"], cwd=directory, check=True)
        (directory / "TASK.md").write_text(task.strip() + "\n", encoding="utf-8")
        described = write_files(directory, attached) if attached else []
        subprocess.run(["git", "add", "-f", "TASK.md", *(["attachments"] if attached else [])],
                       cwd=directory, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "hive base"], cwd=directory, check=True)

    # Pinned models come from the whole pool, including providers strict
    # privacy rules out; there the router chooses.
    models = [] if privacy == "strict" else fetch_distinct_models(base_url, count=MAX_HIVE_AGENTS)
    pool: dict[str, dict[str, Any]] = {}
    for idx, name in enumerate(_EXTRA_AGENT_NAMES):
        pool[name] = {"model": models[idx] if idx < len(models) else "auto", "billing": "pool",
                      "role": _EXTRA_AGENT_ROLES[name]}

    init_hive(
        directory,
        task,
        max_hops=max_hops,
        max_messages=max_messages,
        agents=pool,
        always_debate=True,
        base_url=base_url,
        privacy=privacy,
        lead=LEAD,
    )
    store = HiveStore(directory)
    with store.locked():
        store.save_state({**store.load_state(), "attachments": described})
    deferred = _DeferredBackend()
    for name, brief in ((LEAD, LEAD_BRIEF), ("critic", CRITIC_BRIEF)):
        assign_worker(
            store,
            deferred,
            name,
            _EXTRA_AGENT_ROLES[name],
            brief,
            model=pool[name]["model"],
            wake=False,
        )
    # Mark initial brief entries as unprocessed so the bus immediately wakes both agents
    with store.locked():
        st = store.load_state()
        st["processed"] = []
        store.save_state(st)

    pid = _launch_hive_bus(store, base_url) if start_bus else None
    return {"pid": pid, "board": str(store.board_md)}


def hive_add_agent(
    directory: Path,
    *,
    name: str | None = None,
    role: str | None = None,
    model: str | None = None,
    brief: str | None = None,
    base_url: str = "http://127.0.0.1:8080/v1",
    start_bus_if_stopped: bool = True,
) -> dict[str, Any]:
    """Add a new agent tab to a Hive run (capped at `MAX_HIVE_AGENTS = 5`)."""
    store = hive_store_for(directory)
    state = store.load_state()
    roster = state.get("roster", {})
    if len(roster) >= MAX_HIVE_AGENTS:
        raise RuntimeError(f"maximum of {MAX_HIVE_AGENTS} agents reached for this Hive run")

    chosen_name = (name or "").strip().lstrip("@")
    if not chosen_name:
        for candidate in _EXTRA_AGENT_NAMES:
            if candidate not in roster:
                chosen_name = candidate
                break
        if not chosen_name:
            chosen_name = f"agent{len(roster) + 1}"
    if chosen_name in roster:
        raise RuntimeError(f"agent `@{chosen_name}` already exists in this Hive run")

    used_models = {str(i.get("model") or "") for i in roster.values()}
    chosen_model = (model or "").strip()
    if not chosen_model and state.get("privacy") != "strict":
        for m in fetch_distinct_models(base_url, count=8):
            if m not in used_models:
                chosen_model = m
                break
    if not chosen_model:
        chosen_model = str(state.get("agents", {}).get(chosen_name, {}).get("model") or "auto")

    chosen_role = (role or "").strip() or _EXTRA_AGENT_ROLES.get(
        chosen_name, "Specialist — critique peers and contribute to the board"
    )
    chosen_brief = (brief or "").strip() or (
        "You join a team already at work. Read the board, do what your role adds to the goal and post the result."
    )

    res = assign_worker(
        store,
        _DeferredBackend(),
        chosen_name,
        chosen_role,
        chosen_brief,
        model=chosen_model,
        wake=False,
    )
    # Remove the new brief ID from processed so the running bus wakes the new agent right away
    entry_id = res["entry"]["id"]
    with store.locked():
        st = store.load_state()
        st["processed"] = [x for x in st.get("processed", []) if x != entry_id]
        store.save_state(st)
    if start_bus_if_stopped and store.running_pid() is None:
        _launch_hive_bus(store, base_url)
    return {"name": chosen_name, "model": chosen_model, "role": chosen_role, "entry": res["entry"]}
