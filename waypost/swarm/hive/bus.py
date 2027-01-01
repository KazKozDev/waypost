"""Core Hive Swarm bus: init, assign, @mention routing, queues, fuses, and watch."""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from .quota import (
    QuotaProvider,
    WaypostQuotaProvider,
    fetch_distinct_models,
    free_workhorse,
    is_senior,
    pick_senior,
    stand_in,
)
from .store import (
    CLOSING_MINUTES,
    DEFAULT_IDLE_STOP_S,
    DEFAULT_MAX_HOPS,
    DEFAULT_MAX_MESSAGES,
    DEFAULT_MAX_MINUTES,
    DEFAULT_WAIT_POLL_S,
    DEFAULT_WAIT_TIMEOUT_S,
    DONE_TAG_RE,
    EXIT_DONE,
    EXIT_RUNNING,
    EXIT_STOP,
    OUT_STATUSES,
    WAKE_GRACE_S,
    HiveStore,
    extract_mentions,
    normalize_recipients,
)
from .briefing import ANSWER_LINE, DONE_LINE, message_line, queued_line, start_line, write_swarm_doc
from .worker import WorkerBackend, WorkerPool
from .workspace import diff_worktree, ensure_exclude, ensure_worktree, reset_worktree


def default_agents(base_url: str | None = None) -> dict[str, dict[str, Any]]:
    """Default logical Hive agent pool, pinning each agent to its own distinct LLM."""
    roles = ("architect", "critic", "builder", "researcher")
    models = fetch_distinct_models(base_url, count=len(roles)) if base_url else []
    pool: dict[str, dict[str, Any]] = {}
    for idx, role in enumerate(roles):
        model = models[idx] if idx < len(models) else "auto"
        pool[role] = {"model": model, "billing": "pool"}
    return pool


def _reopen(state: dict[str, Any]) -> None:
    """A coordinator message reopens a closed discussion."""
    state["closing"] = None
    state["answered"] = False
    for info in state.get("roster", {}).values():
        info.pop("closing", None)


def _same_text(a: str, b: str) -> bool:
    """Models repeat a message with other punctuation or escapes."""
    return re.sub(r"\W+", "", a) == re.sub(r"\W+", "", b)


def _tell_coord(store: HiveStore, state: dict[str, Any], text: str, auto: bool = False) -> None:
    note = store.append_entry(
        state,
        sender="system",
        recipients=["coordinator"],
        text=text,
        kind="system",
        auto=auto,
    )
    state.setdefault("processed", []).append(note["id"])


def _wake_worker(
    backend: WorkerBackend,
    state: dict[str, Any],
    agent_name: str,
    message: str,
    agents: dict[str, dict[str, Any]],
    entry_id: str | None = None,
) -> str:
    """Wake an idle worker or enqueue the message if busy.

    Returns one of: `sent`, `queued`, `exited`, `blocked`.
    """
    info = state["roster"][agent_name]
    st = backend.state(agent_name)
    if st == "exited":
        info["status"] = "exited"
        return "exited"
    if st == "blocked":
        info["status"] = "blocked"
        return "blocked"
    if st == "working":
        if entry_id:
            queue = info.setdefault("queued", [])
            if entry_id not in queue:
                queue.append(entry_id)
        info["status"] = "working"
        return "queued"

    turn = backend.turn(agent_name)
    model = str(agents.get(agent_name, {}).get("model") or info.get("model") or "auto")
    backend.send(agent_name, message, Path(info["worktree"]), model=model)
    info["status"] = "working"
    info["turn"] = turn
    info["last_woke_at"] = round(time.time(), 1)
    # A new turn has posted nothing yet. Comparing the two rounded times lost
    # the reply of an agent woken in the same tick as its last message.
    info["last_posted_at"] = 0
    if entry_id and entry_id in info.get("queued", []):
        info["queued"].remove(entry_id)
    return "sent"


def init_hive(
    root: Path,
    goal: str,
    *,
    base: str = "HEAD",
    relay: bool = True,
    max_hops: int = DEFAULT_MAX_HOPS,
    max_messages: int = DEFAULT_MAX_MESSAGES,
    fixed_roster: bool = False,
    force: bool = False,
    accept: str | None = None,
    agents: dict[str, dict[str, Any]] | None = None,
    state_subdir: str = ".waypost/swarm",
    base_url: str | None = None,
    always_debate: bool = True,
    min_debate_messages: int | None = None,
    privacy: str = "default",
    lead: str | None = None,
) -> dict[str, Any]:
    """Initialize a new Hive swarm board and state in `.waypost/swarm/`."""
    store = HiveStore(root, state_subdir=state_subdir)
    if store.exists() and not force:
        raise RuntimeError(
            "hive is already initialized (.waypost/swarm/state.json). Use --force to reset"
        )
    ensure_exclude(store.root)
    res = subprocess.run(
        ["git", "rev-parse", "--verify", "-q", base],
        cwd=store.root,
        capture_output=True,
        text=True,
    )
    base_sha = res.stdout.strip()
    if not base_sha:
        raise RuntimeError(
            "repository has no base commit. Create one with `git commit --allow-empty -m base`"
        )
    pool = dict(agents) if agents else default_agents(base_url=base_url)
    with store.locked():
        for path in (
            store.board_jsonl,
            store.board_md,
            store.result_patch,
            store.log_path,
            store.status_path,
        ):
            path.unlink(missing_ok=True)
        state: dict[str, Any] = {
            "goal": goal.strip(),
            "privacy": "strict" if privacy == "strict" else "default",
            "base": base_sha,
            "relay": bool(relay),
            "always_debate": bool(always_debate),
            "min_debate_messages": min_debate_messages,
            "fixed_roster": bool(fixed_roster),
            "accept": (accept or "").strip() or None,
            "check": None,
            "verify": None,
            "stand_ins": {},
            "closing": None,
            # The agent that writes the answer for the user when the talk ends.
            # Without one, every agent reports on its own part instead.
            "lead": lead,
            "answered": False,
            "attachments": [],
            "max_hops": max(1, int(max_hops)),
            "max_messages": max(2, int(max_messages)),
            "hops_since_coord": 0,
            "msg_count": 0,
            "created_at": round(time.time(), 1),
            "available_ops": list(pool.keys()),
            "agents": pool,
            "processed": [],
            "roster": {},
        }
        store.save_state(state)
        store.render_board(state, [])
    return state


def _recruit_member(
    store: HiveStore,
    state: dict[str, Any],
    agent_name: str,
    invited_by: str,
    agents: dict[str, dict[str, Any]],
    replaces: str | None = None,
) -> Path:
    """Recruit a free agent into the roster on `@mention` or quota replacement."""
    wt = ensure_worktree(store.root, agent_name, state["base"])
    reset_worktree(wt, state["base"])
    (wt / ".waypost_out" / "post.md").unlink(missing_ok=True)
    role = agents.get(agent_name, {}).get("role") or f"Recruited specialist (by @{invited_by})"
    brief = f"@{invited_by} called you to the team. Do what they ask on the board and post the result."
    inherits: list[str] = []
    if replaces:
        old = state["roster"][replaces]
        inherits = [replaces, *old.get("inherits", [])]
        role = old["role"]
        brief = (
            f"You are taking over @{replaces}'s role after quota exhaustion. "
            "Their edits are already applied in your worktree; continue from there.\n\n"
            f"{old['brief']}"
        )
        work = diff_worktree(Path(old["worktree"]), state["base"])
        if work.strip():
            subprocess.run(
                ["git", "apply", "--whitespace=nowarn", "-"],
                cwd=wt,
                input=work,
                text=True,
                check=True,
            )
    state["roster"][agent_name] = {
        "role": role,
        "brief": brief,
        "model": str(agents.get(agent_name, {}).get("model") or "auto"),
        "status": "idle",
        "queued": [],
        "turn": None,
        "worktree": str(wt),
        "inherits": inherits,
    }
    return write_swarm_doc(agent_name, role, brief, wt)


def replace_spent(
    store: HiveStore,
    backend: WorkerBackend,
    quota_provider: QuotaProvider,
    state: dict[str, Any],
    agent_name: str,
    agents: dict[str, dict[str, Any]],
) -> str:
    """Replace an agent whose quota ran out mid-run, transferring role and diff."""
    state["roster"][agent_name].update(status="spent", queued=[])
    heir: str | None = None
    if not state.get("fixed_roster"):
        heir = pick_senior(
            agents, quota_provider, state, agent_name, live_state_fn=backend.state
        )[0] or free_workhorse(agents, state, live_state_fn=backend.state)
    if heir is None:
        text = (
            f"@{agent_name} ran out of quota with no replacement available: "
            f"role '{state['roster'][agent_name]['role']}' is unfinished"
        )
    else:
        _recruit_member(store, state, heir, agent_name, agents, replaces=agent_name)
        state.setdefault("stand_ins", {})[agent_name] = heir
        _wake_worker(
            backend,
            state,
            heir,
            f"Continue the work of @{agent_name}: their role and edits are yours now.",
            agents,
        )
        text = (
            f"@{agent_name} ran out of quota: @{heir} inherited their role and edits. "
            f"Collect @{heir}, not @{agent_name}."
        )
    _tell_coord(store, state, text, auto=True)
    return text


def assign_worker(
    store: HiveStore,
    backend: WorkerBackend,
    agent_name: str,
    role: str,
    brief: str,
    *,
    reset: bool = False,
    pin: bool = False,
    model: str | None = None,
    quota_provider: QuotaProvider | None = None,
    wake: bool = True,
) -> dict[str, Any]:
    """Assign a role and brief to an agent, write SWARM.md, and optionally wake it."""
    qprov = quota_provider or WaypostQuotaProvider()
    with store.locked():
        state = store.load_state()
        agents = state.setdefault("agents", default_agents())
        if agent_name not in agents:
            agents[agent_name] = {"model": model or "auto", "billing": "pool"}
            if agent_name not in state.setdefault("available_ops", []):
                state["available_ops"].append(agent_name)
        elif model:
            agents[agent_name]["model"] = model

        if (
            state["roster"].get(agent_name, {}).get("status") == "spent"
            and not pin
            and not qprov.quotas([agent_name]).get(agent_name, {}).get("ok", False)
        ):
            raise RuntimeError(f"@{agent_name} not assigned: quota exhausted")
        if is_senior(agents, agent_name) and agent_name not in state["roster"] and not pin:
            best, report = pick_senior(
                agents, qprov, state, agent_name, live_state_fn=backend.state
            )
            if best is None:
                raise RuntimeError(f"no senior with quota left ({report}); assign a pool worker")
            if best != agent_name:
                raise RuntimeError(
                    f"@{agent_name} not assigned: @{best} has more quota ({report}). "
                    f"Assign @{best}, or pass --pin if the user named @{agent_name}"
                )

        _reopen(state)
        wt = ensure_worktree(store.root, agent_name, state["base"])
        first_time = agent_name not in state["roster"]
        if first_time or reset:
            reset_worktree(wt, state["base"])
        (wt / ".waypost_out" / "post.md").unlink(missing_ok=True)
        state["roster"][agent_name] = {
            "role": role.strip(),
            "brief": brief.strip(),
            "model": str(agents.get(agent_name, {}).get("model") or "auto"),
            "status": "idle",
            "queued": [],
            "turn": None,
            "worktree": str(wt),
            "inherits": [],
        }
        state["hops_since_coord"] = 0
        state["msg_count"] = state.get("msg_count", 0) + 1
        entry = store.append_entry(
            state,
            sender="coordinator",
            recipients=[agent_name],
            text=f"[Role: {role.strip()}]\n{brief.strip()}",
            kind="brief",
        )
        state.setdefault("processed", []).append(entry["id"])
        swarm_file = write_swarm_doc(agent_name, role, brief, wt)
        delivery = "deferred"
        if wake:
            delivery = _wake_worker(backend, state, agent_name, start_line(role), agents, entry["id"])
        store.save_state(state)
        store.render_board(state)
    return {"entry": entry, "op": agent_name, "delivery": delivery, "file": str(swarm_file)}


def _route_entry(
    store: HiveStore,
    backend: WorkerBackend,
    quota_provider: QuotaProvider,
    state: dict[str, Any],
    entry: dict[str, Any],
) -> tuple[dict[str, str], str | None, list[str]]:
    """Route `@mentions` from one board entry with self-recruitment and fuse checks."""
    roster = state.get("roster", {})
    agents = state.get("agents", {})
    known_ops = set(agents.keys()) | set(state.get("available_ops") or [])
    sender = entry.get("from", "")
    is_coord = sender == "coordinator"
    if sender == "system" or (state.get("closing") and not is_coord):
        return {}, None, []

    explicit = list(entry.get("to") or [])
    inline = extract_mentions(entry.get("text", ""), known_ops)
    combined = list(dict.fromkeys([*explicit, *inline]))

    targets: list[str] = []
    recruited: list[str] = []
    finished = entry.get("kind") == "done"
    for raw_target in combined:
        target = stand_in(state, raw_target)
        if roster.get(target, {}).get("status") == "spent":
            continue
        # "Done, thanks @critic" is no request: two finished agents woke each
        # other until the hop limit.
        if finished and (target not in roster or roster[target].get("status") == "done"):
            continue
        if target == "all":
            targets.extend([n for n in roster if n != sender])
        elif target in roster and target != sender:
            targets.append(target)
        elif (
            target in known_ops
            and target != sender
            and not state.get("fixed_roster")
            and (is_coord or state.get("relay"))
        ):
            if is_senior(agents, target):
                best, report = pick_senior(
                    agents, quota_provider, state, target, live_state_fn=backend.state
                )
                if best is None:
                    _tell_coord(
                        store,
                        state,
                        f"@{target} not invited: no senior with quota left ({report})",
                    )
                    continue
                if best != target:
                    _tell_coord(
                        store,
                        state,
                        f"substituted @{best} for @{target}: higher remaining quota ({report})",
                    )
                    state.setdefault("stand_ins", {})[target] = best
                    target = best
            _recruit_member(store, state, target, sender, agents)
            recruited.append(target)
            targets.append(target)
    targets = list(dict.fromkeys(targets))

    # Always-on debate: if an agent posted without @mentioning a peer while
    # relay is active and the debate hasn't closed, bounce it to the next peer
    # in the roster for critique.
    if (
        not targets
        and not finished
        and not is_coord
        and state.get("relay")
        and state.get("always_debate", True)
        and not state.get("closing")
    ):
        peers = [n for n, i in roster.items() if n != sender and i.get("status") not in OUT_STATUSES]
        if peers:
            order = list(roster.keys())
            start = (order.index(sender) + 1) % len(order) if sender in order else 0
            for offset in range(len(order)):
                cand = order[(start + offset) % len(order)]
                if cand in peers and (roster[cand].get("status") != "blocked" or len(peers) == 1):
                    targets = [cand]
                    break

    delivered: dict[str, str] = {}
    blocked_reason: str | None = None
    if not targets:
        return delivered, blocked_reason, recruited

    should_wake = False
    if is_coord:
        state["hops_since_coord"] = 0
        # Every question of the user gets the full budget of messages; a used
        # up one left the agents working with their replies thrown away.
        budget = state.setdefault("message_budget", state.get("max_messages", DEFAULT_MAX_MESSAGES))
        state["max_messages"] = state.get("msg_count", 0) + budget
        should_wake = True
    elif state.get("relay"):
        if state.get("hops_since_coord", 0) >= state.get("max_hops", DEFAULT_MAX_HOPS):
            blocked_reason = (
                f"relay hop limit ({state['max_hops']}) reached — handed to coordinator"
            )
        elif state.get("msg_count", 0) >= state.get("max_messages", DEFAULT_MAX_MESSAGES):
            blocked_reason = (
                f"message limit ({state['max_messages']}) reached — handed to coordinator"
            )
        else:
            state["hops_since_coord"] = state.get("hops_since_coord", 0) + 1
            should_wake = True

    if blocked_reason:
        _tell_coord(store, state, blocked_reason)

    if should_wake:
        for target in targets:
            ping = message_line(entry["id"], sender)
            delivered[target] = _wake_worker(backend, state, target, ping, agents, entry["id"])

    return delivered, blocked_reason, recruited


def post_message(
    store: HiveStore,
    sender: str,
    to: list[str] | str,
    text: str,
    *,
    kind: str = "post",
    backend: WorkerBackend | None = None,
    quota_provider: QuotaProvider | None = None,
    route_later: bool = False,
) -> dict[str, Any]:
    """Post a message to the shared board and route `@mentions` if a backend is supplied.

    `route_later` leaves the routing to the bus process of the run."""
    recipients = normalize_recipients(to)
    sender_clean = sender.strip().lstrip("@")
    if not text.strip():
        raise RuntimeError("message text is empty")

    delivered: dict[str, str] = {}
    blocked_reason: str | None = None
    recruited: list[str] = []
    qprov = quota_provider or WaypostQuotaProvider()

    with store.locked():
        state = store.load_state()
        roster = state.get("roster", {})
        is_coord = sender_clean == "coordinator"
        if not is_coord and sender_clean not in roster:
            raise RuntimeError(
                f"sender `{sender_clean}` is not in the roster ({', '.join(roster) or 'empty'})"
            )
        final = not is_coord and roster[sender_clean].get("closing") == "sent"
        if is_coord:
            state["hops_since_coord"] = 0
            _reopen(state)
        else:
            if (
                state.get("msg_count", 0) >= state.get("max_messages", DEFAULT_MAX_MESSAGES)
                and not final
            ):
                raise RuntimeError(
                    f"message limit ({state['max_messages']}) reached; only coordinator can post"
                )
            if kind == "done" or final:
                roster[sender_clean]["status"] = "done"
                roster[sender_clean].pop("closing", None)
            elif roster[sender_clean].get("status") == "working":
                roster[sender_clean]["status"] = "idle"
            roster[sender_clean]["last_posted_at"] = round(time.time(), 1)

        state["msg_count"] = state.get("msg_count", 0) + 1
        entry = store.append_entry(
            state, sender=sender_clean, recipients=recipients, text=text, kind=kind
        )
        if not route_later:
            state.setdefault("processed", []).append(entry["id"])
        if backend is not None:
            delivered, blocked_reason, recruited = _route_entry(
                store, backend, qprov, state, entry
            )
        store.save_state(state)
        store.render_board(state)
    return {
        "entry": entry,
        "delivered": delivered,
        "blocked_reason": blocked_reason,
        "recruited": recruited,
    }


def send_wake(
    store: HiveStore,
    backend: WorkerBackend,
    agent_name: str,
    text: str | None = None,
    quota_provider: QuotaProvider | None = None,
) -> dict[str, Any]:
    """Explicitly wake an agent as coordinator, resetting the hop counter."""
    if text and text.strip():
        return post_message(
            store,
            sender="coordinator",
            to=[agent_name],
            text=text,
            kind="post",
            backend=backend,
            quota_provider=quota_provider,
        )
    with store.locked():
        state = store.load_state()
        if agent_name not in state["roster"]:
            raise RuntimeError(f"`{agent_name}` is not in the roster")
        state["hops_since_coord"] = 0
        _reopen(state)
        ping = "The user asks you to read the board and go on with your part."
        delivery = _wake_worker(
            backend, state, agent_name, ping, state.get("agents", {})
        )
        state["roster"][agent_name]["queued"] = []
        store.save_state(state)
        store.render_board(state)
    return {"op": agent_name, "delivery": delivery}


def _drain_queued(store: HiveStore, backend: WorkerBackend, state: dict[str, Any]) -> list[str]:
    """Deliver queued messages to agents that have returned to `idle`."""
    drained: list[str] = []
    if not state.get("relay"):
        return drained
    agents = state.get("agents", {})
    for name, info in state.get("roster", {}).items():
        if not info.get("queued"):
            continue
        if backend.state(name) == "idle":
            ping = queued_line(info["queued"])
            if _wake_worker(backend, state, name, ping, agents) == "sent":
                info["queued"] = []
                drained.append(name)
    return drained


def close_discussion(store: HiveStore, reason: str) -> None:
    """Close debate: mentions stop waking agents; unfinished members get one final prompt."""
    with store.locked():
        state = store.load_state()
        state["closing"] = {"reason": reason, "at": round(time.time(), 1)}
        for info in state["roster"].values():
            info["queued"] = []
            if not state.get("lead") and info.get("status") not in ("done", "blocked", *OUT_STATUSES):
                info["closing"] = "wait"
        waiting = "The answer is being written" if state.get("lead") else "Waiting for final [DONE] summaries"
        _tell_coord(
            store,
            state,
            f"Discussion closed: {reason}. {waiting}.",
            auto=True,
        )
        store.save_state(state)
        store.render_board(state)


def _ask_for_answer(
    store: HiveStore, backend: WorkerBackend, state: dict[str, Any]
) -> list[str]:
    """Have one agent write the answer for the user: the lead, or the next
    one when it cannot. Waits for turns still running, they may add to it."""
    roster, closing = state["roster"], state["closing"]
    if state.get("answered") or any(i.get("status") == "working" for i in roster.values()):
        return []
    tried = closing.get("tried", [])
    for name in dict.fromkeys([state["lead"], *roster]):
        if name not in roster or name in tried or roster[name].get("status") in OUT_STATUSES:
            continue
        if _wake_worker(backend, state, name, ANSWER_LINE, state.get("agents", {})) == "sent":
            roster[name]["closing"] = "sent"
            # The whole board is in the prompt of the answer: nothing waits.
            for info in roster.values():
                info["queued"] = []
            state["closing"] = {**closing, "tried": [*tried, name]}
            return [name]
    return []


def _ask_for_results(
    store: HiveStore, backend: WorkerBackend, state: dict[str, Any]
) -> list[str]:
    asked: list[str] = []
    agents = state.get("agents", {})
    for name, info in state["roster"].items():
        if info.get("closing") != "wait" or info.get("status") in ("blocked", *OUT_STATUSES):
            continue
        if _wake_worker(backend, state, name, DONE_LINE, agents) == "sent":
            info["closing"] = "sent"
            asked.append(name)
    return asked


def limit_reached(
    tick: dict[str, Any],
    minutes: float,
    max_minutes: float,
    quiet_s: float,
    idle_stop_s: float,
) -> str | None:
    """Check the four fuses: wall time always, others only when the hive is quiet."""
    if minutes >= max_minutes:
        return f"time limit reached ({max_minutes:g} min)"
    if tick["working"] or tick["queued_any"]:
        return None
    if tick["msg_count"] >= tick["max_messages"]:
        return f"message limit reached ({tick['max_messages']})"
    if tick["hops"] >= tick["max_hops"]:
        return f"relay hop limit reached ({tick['max_hops']})"
    if quiet_s >= idle_stop_s:
        return f"hive idle ({int(idle_stop_s)} s without activity)"
    return None


def finish_line(tick: dict[str, Any]) -> tuple[int, str]:
    """Return exit code (10/11) and reason when all remaining agents are settled."""
    if tick["unfinished"] and tick["needs_answer"] is not None:
        return EXIT_STOP, "no agent could write the final answer"
    if tick["unfinished"]:
        return (
            EXIT_STOP,
            "unfinished without [DONE]: " + ", ".join("@" + n for n in tick["unfinished"]),
        )
    how = f" (closed: {tick['closing']['reason']})" if tick["closing"] else ""
    return EXIT_DONE, "all Hive agents finished" + how


def bus_tick(
    store: HiveStore,
    backend: WorkerBackend,
    *,
    quota_provider: QuotaProvider | None = None,
    log_fn: Callable[[str], None] | None = None,
    post_settle_s: float = 0.0,
) -> dict[str, Any]:
    """Run one Hive bus tick: auto-capture, quota rotation, routing, queue drain."""
    events: list[str] = []
    qprov = quota_provider or WaypostQuotaProvider()

    def emit(msg: str) -> None:
        events.append(msg)
        if log_fn:
            log_fn(msg)

    take_tools = getattr(backend, "take_tools", None)

    def publish_captured(
        state: dict[str, Any],
        entries: list[dict[str, Any]],
        name: str,
        info: dict[str, Any],
        text: str,
        known_ops: set[str],
    ) -> bool:
        final = info.get("closing") == "sent"
        if not text:
            return False
        if state.get("msg_count", 0) >= state.get("max_messages", DEFAULT_MAX_MESSAGES) and not final:
            emit(f"@{name}'s message not posted: the message limit is reached")
            return False
        previous = next((e["text"] for e in reversed(entries) if e.get("from") == name), None)
        if previous and not final and _same_text(previous, text):
            emit(f"@{name} repeated its last message, not posted")
            return False
        roster_now = state.get("roster", {})
        min_debate = state.get("min_debate_messages")
        if min_debate is None:
            min_debate = max(4, len(roster_now) * 2) if len(roster_now) >= 2 else 0
        premature_done = (
            bool(DONE_TAG_RE.search(text))
            and not final
            and state.get("always_debate", True)
            and state.get("relay")
            and len(roster_now) >= 2
            and state.get("msg_count", 0) < min_debate
        )
        kind = "done" if (final or (DONE_TAG_RE.search(text) and not premature_done)) else "post"
        if final:
            info.pop("closing")
            if state.get("lead"):
                kind = "result"
                state["answered"] = True
        if kind in ("done", "result"):
            info["status"] = "done"
        mentions = extract_mentions(text, known_ops)
        recipients = ["coordinator"] if kind == "result" else [m for m in mentions if m != name]
        if not recipients and kind != "done" and state.get("always_debate", True) and len(roster_now) >= 2:
            peers = [p for p, pi in roster_now.items() if p != name and pi.get("status") not in OUT_STATUSES]
            if peers:
                recipients = [peers[0]]
        if not recipients:
            recipients = ["coordinator"]
        state["msg_count"] = state.get("msg_count", 0) + 1
        info["last_posted_at"] = round(time.time(), 1)
        entry = store.append_entry(
            state, sender=name, recipients=recipients, text=text, kind=kind, auto=True,
            tools=take_tools(name) if callable(take_tools) else None,
        )
        entries.append(entry)
        emit(
            f"auto-captured {entry['id']} from @{name} -> "
            f"{', '.join('@' + x for x in recipients)} [{kind}]"
        )
        return True

    with store.locked():
        state = store.load_state()
        agents = state.get("agents", {})
        known_ops = set(agents.keys()) | set(state.get("available_ops") or [])
        entries = store.load_entries()
        processed = set(state.setdefault("processed", []))
        dirty = False
        now = time.time()

        # 0. Capture ready .waypost_out/post.md files even while workers run
        for name, info in list(state.get("roster", {}).items()):
            post_file = Path(info["worktree"]) / ".waypost_out" / "post.md"
            if not post_file.exists():
                continue
            if post_settle_s > 0 and (now - post_file.stat().st_mtime) < post_settle_s:
                continue
            captured = post_file.read_text(encoding="utf-8", errors="replace").strip()
            post_file.unlink(missing_ok=True)
            if publish_captured(state, entries, name, info, captured, known_ops):
                dirty = True

        # 1. Track worker state transitions + quota replacement + auto-capture replies
        for name, info in list(state.get("roster", {}).items()):
            if info.get("status") == "spent":
                continue
            live_st = backend.state(name)
            live_turn = backend.turn(name)
            prev_st = info.get("status")
            woke_at = float(info.get("last_woke_at") or 0.0)
            posted_at = float(info.get("last_posted_at") or 0.0)
            already_posted = posted_at >= woke_at and posted_at > 0
            advanced = (
                info.get("turn") is not None
                and live_turn is not None
                and live_turn > info["turn"]
            )
            quota_fn = getattr(backend, "quota_exhausted", None)
            if (
                prev_st == "working"
                and live_st in ("idle", "blocked")
                and not already_posted
                and is_senior(agents, name)
                and callable(quota_fn)
                and quota_fn(name)
            ):
                emit(replace_spent(store, backend, qprov, state, name, agents))
                processed |= set(state["processed"])
                dirty = True
                continue

            if (
                live_st == "idle"
                and prev_st == "working"
                and not advanced
                and (now - woke_at) < WAKE_GRACE_S
            ):
                continue

            if live_st == "blocked" and prev_st != "blocked":
                info["status"] = "blocked"
                _tell_coord(store, state, f"@{name} blocked: {backend.last_error(name) or 'error'}", auto=True)
                processed |= set(state["processed"])
                emit(f"@{name}: blocked")
                dirty = True
                continue

            if live_st == "exited" and prev_st not in ("exited", "done"):
                info["status"] = "exited"
                _tell_coord(store, state, f"@{name} exited", auto=True)
                processed |= set(state["processed"])
                emit(f"@{name}: exited")
                dirty = True
                continue

            turn_done = prev_st == "working" and (live_st == "idle" or advanced)
            if not turn_done:
                continue

            info["status"] = "idle"
            info["turn"] = live_turn
            dirty = True
            model_fn = getattr(backend, "model", None)
            if callable(model_fn) and (now_on := model_fn(name)) and now_on != info.get("model"):
                info["model"] = now_on
                agents[name] = {**agents.get(name, {}), "model": now_on}
            if already_posted:
                continue

            wt = Path(info["worktree"])
            post_file = wt / ".waypost_out" / "post.md"
            captured = ""
            if post_file.exists():
                captured = post_file.read_text(encoding="utf-8", errors="replace").strip()
                post_file.unlink(missing_ok=True)
            else:
                captured = backend.take_reply(name).strip()

            if publish_captured(state, entries, name, info, captured, known_ops):
                continue
            asked_last = info.get("closing") == "sent"
            if asked_last:
                info.pop("closing")
            error = "" if captured else backend.last_error(name)
            if error:
                # Said aloud: a silent failure looked like an agent with nothing to say.
                info["status"] = "blocked"
                _tell_coord(store, state, f"@{name} could not answer: {error[:300]}", auto=True)
                processed |= set(state["processed"])
                emit(f"@{name} could not answer: {error[:200]}")
            elif not captured:
                emit(f"@{name} finished a turn without a message")
            if asked_last and not error:
                info["status"] = "done"

        # 2. Route unprocessed entries
        entries = store.load_entries()
        for entry in entries:
            if entry["id"] in processed:
                continue
            processed.add(entry["id"])
            dirty = True
            delivered, blocked_reason, recruited = _route_entry(
                store, backend, qprov, state, entry
            )
            if recruited:
                emit("self-recruited: " + ", ".join("@" + x for x in recruited))
            if delivered:
                emit(
                    f"routed {entry['id']}: "
                    + ", ".join(f"@{k}={v}" for k, v in delivered.items())
                )
            if blocked_reason:
                emit(f"relay paused: {blocked_reason}")

        # 3. Drain queues or request closing [DONE] summaries
        drained = [] if state.get("closing") else _drain_queued(store, backend, state)
        ask = _ask_for_answer if state.get("lead") else _ask_for_results
        asked = ask(store, backend, state) if state.get("closing") else []
        if asked:
            dirty = True
            what = "writing the final answer: " if state.get("lead") else "requested final [DONE]: "
            emit(what + ", ".join("@" + x for x in asked))
        if drained:
            dirty = True
            emit("drained queues: " + ", ".join("@" + x for x in drained))

        roster = state.get("roster", {})
        working = [n for n, i in roster.items() if i.get("status") == "working"]
        queued_any = any(i.get("queued") for i in roster.values())
        done_ops = [n for n, i in roster.items() if i.get("status") == "done"]
        over = ("done", "blocked", *OUT_STATUSES) if state.get("closing") else ("done", *OUT_STATUSES)
        all_done = (
            bool(done_ops)
            and all(i.get("status") in over for i in roster.values())
            and not queued_any
        )
        unfinished = [
            n
            for n, i in roster.items()
            if i.get("status") != "done" and stand_in(state, n) == n
        ]
        # None: a run without a lead has no single answer to wait for.
        needs_answer = not state.get("closing") if state.get("lead") else None
        if state.get("lead"):
            still = working or queued_any
            settled = ("done", "blocked", *OUT_STATUSES)
            # Closing: done when answered, or when nobody is left to ask.
            all_done = not still and bool(roster) and (
                bool(state.get("closing")) or all(i.get("status") in settled for i in roster.values()))
            unfinished = [] if state.get("answered") else [state["lead"]]
        state["processed"] = sorted(
            processed, key=lambda x: int(x[1:]) if x[1:].isdigit() else 0
        )
        if dirty:
            store.save_state(state)
            store.render_board(state, store.load_entries())

    return {
        "events": events,
        "working": working,
        "queued_any": queued_any,
        "all_done": all_done,
        "needs_answer": needs_answer,
        "unfinished": unfinished,
        "closing": state.get("closing"),
        "relay": bool(state.get("relay")),
        "msg_count": state.get("msg_count", 0),
        "max_messages": state.get("max_messages", DEFAULT_MAX_MESSAGES),
        "hops": state.get("hops_since_coord", 0),
        "max_hops": state.get("max_hops", DEFAULT_MAX_HOPS),
    }


def _release_if_settled(store: HiveStore) -> bool:
    """Give up the run unless a message came after the last tick.

    Under the lock the sender uses: a message is either seen here or its
    sender finds no live bus and starts one. Without it a follow-up sent at
    the last moment stayed unanswered."""
    with store.locked():
        processed = set(store.load_state().get("processed", []))
        if any(e["id"] not in processed for e in store.load_entries()):
            return False
        store.pid_path.unlink(missing_ok=True)
        return True


def run_bus(
    store: HiveStore,
    backend: WorkerBackend | None = None,
    *,
    quota_provider: QuotaProvider | None = None,
    max_minutes: float = DEFAULT_MAX_MINUTES,
    idle_stop_s: float = DEFAULT_IDLE_STOP_S,
    poll_s: float = DEFAULT_WAIT_POLL_S,
    quiet: bool = False,
    base_url: str = "http://127.0.0.1:8080/v1",
) -> int:
    """Main Hive bus loop running until completion, fuse limit, or SIGTERM/SIGINT."""
    worker_be = backend or WorkerPool(store, base_url=base_url)
    qprov = quota_provider or WaypostQuotaProvider(base_url=base_url)
    if store.running_pid() is not None:
        raise RuntimeError(f"hive bus is already running (pid {store.running_pid()})")
    store.dir.mkdir(parents=True, exist_ok=True)
    store.pid_path.write_text(str(os.getpid()), encoding="utf-8")

    stop_requested = False

    def _handle_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    prev_term = signal.signal(signal.SIGTERM, _handle_sig)
    prev_int = signal.signal(signal.SIGINT, _handle_sig)

    def log(line: str) -> None:
        ts = time.strftime("%H:%M:%S")
        msg = f"[{ts}] {line}"
        with store.log_path.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")
        if not quiet:
            print(msg, flush=True)

    started = time.time()
    quiet_since: float | None = None
    exit_code = EXIT_STOP
    reason = "stopped"
    log("hive bus started")
    try:
        while not stop_requested:
            tick = bus_tick(store, worker_be, quota_provider=qprov, log_fn=log)
            if tick["all_done"] and tick["needs_answer"]:
                close_discussion(store, "every agent is done")
                continue
            if tick["all_done"]:
                if not _release_if_settled(store):
                    continue
                exit_code, reason = finish_line(tick)
                break
            now = time.time()
            if tick["closing"]:
                if (now - tick["closing"]["at"]) >= CLOSING_MINUTES * 60.0:
                    reason = (
                        f"closing timeout ({CLOSING_MINUTES:g} min): "
                        + ", ".join("@" + n for n in tick["unfinished"])
                    )
                    break
            else:
                active = tick["events"] or tick["working"] or tick["queued_any"]
                quiet_since = None if active else (quiet_since or now)
                limit = limit_reached(
                    tick,
                    (now - started) / 60.0,
                    max_minutes,
                    now - (quiet_since or now),
                    idle_stop_s,
                )
                if limit and not tick["relay"]:
                    reason = limit
                    break
                if limit:
                    close_discussion(store, limit)
                    log(f"discussion closed: {limit}; waiting for the last messages")
            time.sleep(poll_s)
        if stop_requested:
            exit_code, reason = EXIT_STOP, "stopped manually"
    finally:
        status_doc = {
            "status": "done" if exit_code == EXIT_DONE else "stop",
            "exit_code": exit_code,
            "reason": reason,
            "finished_at": round(time.time(), 1),
        }
        store.status_path.write_text(json.dumps(status_doc, ensure_ascii=False) + "\n", encoding="utf-8")
        log(f"hive bus finished ({status_doc['status']}): {reason}")
        if store.running_pid() == os.getpid():
            store.pid_path.unlink(missing_ok=True)
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)
    return exit_code


def watch_bus(
    store: HiveStore,
    timeout: float = DEFAULT_WAIT_TIMEOUT_S,
    poll: float = DEFAULT_WAIT_POLL_S,
) -> tuple[int, str]:
    """Stream run.log and return exit code 10 (done), 11 (stop), or 13 (running)."""
    deadline = time.time() + timeout
    offset = 0
    if store.log_path.exists():
        text = store.log_path.read_text(encoding="utf-8", errors="replace")
        offset = len(text)
        tail = "\n".join(text.splitlines()[-15:])
        if tail:
            print(tail, flush=True)

    while True:
        if store.log_path.exists():
            text = store.log_path.read_text(encoding="utf-8", errors="replace")
            if len(text) > offset:
                print(text[offset:], end="", flush=True)
                offset = len(text)
        if store.running_pid() is None:
            if store.status_path.exists():
                st = json.loads(store.status_path.read_text(encoding="utf-8"))
                return int(st.get("exit_code", EXIT_STOP)), str(st.get("reason", ""))
            return EXIT_STOP, "hive bus is not running"
        if time.time() >= deadline:
            return EXIT_RUNNING, "hive is still running"
        time.sleep(poll)


def stop_bus(store: HiveStore) -> bool:
    """Stop a running Hive bus process via SIGTERM."""
    pid = store.running_pid()
    if pid is None:
        return False
    os.kill(pid, signal.SIGTERM)
    for _ in range(25):
        if store.running_pid() is None:
            return True
        time.sleep(0.2)
    return True


def format_status(store: HiveStore, backend: WorkerBackend | None = None) -> str:
    """Format a compact status summary of the Hive roster and bus."""
    state = store.load_state()
    entries = store.load_entries()
    pid = store.running_pid()
    bus_str = f"running (pid {pid})" if pid else "stopped"
    relay_str = (
        f"on (hops {state.get('hops_since_coord', 0)}/{state.get('max_hops', DEFAULT_MAX_HOPS)})"
        if state.get("relay")
        else "off (coordinator-gated)"
    )
    lines = [
        f"Hive: {state.get('goal', '')}",
        f"Bus: {bus_str} · relay: {relay_str} · messages: "
        f"{state.get('msg_count', 0)}/{state.get('max_messages', DEFAULT_MAX_MESSAGES)}",
        f"Board: {store.board_md}",
        "",
        "Roster:",
    ]
    for name, info in state.get("roster", {}).items():
        live = info.get("status", "idle")
        if backend is not None:
            live = backend.state(name)
        queued = f" · queued: {', '.join(info['queued'])}" if info.get("queued") else ""
        lines.append(f"  @{name:<15} {info.get('role', ''):<28} [{live}]{queued}")
    if entries:
        last = entries[-1]
        to_str = ", ".join(f"@{r}" for r in last.get("to", []))
        lines.append(f"\nLast entry: {last['id']} {last['from']} -> {to_str} [{last.get('kind')}]")
    return "\n".join(lines)
