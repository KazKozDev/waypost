"""Tests for Hive bus routing, queues, self-recruitment, quotas, and fuses."""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from waypost.swarm.hive.bus import (
    assign_worker,
    bus_tick,
    close_discussion,
    format_status,
    init_hive,
    limit_reached,
    post_message,
)
from waypost.swarm.hive.store import HiveStore


class FakeBackend:
    name = "fake"

    def __init__(self) -> None:
        self.states: dict[str, str] = {}
        self.turns: dict[str, int] = {}
        self.replies: dict[str, str] = {}
        self.errors: dict[str, str | None] = {}
        self.quota_flags: dict[str, bool] = {}
        self.sent: list[tuple[str, str]] = []

    def state(self, name: str) -> str:
        return self.states.get(name, "idle")

    def turn(self, name: str) -> int:
        return self.turns.get(name, 0)

    def send(self, name: str, message: str, worktree: Path, model: str = "auto") -> None:
        _ = (worktree, model)
        self.sent.append((name, message))
        self.states[name] = "working"

    def take_reply(self, name: str) -> str:
        return self.replies.pop(name, "")

    def last_error(self, name: str) -> str | None:
        return self.errors.get(name)

    def quota_exhausted(self, name: str) -> bool:
        return self.quota_flags.get(name, False)

    def finish(self, name: str, reply: str = "") -> None:
        self.states[name] = "idle"
        self.turns[name] = self.turns.get(name, 0) + 1
        if reply:
            self.replies[name] = reply


class FakeQuota:
    def __init__(self, data: dict[str, dict[str, Any]]) -> None:
        self.data = data

    def quotas(self, names: list[str], busy: set[str] | None = None) -> dict[str, dict[str, Any]]:
        _ = busy
        return {
            n: self.data.get(n, {"ok": True, "reserve": False, "left": 50.0, "line": "50%"})
            for n in names
        }


def _init_repo(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=tmp_path, check=True)
    (tmp_path / "README.md").write_text("# Demo\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=tmp_path, check=True)


def test_quota_gate_and_assign(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    agents = {
        "senior_low": {"model": "auto", "billing": "quota"},
        "senior_high": {"model": "auto", "billing": "quota"},
        "worker": {"model": "auto", "billing": "pool"},
    }
    init_hive(tmp_path, "Pick caching", agents=agents)
    store = HiveStore(tmp_path)
    be = FakeBackend()
    qp = FakeQuota(
        {
            "senior_low": {"ok": True, "reserve": False, "left": 20.0, "line": "20%"},
            "senior_high": {"ok": True, "reserve": False, "left": 85.0, "line": "85%"},
        }
    )

    with pytest.raises(RuntimeError, match="senior_high"):
        assign_worker(store, be, "senior_low", "lead", "Analyze", quota_provider=qp)

    res = assign_worker(store, be, "senior_high", "lead", "Analyze", quota_provider=qp)
    assert res["delivery"] == "sent"
    assert be.state("senior_high") == "working"

    # --pin allows assigning the explicitly named senior
    res_pin = assign_worker(store, be, "senior_low", "critic", "Critique", pin=True, quota_provider=qp)
    assert res_pin["delivery"] == "sent"


def test_relay_self_recruit_queue_drain_and_auto_capture(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    agents = {
        "alpha": {"model": "auto", "billing": "pool"},
        "beta": {"model": "auto", "billing": "pool"},
        "gamma": {"model": "auto", "billing": "pool"},
    }
    init_hive(
        tmp_path,
        "Debate API",
        agents=agents,
        max_hops=4,
        max_messages=10,
        always_debate=False,
    )
    store = HiveStore(tmp_path)
    be = FakeBackend()
    qp = FakeQuota({})

    assign_worker(store, be, "alpha", "architect", "Design", quota_provider=qp)
    assign_worker(store, be, "beta", "critic", "Challenge", quota_provider=qp)

    # alpha finishes and auto-captures a reply mentioning both busy @beta and free @gamma
    be.finish("alpha", "Proposal ready; @beta please critique, @gamma please check schema")
    tick = bus_tick(store, be, quota_provider=qp)
    st = store.load_state()
    assert "gamma" in st["roster"]
    assert "M3" in st["roster"]["beta"]["queued"]
    assert be.state("gamma") == "working"
    assert tick["hops"] == 1

    # beta becomes idle -> queued M2 drains
    be.finish("beta")
    tick2 = bus_tick(store, be, quota_provider=qp)
    assert any("drained queues" in ev for ev in tick2["events"])
    assert store.load_state()["roster"]["beta"]["queued"] == []

    # post.md auto-capture with [DONE]
    gamma_wt = Path(store.load_state()["roster"]["gamma"]["worktree"])
    (gamma_wt / ".waypost_out" / "post.md").write_text("Schema looks solid [DONE]\n", encoding="utf-8")
    be.finish("gamma")
    bus_tick(store, be, quota_provider=qp)
    assert store.load_state()["roster"]["gamma"]["status"] == "done"

    summary = format_status(store, be)
    assert "Debate API" in summary
    assert "@alpha" in summary


def test_quota_exhaustion_replaces_senior(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    agents = {
        "senior_a": {"model": "auto", "billing": "quota"},
        "senior_b": {"model": "auto", "billing": "quota"},
    }
    init_hive(tmp_path, "Fix bug", agents=agents)
    store = HiveStore(tmp_path)
    be = FakeBackend()
    qp = FakeQuota(
        {
            "senior_a": {"ok": True, "reserve": False, "left": 80.0, "line": "80%"},
            "senior_b": {"ok": True, "reserve": False, "left": 40.0, "line": "40%"},
        }
    )
    assign_worker(store, be, "senior_a", "fixer", "Patch bug", quota_provider=qp)
    wt_a = Path(store.load_state()["roster"]["senior_a"]["worktree"])
    (wt_a / "fix.txt").write_text("partial work\n", encoding="utf-8")

    be.quota_flags["senior_a"] = True
    be.states["senior_a"] = "idle"
    tick = bus_tick(store, be, quota_provider=qp)
    st = store.load_state()
    assert st["roster"]["senior_a"]["status"] == "spent"
    assert st["stand_ins"]["senior_a"] == "senior_b"
    assert (Path(st["roster"]["senior_b"]["worktree"]) / "fix.txt").read_text(encoding="utf-8") == "partial work\n"
    assert any("inherited" in ev for ev in tick["events"])


def test_fuses_and_closing_done(tmp_path: Path) -> None:
    assert limit_reached(
        {"working": ["a"], "queued_any": False, "msg_count": 0, "max_messages": 10, "hops": 0, "max_hops": 5},
        minutes=15.0,
        max_minutes=15.0,
        quiet_s=0.0,
        idle_stop_s=30.0,
    ) is not None
    assert limit_reached(
        {"working": ["a"], "queued_any": False, "msg_count": 99, "max_messages": 10, "hops": 99, "max_hops": 5},
        minutes=1.0,
        max_minutes=15.0,
        quiet_s=99.0,
        idle_stop_s=30.0,
    ) is None
    assert limit_reached(
        {"working": [], "queued_any": False, "msg_count": 10, "max_messages": 10, "hops": 0, "max_hops": 5},
        minutes=1.0,
        max_minutes=15.0,
        quiet_s=0.0,
        idle_stop_s=30.0,
    ) is not None

    _init_repo(tmp_path)
    init_hive(tmp_path, "Close test", agents={"alpha": {"model": "auto", "billing": "pool"}}, max_messages=2)
    store = HiveStore(tmp_path)
    be = FakeBackend()
    assign_worker(store, be, "alpha", "lead", "Start")
    be.finish("alpha")
    close_discussion(store, "message limit reached (2)")
    bus_tick(store, be)
    assert store.load_state()["roster"]["alpha"]["closing"] == "sent"

    # Coordinator post reopens discussion and resets hops
    post_message(store, "coordinator", ["alpha"], "One more pass", backend=be)
    assert store.load_state()["closing"] is None
    assert store.load_state()["hops_since_coord"] == 0


def test_pinned_distinct_models_and_always_on_debate(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    agents = {
        "architect": {"model": "model-a", "billing": "pool"},
        "critic": {"model": "model-b", "billing": "pool"},
    }
    init_hive(
        tmp_path,
        "Debate database choice",
        agents=agents,
        always_debate=True,
        min_debate_messages=4,
    )
    store = HiveStore(tmp_path)
    be = FakeBackend()
    qp = FakeQuota({})

    assign_worker(store, be, "architect", "Architect", "Propose design", quota_provider=qp)
    assign_worker(store, be, "critic", "Critic", "Find flaws", model="model-c", quota_provider=qp)
    st = store.load_state()
    assert st["roster"]["architect"]["model"] == "model-a"
    assert st["roster"]["critic"]["model"] == "model-c"

    md = store.board_md.read_text(encoding="utf-8")
    assert "`model-a`" in md
    assert "`model-c`" in md

    # Architect tries to finish silently without @mentioning critic and with premature [DONE].
    # Because always_debate is ON and msg_count < min_debate_messages, bus downgrades to "post"
    # and routes it to critic for critique.
    be.finish("critic")
    be.finish("architect", "Use SQLite everywhere [DONE]")
    bus_tick(store, be, quota_provider=qp)
    st2 = store.load_state()
    entries = store.load_entries()
    assert entries[-1]["kind"] == "post"
    assert entries[-1]["to"] == ["critic"]
    assert st2["roster"]["architect"]["status"] != "done"
    assert be.state("critic") == "working"
