"""Tests for the Hive <-> existing SwarmService (/swarm UI tab) bridge."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from waypost.swarm.hive.bus import assign_worker, init_hive, post_message
from waypost.swarm.hive.store import HiveStore
from waypost.swarm.hive.ui_bridge import register_hive_in_ui
from waypost.swarm.service import SwarmService


class _NoopBackend:
    name = "noop"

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


def _init_repo(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=tmp_path, check=True)
    (tmp_path / "README.md").write_text("# Demo\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=tmp_path, check=True)


def test_hive_run_renders_in_existing_swarm_service(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    ui_root = tmp_path / "swarm-ui"
    repo.mkdir()
    _init_repo(repo)

    init_hive(repo, "Design auth", agents={"alpha": {"model": "auto", "billing": "pool"}})
    store = HiveStore(repo)
    assign_worker(store, _NoopBackend(), "alpha", "architect", "Draft spec", wake=False)
    post_message(store, "alpha", ["coordinator"], "Initial draft ready [DONE]", kind="done")

    run_id = register_hive_in_ui(ui_root, repo)
    svc = SwarmService(ui_root, base_url="http://127.0.0.1:8080/v1")

    runs = svc.list_runs()
    assert len(runs) == 1
    assert runs[0]["id"] == run_id
    assert runs[0]["engine"] == "hive"
    assert runs[0]["status"] == "completed"
    assert runs[0]["tasks"][0]["id"] == "@alpha"
    assert runs[0]["tasks"][0]["status"] == "done"
    assert len(runs[0]["board"]) == 2
    assert runs[0]["board"][1]["entry_id"] == "M2"

    # UI composer message posts back to the Hive board as coordinator
    svc.message(run_id, "Double check token expiry")
    entries = store.load_entries()
    assert entries[-1]["from"] == "coordinator"
    assert "token expiry" in entries[-1]["text"]

    # Events feed works
    ev = svc.events(run_id, 0)
    assert len(ev["events"]) >= 2


def test_ui_hive_create_and_max_five_agents(tmp_path: Path) -> None:
    import pytest
    from waypost.swarm.hive.ui_bridge import hive_add_agent, hive_create_ui_run

    ui_root = tmp_path / "swarm-ui"
    run_dir = ui_root / ("a" * 32)
    run_dir.mkdir(parents=True)

    hive_create_ui_run(run_dir, "Debate caching design", start_bus=False)
    svc = SwarmService(ui_root, base_url="http://127.0.0.1:8080/v1")
    st = svc.status("a" * 32)
    assert st["engine"] == "hive"
    assert st["max_agents"] == 5
    assert [a["name"] for a in st["agents_detail"]] == ["architect", "critic"]

    # Add up to 5 agents
    for _ in range(3):
        hive_add_agent(run_dir, start_bus_if_stopped=False)
    st5 = svc.status("a" * 32)
    assert len(st5["agents_detail"]) == 5

    # 6th agent must be refused
    with pytest.raises(RuntimeError, match="maximum of 5"):
        hive_add_agent(run_dir, start_bus_if_stopped=False)


def test_a_hive_run_refuses_pause_and_resume(tmp_path: Path, monkeypatch) -> None:
    """Its bus has no pause, and the resume command belongs to another engine."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    init_hive(repo, "goal")
    service = SwarmService(tmp_path / "swarm-ui", "http://127.0.0.1:1")
    run_id = register_hive_in_ui(tmp_path / "swarm-ui", repo)
    monkeypatch.setattr(service, "_launch", lambda *a, **k: pytest.fail("launched"))

    for action in (service.pause, service.resume):
        with pytest.raises(RuntimeError, match="Hive"):
            action(run_id)
