"""Hive under the app: privacy, the verifier's verdict, who blocks the
event loop, and what happens to a run when the app closes."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from waypost.swarm.hive import ui_bridge, verify, worker
from waypost.swarm.hive.store import HiveStore
from waypost.swarm.service import SwarmService
from waypost.swarm.store import RunStore

from test_server import client  # noqa: F401 - fixture


@pytest.fixture
def launched(monkeypatch):
    """Record bus launches instead of starting processes."""
    calls = []
    monkeypatch.setattr(
        ui_bridge, "_launch_hive_bus", lambda store, base_url, **_: calls.append(store.root)
    )
    return calls


@pytest.fixture
def service(tmp_path, launched, monkeypatch):
    monkeypatch.setattr(
        ui_bridge, "fetch_distinct_models", lambda *_a, **_k: ["p/one", "p/two", "p/three"]
    )
    return SwarmService(tmp_path / "swarm-ui", base_url="http://127.0.0.1:1/v1")


# --------------------------------------------------------------- privacy


def _bodies_of_one_turn(monkeypatch, store) -> list[dict]:
    bodies = []

    class Reply:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}

    def post(_url, json, **_):  # noqa: A002 - httpx's own argument name
        bodies.append(json)
        return Reply()

    monkeypatch.setattr(worker.httpx, "post", post)
    pool = worker.WorkerPool(store)
    worktree = Path(store.load_state()["roster"]["critic"]["worktree"])
    pool.send("critic", "go", worktree)
    pool.join_all()
    assert pool.last_error("critic") is None
    return bodies


def _tool_names(body: dict) -> set[str]:
    return {t["function"]["name"] for t in body["tools"]}


def test_strict_privacy_reaches_the_agents_requests(service, monkeypatch):
    run_id = service.create("секрет", privacy="strict", engine="hive")
    store = HiveStore(service.directory(run_id))

    (body,) = _bodies_of_one_turn(monkeypatch, store)
    assert body["privacy"] == "strict"
    # A search query or a fetched address would leave the machine as well.
    assert not _tool_names(body) & {"web_search", "fetch_url"}
    # Pinned models come from the whole pool; strict lets the router choose.
    service.add_agent(run_id)
    assert {i["model"] for i in store.load_state()["roster"].values()} == {"auto"}


def test_normal_privacy_keeps_search_and_pinned_models(service, monkeypatch):
    run_id = service.create("обычная задача", engine="hive")
    store = HiveStore(service.directory(run_id))
    (body,) = _bodies_of_one_turn(monkeypatch, store)
    assert body["privacy"] == "default"
    assert "web_search" in _tool_names(body)
    assert store.load_state()["roster"]["architect"]["model"] == "p/one"


# -------------------------------------------------------------- verifier


@pytest.mark.parametrize(
    "raw, approved",
    [
        ('{"ok": true, "reason": "clean"}', True),
        ('```json\n{"ok": true, "reason": "clean"}\n```', True),
        ('{"ok": false, "reason": "bug"}', False),
        ('```json\n{"ok": false, "reason": "bug"}\n```', False),
        ('{"ok": "false", "reason": "bug"}', False),
        ("This is not ok, it drops the table", False),
        ("Looks ok to me", False),
        ("[true]", False),
        ("", False),
    ],
)
def test_only_an_explicit_approval_passes(monkeypatch, raw, approved):
    seen = {}
    monkeypatch.setattr(verify, "call_waypost_chat", lambda **k: seen.update(k) or raw)
    ok, reason = verify._default_review("diff", "goal", ["dev"], "http://x/v1", privacy="strict")
    assert ok is approved
    assert reason
    assert seen["privacy"] == "strict"


# ------------------------------------------------------------ event loop


def test_hive_calls_do_not_run_on_the_event_loop(client, monkeypatch):
    """Creating a run asks this same server for its models: on the event
    loop the server waits for itself until the timeout."""
    on_loop = []

    def record(result):
        def call(*_a, **_k):
            try:
                asyncio.get_running_loop()
                on_loop.append(True)
            except RuntimeError:
                on_loop.append(False)
            return result
        return call

    swarm = client.app.state.swarm_service
    monkeypatch.setattr(swarm, "status", lambda *_a, **_k: {"id": "x"})
    for name in ("create", "add_agent", "interrupt", "delete"):
        monkeypatch.setattr(swarm, name, record("x"))
    run = "/v1/swarm/runs/" + "a" * 32
    assert client.post("/v1/swarm/runs", json={"task": "t"}).status_code == 200
    assert client.post(run + "/agents", json={}).status_code == 200
    assert client.post(run + "/interrupt").status_code == 200
    assert client.delete(run).status_code == 200
    assert on_loop == [False] * 4


# --------------------------------------------------------- app lifetime


def _fake_bus(store: HiveStore, *, stubborn: bool = False) -> subprocess.Popen:
    """A process that holds the run like the bus: removes its pid on SIGTERM."""
    code = (
        "import pathlib,signal,sys,time\n"
        "p=pathlib.Path(sys.argv[1])\n"
        + ("signal.signal(signal.SIGTERM, signal.SIG_IGN)\n" if stubborn else
           "def stop(*_):\n p.unlink(); sys.exit(0)\nsignal.signal(signal.SIGTERM, stop)\n")
        + "print('up', flush=True)\ntime.sleep(60)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code, str(store.pid_path)],
                            stdout=subprocess.PIPE, start_new_session=True)
    proc.stdout.readline()
    store.pid_path.write_text(str(proc.pid))
    return proc


@pytest.mark.parametrize("stubborn", [False, True])
def test_closing_the_app_stops_hive_and_opening_continues_it(service, launched, stubborn):
    run_id = service.create("задача", engine="hive")
    store = HiveStore(service.directory(run_id))
    state = store.load_state()
    state["roster"]["critic"]["status"] = "working"
    store.save_state(state)
    launched.clear()
    proc = _fake_bus(store, stubborn=stubborn)
    try:
        assert service.suspend_all(grace_s=0.5) == [run_id]
        proc.wait(timeout=3)
        assert store.running_pid() is None
    finally:
        proc.kill()

    assert service.resume_suspended() == [run_id]
    assert launched == [store.root]
    critic = store.load_state()["roster"]["critic"]
    # Its turn died with the old process: it must be woken again.
    assert critic["status"] == "idle" and critic["queued"]
    assert service.resume_suspended() == []


def test_closing_the_app_leaves_finished_and_external_hives_alone(service, tmp_path, launched):
    finished = service.create("готово", engine="hive")
    repo = tmp_path / "repo"
    repo.mkdir()
    external = HiveStore(repo)
    external.save_state({"goal": "g", "roster": {}})
    ui_bridge.register_hive_in_ui(service.root, repo)
    proc = _fake_bus(external)
    try:
        assert service.suspend_all(grace_s=0.2) == []
        assert proc.poll() is None  # started from a terminal: not the app's
    finally:
        proc.kill()
        proc.wait()
    assert not RunStore(service.directory(finished)).control().get("app_closed")
