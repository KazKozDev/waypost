import uuid

import pytest

from waypost.swarm.service import SwarmService
from waypost.swarm.store import RunStore


@pytest.fixture(autouse=True)
def swarms_installed(monkeypatch):
    # The plain test job runs without the optional swarm extra; these tests
    # never start the real runner.
    import importlib.util
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *args: object())


def test_ui_run_control_and_event_cursor(tmp_path, monkeypatch):
    service = SwarmService(tmp_path, "http://127.0.0.1:8081/v1")
    launched = []
    monkeypatch.setattr(service, "_launch", lambda directory, **kwargs: launched.append(kwargs))
    run_id = service.create("Make a report")
    assert len(run_id) == 32 and service.status(run_id)["status"] == "interrupted"
    assert service.events(run_id)["events"][0]["event"] == "user_task"

    service.pause(run_id)
    service.message(run_id, "Add a summary")
    assert len(launched) == 1
    assert service.status(run_id)["pending_messages"][0]["text"] == "Add a summary"
    service.resume(run_id)
    assert launched[-1]["resume"] is True
    assert not service.status(run_id)["paused"]

    first = service.events(run_id, 0)
    assert first["next_offset"] == len(first["events"])
    assert service.events(run_id, first["next_offset"])["events"] == []
    with pytest.raises(ValueError):
        service.directory("../../etc")


def test_ui_status_reads_checkpoint(tmp_path):
    service = SwarmService(tmp_path, "http://127.0.0.1:8081/v1")
    run_id = uuid.uuid4().hex
    directory = tmp_path / run_id
    store = RunStore(directory)
    (directory / "task.txt").write_text("Analyze")
    store.save({"status": "completed", "phase": "review", "round": 2,
                "calls": 7, "task": "Analyze", "draft": "Done", "monitor": []})
    artifact = directory / "workspace/artifacts/r1/writer/report.md"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("report")
    status = service.status(run_id)
    assert status["status"] == "completed" and status["calls"] == 7
    assert status["artifacts"] == ["artifacts/r1/writer/report.md"]


def test_correction_does_not_restart_interrupted_run_until_resume(tmp_path, monkeypatch):
    service = SwarmService(tmp_path, "http://127.0.0.1:8081/v1")
    launched = []
    monkeypatch.setattr(service, "_launch", lambda directory, **kwargs: launched.append(kwargs))
    run_id = service.create("Draft a report")
    directory = service.directory(run_id)
    RunStore(directory).save({"status": "interrupted", "task": "Draft a report"})
    service.message(run_id, "Include an example")
    assert len(launched) == 1
    assert service.status(run_id)["pending_messages"][0]["text"] == "Include an example"
    service.resume(run_id)
    assert launched[-1]["resume"] is True


def test_resume_launch_passes_current_router(tmp_path, monkeypatch):
    import subprocess
    service = SwarmService(tmp_path, "http://127.0.0.1:8080/v1")
    directory = tmp_path / uuid.uuid4().hex
    directory.mkdir()
    commands = []

    class Fake:
        pid = 424242

    monkeypatch.setattr(subprocess, "Popen", lambda command, **kwargs: commands.append(command) or Fake())
    service._launch(directory, resume=True)
    command = commands[0]
    assert "resume" in command
    assert command[command.index("--base-url") + 1] == "http://127.0.0.1:8080/v1"


def test_delete_removes_run_and_stops_its_process(tmp_path, monkeypatch):
    import os
    service = SwarmService(tmp_path, "http://127.0.0.1:8081/v1")
    monkeypatch.setattr(service, "_launch", lambda directory, **kwargs: None)
    run_id = service.create("Old task")
    directory = service.directory(run_id)
    (directory / "process.json").write_text('{"pid": 424242}')
    killed = []
    monkeypatch.setattr(service, "_running", lambda d: True)
    monkeypatch.setattr(os, "killpg", lambda pid, sig: killed.append(pid))
    service.delete(run_id)
    assert killed == [424242] and not directory.exists()
    assert service.list_runs() == []
    with pytest.raises(FileNotFoundError):
        service.delete(run_id)
    with pytest.raises(ValueError):
        service.delete("../../etc")


def test_runs_work_only_while_the_app_is_open(tmp_path, monkeypatch):
    """Closing the app stops every run with its work kept; opening it again
    lets them go on. Runs used to outlive the app and keep working."""
    import json
    import subprocess
    import sys

    service = SwarmService(tmp_path, "http://127.0.0.1:8081/v1")

    def run_dir(paused=False):
        run_id = uuid.uuid4().hex
        directory = tmp_path / run_id
        RunStore(directory).save({"status": "running", "task": "x"})
        (directory / "task.txt").write_text("x")
        if paused:
            RunStore(directory).update_control(paused=True)
        # A runner deaf to the stop request: it has to be ended.
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                   start_new_session=True)
        service._processes[process.pid] = process
        (directory / "process.json").write_text(json.dumps({"pid": process.pid}))
        return run_id, directory

    working, working_dir = run_dir()
    paused, paused_dir = run_dir(paused=True)
    finished = uuid.uuid4().hex
    RunStore(tmp_path / finished).save({"status": "completed", "task": "x"})
    (tmp_path / finished / "task.txt").write_text("x")

    assert sorted(service.suspend_all(grace_s=0.2)) == sorted([working, paused])
    assert not service._running(working_dir) and not service._running(paused_dir)
    assert RunStore(working_dir).control()["app_closed"] is True

    launched = []
    monkeypatch.setattr(service, "_launch", lambda directory, **kw: launched.append((directory.name, kw)))
    assert sorted(service.resume_suspended()) == sorted([working, paused])
    assert all(kw == {"resume": True} for _, kw in launched)
    assert finished not in [name for name, _ in launched]
    control = RunStore(working_dir).control()
    assert control["app_closed"] is False and control["interrupt"] is False
    assert RunStore(paused_dir).control()["paused"] is True  # a paused run stays paused
    assert service.resume_suspended() == []  # once


def test_full_board_returns_all_posts_and_latest_edits_for_selected_run(tmp_path):
    service = SwarmService(tmp_path, "http://127.0.0.1:8081/v1")
    run_id = uuid.uuid4().hex
    store = RunStore(tmp_path / run_id)
    board = [{"id": i, "kind": "fact", "text": str(i)} for i in range(1, 66)]
    store.save({"task": "Research", "board": board})
    summary = service.status(run_id)
    assert len(summary["board"]) == 60 and summary["board_total"] == 65
    assert service.status(run_id, full_board=True)["board"] == board
    board[0].update(status="confirmed", comments=[{"author": "peer", "text": "Checked"}])
    store.save({"task": "Research", "board": board})
    assert service.status(run_id, full_board=True)["board"][0] == board[0]
