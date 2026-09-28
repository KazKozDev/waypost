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
