"""Local UI control plane for persistent swarm runs."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid

from .store import RunStore


RUN_ID = re.compile(r"^[0-9a-f]{32}$")


class SwarmService:
    def __init__(self, root: Path, base_url: str):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.base_url = base_url
        self._processes: dict[int, subprocess.Popen] = {}

    def directory(self, run_id: str) -> Path:
        if not RUN_ID.fullmatch(run_id):
            raise ValueError("Invalid run ID")
        directory = self.root / run_id
        if not directory.is_dir():
            raise FileNotFoundError("Swarm run not found")
        return directory

    def _launch(self, directory: Path, *, resume: bool = False,
                model: str = "auto", privacy: str = "normal", allow_python: bool = True):
        if importlib.util.find_spec("swarms") is None:
            raise RuntimeError("Swarms is not installed. Run: pip install -e '.[swarm]'")
        command = [sys.executable, "-m", "waypost.swarm"]
        if resume:
            command += ["resume", str(directory), "--acknowledge-interrupted-tools",
                        "--base-url", self.base_url]
        else:
            command += ["run", "--task-file", str(directory / "task.txt"),
                        "--run-dir", str(directory), "--base-url", self.base_url,
                        "--model", model, "--privacy", privacy]
            if not allow_python:
                command.append("--no-python")
        with (directory / "runner.log").open("a") as output:
            process = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[2],
                                       stdout=output, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True)
        self._processes[process.pid] = process
        (directory / "process.json").write_text(json.dumps({"pid": process.pid}))

    def create(self, task: str, *, model: str = "auto", privacy: str = "normal",
               allow_python: bool = True) -> str:
        if not task.strip():
            raise ValueError("Task must not be empty")
        if len(task) > 200_000:
            raise ValueError("Task is too long")
        if privacy not in {"normal", "strict"}:
            raise ValueError("Invalid privacy mode")
        if importlib.util.find_spec("swarms") is None:
            raise RuntimeError("Swarms is not installed. Run: pip install -e '.[swarm]'")
        run_id = uuid.uuid4().hex
        directory = self.root / run_id
        directory.mkdir()
        (directory / "task.txt").write_text(task)
        RunStore(directory).event("user_task", text=task)
        self._launch(directory, model=model, privacy=privacy, allow_python=allow_python)
        return run_id

    def _running(self, directory: Path) -> bool:
        path = directory / "process.json"
        if not path.exists():
            return False
        try:
            pid = json.loads(path.read_text())["pid"]
            if pid in self._processes:
                return self._processes[pid].poll() is None
            os.kill(pid, 0)
            return True
        except (ValueError, KeyError, OSError):
            return False

    def status(self, run_id: str, *, full_board: bool = False) -> dict:
        directory = self.directory(run_id)
        state_path = directory / "state.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        control = RunStore(directory).control()
        status = state.get("status", "starting")
        if status in {"starting", "running", "paused"} and not self._running(directory):
            status = "interrupted"
        board = state.get("board", [])
        return {"id": run_id, "status": status, "phase": state.get("phase"),
                "round": state.get("round"), "calls": state.get("calls", 0),
                "task": state.get("task") or (directory / "task.txt").read_text(),
                "draft": state.get("draft", ""), "error": state.get("error"),
                "paused": bool(control.get("paused")),
                "pending_messages": control.get("messages", []),
                "running": self._running(directory),
                "monitor": state.get("monitor", [])[-5:],
                "board": board if full_board else board[-60:], "board_total": len(board),
                "tasks": self._task_view(state),
                "collective": state.get("collective_last"),
                "tasks_total": len(state.get("tasks", {})),
                "tasks_done": sum(1 for t in state.get("tasks", {}).values()
                                  if t.get("status") == "done" and t.get("verified")),
                "tasks_partial": sum(1 for t in state.get("tasks", {}).values()
                                     if t.get("status") in ("partial", "blocked", "dead_end")),
                "artifacts": [str(p.relative_to(directory / "workspace")) for p in
                              sorted((directory / "workspace" / "artifacts").rglob("*")) if p.is_file()]}

    @staticmethod
    def _task_view(state: dict) -> list[dict]:
        """Who works on what: every task on the board with its status and
        the model doing its current attempt, for the UI's agent panel."""
        records = state.get("records", {})
        view = []
        for tid, task in state.get("tasks", {}).items():
            key = task.get("active_key") or f"t:{tid}:{task.get('attempts', 0)}"
            view.append({"id": tid, "goal": str(task.get("goal", ""))[:200],
                         "kind": task.get("work_kind") or task.get("kind"),
                         "status": task.get("status"), "phase": task.get("phase"),
                         "attempts": task.get("attempts", 0), "depth": task.get("depth", 0),
                         "parent": task.get("parent"), "depends_on": task.get("depends_on", []),
                         "verified": bool(task.get("verified")), "assessment": task.get("assessment"),
                         "model": (records.get(key) or {}).get("model_key")})
        return view[-60:]

    def list_runs(self) -> list[dict]:
        directories = sorted((p for p in self.root.iterdir() if p.is_dir() and RUN_ID.fullmatch(p.name)),
                             key=lambda p: p.stat().st_mtime, reverse=True)
        return [self.status(path.name) for path in directories[:30]]

    def events(self, run_id: str, offset: int = 0) -> dict:
        if offset < 0:
            raise ValueError("Invalid event offset")
        path = self.directory(run_id) / "events.jsonl"
        if not path.exists():
            return {"events": [], "next_offset": 0}
        lines = path.read_text().splitlines()
        events = []
        for line in lines[offset:offset + 100]:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if item.get("event") == "tool_started":
                item["arguments"] = {k: (v[:500] + "…" if isinstance(v, str) and len(v) > 500 else v)
                                     for k, v in item.get("arguments", {}).items()}
            if item.get("event") == "tool_finished":
                raw = str(item.get("observation", ""))
                if item.get("tool") in ("read_board_source", "read_task_result", "board_post"):
                    try:
                        result = json.loads(raw)
                    except ValueError:
                        result = None
                    if isinstance(result, dict) and not result.get("error"):
                        item["board_result"] = {k: result[k] for k in
                            ("entry_id", "task_id", "posted", "author", "target_author", "version", "status") if k in result}
                        item["board_result"]["content"] = str(result.get("content", ""))[:2000]
                item["observation"] = raw[:1500]
            if item.get("event") == "invalid_output":
                item.pop("output", None)
            events.append(item)
        return {"events": events, "next_offset": min(len(lines), offset + 100)}

    def message(self, run_id: str, text: str):
        if not text.strip():
            raise ValueError("Message must not be empty")
        directory = self.directory(run_id)
        store = RunStore(directory)
        store.update_control(message=text)
        store.event("user_message_queued", text=text)
        # An explicit interruption stays stopped while the user writes a
        # correction; the Continue control starts it again.
        if (not self._running(directory) and not store.control().get("paused")
                and self.status(run_id)["status"] != "interrupted"):
            self._launch(directory, resume=True)

    def pause(self, run_id: str):
        directory = self.directory(run_id)
        RunStore(directory).update_control(paused=True)
        RunStore(directory).event("pause_requested")

    def interrupt(self, run_id: str):
        directory = self.directory(run_id)
        RunStore(directory).update_control(paused=False, interrupt=True)
        RunStore(directory).event("interrupt_requested")

    def resume(self, run_id: str):
        directory = self.directory(run_id)
        RunStore(directory).update_control(paused=False, interrupt=False)
        RunStore(directory).event("resume_requested")
        if not self._running(directory):
            self._launch(directory, resume=True)

    # ------------------------------------------------- the app's lifetime
    def _run_dirs(self) -> list[Path]:
        return [d for d in sorted(self.root.iterdir()) if d.is_dir() and RUN_ID.fullmatch(d.name)]

    def _pid(self, directory: Path) -> int | None:
        try:
            return json.loads((directory / "process.json").read_text())["pid"]
        except (OSError, ValueError, KeyError):
            return None

    def suspend_all(self, grace_s: float = 3.0) -> list[str]:
        """The app is closing: every run at work stops with its work saved,
        to go on when the app opens again. Runs used to outlive the app and
        keep working, and waiting, with nobody there."""
        live = [d for d in self._run_dirs() if self._running(d)]
        for directory in live:
            store = RunStore(directory)
            store.update_control(interrupt=True, app_closed=True)
            store.event("app_closed")
        # The engine stops itself at its next check; one waiting on a model
        # call is ended. Its state is saved after every step.
        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline and any(self._running(d) for d in live):
            time.sleep(0.1)
        for directory in live:
            if self._running(directory) and (pid := self._pid(directory)):
                for sig, wait in ((signal.SIGTERM, 2.0), (signal.SIGKILL, 1.0)):
                    try:
                        os.killpg(pid, sig)  # launched with start_new_session
                    except OSError:
                        break
                    end = time.monotonic() + wait
                    while time.monotonic() < end and self._running(directory):
                        time.sleep(0.1)
                    if not self._running(directory):
                        break
            if (pid := self._pid(directory)) in self._processes:
                self._processes.pop(pid).poll()
        return [d.name for d in live]

    def resume_suspended(self) -> list[str]:
        """The app is open again: the runs it stopped on closing go on from
        where they were (a paused one stays paused)."""
        resumed = []
        for directory in self._run_dirs():
            store = RunStore(directory)
            if not store.control().get("app_closed") or self._running(directory):
                continue
            store.update_control(interrupt=False, app_closed=False)
            store.event("app_reopened")
            self._launch(directory, resume=True)
            resumed.append(directory.name)
        return resumed

    def delete(self, run_id: str):
        """Stop the run if it is still working, then remove it with its files."""
        directory = self.directory(run_id)
        if self._running(directory):
            pid = json.loads((directory / "process.json").read_text())["pid"]
            try:
                os.killpg(pid, signal.SIGTERM)  # launched with start_new_session
            except OSError:
                pass
            process = self._processes.pop(pid, None)
            if process is not None:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(pid, signal.SIGKILL)
        shutil.rmtree(directory)
