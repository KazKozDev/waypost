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

from .hive.ui_bridge import (
    hive_add_agent,
    hive_create_ui_run,
    hive_events,
    hive_is_apps_own,
    hive_message,
    hive_resume,
    hive_running,
    hive_status,
    hive_stop,
    hive_terminate,
    is_hive_run,
)
from .hive.attachments import decode_files
from .store import RunStore


RUN_ID = re.compile(r"^[0-9a-f]{32}$")


def _host(url: str) -> str:
    match = re.match(r"^[a-z]+://(?:www\.)?([^/?#]+)", str(url), re.I)
    return match.group(1) if match else str(url)


def _clip(text, limit: int) -> str:
    text = re.sub(r"<[^>]+>", "", str(text or "")).strip()
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def tool_view(tool: str, raw: str) -> dict:
    """What a tool returned, as a person reads it: one line, the links or a
    short preview. The raw text stays beside it; this is built from the whole
    observation, before the feed cuts it to 1500 characters."""
    try:
        data = json.loads(raw)
    except ValueError:
        return {"summary": _clip(raw, 300)}
    if not isinstance(data, dict):
        return {"summary": _clip(raw, 300)}
    if data.get("error") and tool != "fetch_url":
        return {"summary": "Error: " + _clip(data["error"], 300), "failed": True}
    view: dict = {}
    if tool == "web_search":
        results = [r for r in data.get("results") or [] if isinstance(r, dict)]
        query = data.get("query", "")
        view["summary"] = (f"{len(results)} result{'s' if len(results) != 1 else ''} for “{query}”" if results
                           else f"Nothing found for “{query}”")
        if data.get("cache_hit"):
            view["summary"] += " · from cache"
        view["links"] = [{"title": _clip(r.get("title") or r.get("url"), 140), "url": r.get("url", ""),
                          "host": _host(r.get("url", "")), "note": _clip(r.get("snippet"), 160)}
                         for r in results[:5]]
        view["failed"] = not results
    elif tool == "fetch_url":
        url = data.get("url") or data.get("requested_url") or ""
        view["links"] = [{"title": _host(url), "url": url, "host": ""}] if url else []
        if data.get("error"):
            view.update(summary=f"Page did not open: HTTP {data.get('status', '?')}", failed=True)
        elif data.get("note"):
            view["summary"] = _clip(data["note"], 200)
        else:
            total = int(data.get("total_chars") or 0)
            date = (data.get("published_at") or data.get("modified_at") or "")[:10]
            view["summary"] = f"Read the page · {total:,} characters".replace(",", " ") + (
                f" · published {date}" if date else "")
            view["preview"] = _clip(data.get("content"), 300)
    elif tool in ("read_file", "read_observation", "read_task_result", "read_board_source"):
        content = str(data.get("content", ""))
        total = int(data.get("total_chars") or len(content))
        view["summary"] = f"Read {total:,} characters".replace(",", " ")
        view["preview"] = _clip(content, 300)
    elif tool == "write_file" and data.get("written"):
        view["summary"] = "Saved " + str(data["written"])
        if data.get("note"):
            view["preview"] = _clip(data["note"], 300)
    elif tool == "list_files" and "entries" in data:
        entries = data.get("entries") or []
        view["summary"] = f"{data.get('directory', '.')} · {len(entries)} item{'s' if len(entries) != 1 else ''}"
        names = [str(e).rstrip("/").rsplit("/", 1)[-1] + ("/" if str(e).endswith("/") else "") for e in entries]
        view["preview"] = ", ".join(names[:20]) + (" …" if len(names) > 20 else "")
    elif tool in ("run_python", "run_artifact") and "exit_code" in data:
        output = str(data.get("output", "")).strip()
        if data.get("timed_out"):
            view.update(summary="Timed out", failed=True)
        elif data.get("exit_code") == 0:
            view["summary"] = "Ran successfully" + (" · tests passed" if "ARTIFACT_EXECUTION_OK" in output else "")
        else:
            view.update(summary=f"Failed · exit code {data.get('exit_code')}", failed=True)
        tail = output.replace("ARTIFACT_EXECUTION_OK", "").strip()
        view["preview"] = ("…" + tail[-400:]) if len(tail) > 400 else tail
        if data.get("hint"):
            view["preview"] = (view["preview"] + "\n" if view["preview"] else "") + _clip(data["hint"], 300)
    elif tool == "board_post" and "posted" in data:
        view["summary"] = "Shared on the board" if data.get("posted") else "Not shared on the board"
    else:
        scalars = [f"{k}: {_clip(v, 80)}" for k, v in data.items() if isinstance(v, (str, int, float, bool))]
        view["summary"] = " · ".join(scalars[:4]) or _clip(raw, 300)
    return {k: v for k, v in view.items() if v not in ("", [], None, False)}


def _end_reason(task: dict) -> str:
    """Why a task stopped without an accepted result, in a sentence: the
    board said "not accepted" for running out of time as well as for a
    checker's rejection."""
    if task.get("status") not in ("partial", "blocked", "dead_end"):
        return ""
    result = str(task.get("result") or "")
    assessment = task.get("assessment")
    if assessment == "time_limit":
        match = re.match(r"Not finished \((.*?)\)\.", result)
        reason = match.group(1) if match else "its time limit was reached"
        # Older runs blamed the model: the check only ran before a model call.
        reason = reason.replace("its time ran out while waiting for a model", "its time limit was reached")
        return reason[:1].upper() + reason[1:] + (
            "; part of the answer was found, not confirmed" if "What was found" in result else "; nothing was found")
    if assessment == "rejected":
        problems = task.get("last_problems") or result.split("Not confirmed by verification:\n", 1)[1:]
        return "The checker rejected it: " + _clip(problems[0] if problems else "", 300)
    if assessment == "verification_unavailable":
        return "No checker could be reached, so the result was not verified"
    if task.get("status") == "blocked":
        return "Every task it depended on failed"
    return _clip(result, 300)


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
               allow_python: bool = True, engine: str = "swarm", files: list | None = None) -> str:
        if not task.strip():
            raise ValueError("Task must not be empty")
        if len(task) > 200_000:
            raise ValueError("Task is too long")
        if privacy not in {"normal", "strict"}:
            raise ValueError("Invalid privacy mode")
        if files and engine != "hive":
            raise ValueError("Files can be attached only to a Hive run")
        if engine == "hive":
            decode_files(files)  # refuse bad files before a run appears
            run_id = uuid.uuid4().hex
            directory = self.root / run_id
            directory.mkdir()
            (directory / "task.txt").write_text(task)
            hive_create_ui_run(directory, task, base_url=self.base_url, privacy=privacy, files=files)
            return run_id
        if importlib.util.find_spec("swarms") is None:
            raise RuntimeError("Swarms is not installed. Run: pip install -e '.[swarm]'")
        run_id = uuid.uuid4().hex
        directory = self.root / run_id
        directory.mkdir()
        (directory / "task.txt").write_text(task)
        RunStore(directory).event("user_task", text=task)
        self._launch(directory, model=model, privacy=privacy, allow_python=allow_python)
        return run_id

    def add_agent(
        self,
        run_id: str,
        *,
        name: str | None = None,
        role: str | None = None,
        model: str | None = None,
        brief: str | None = None,
    ) -> dict:
        directory = self.directory(run_id)
        if not is_hive_run(directory):
            raise RuntimeError("Adding agent tabs is supported only for Hive runs")
        return hive_add_agent(
            directory,
            name=name,
            role=role,
            model=model,
            brief=brief,
            base_url=self.base_url,
        )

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
        if is_hive_run(directory):
            return hive_status(run_id, directory, full_board=full_board)
        state_path = directory / "state.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        control = RunStore(directory).control()
        status = state.get("status", "starting")
        if status in {"starting", "running", "paused"} and not self._running(directory):
            status = "interrupted"
        board = state.get("board", [])
        task_path = directory / "task.txt"
        return {"id": run_id, "status": status, "phase": state.get("phase"),
                "round": state.get("round"), "calls": state.get("calls", 0),
                "task": state.get("task") or (task_path.read_text() if task_path.exists() else ""),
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
                         "why": _end_reason(task),
                         "model": (records.get(key) or {}).get("model_key")})
        return view[-60:]

    def list_runs(self) -> list[dict]:
        directories = sorted(
            (
                p for p in self.root.iterdir()
                if p.is_dir() and RUN_ID.fullmatch(p.name)
                and (
                    is_hive_run(p)
                    or (p / "state.json").exists()
                    or (p / "task.txt").exists()
                )
            ),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return [self.status(path.name) for path in directories[:30]]

    def events(self, run_id: str, offset: int = 0) -> dict:
        if offset < 0:
            raise ValueError("Invalid event offset")
        directory = self.directory(run_id)
        if is_hive_run(directory):
            return hive_events(directory, offset)
        path = directory / "events.jsonl"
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
                item["view"] = tool_view(str(item.get("tool", "")), raw)
                item["observation"] = raw[:1500]
            if item.get("event") == "invalid_output":
                item.pop("output", None)
            events.append(item)
        return {"events": events, "next_offset": min(len(lines), offset + 100)}

    def message(self, run_id: str, text: str, *, files: list | None = None):
        if not text.strip():
            raise ValueError("Message must not be empty")
        directory = self.directory(run_id)
        if is_hive_run(directory):
            hive_message(directory, text, base_url=self.base_url, files=files)
            return
        if files:
            raise ValueError("Files can be attached only to a Hive run")
        store = RunStore(directory)
        store.update_control(message=text)
        store.event("user_message_queued", text=text)
        # An explicit interruption stays stopped while the user writes a
        # correction; the Continue control starts it again.
        if (not self._running(directory) and not store.control().get("paused")
                and self.status(run_id)["status"] != "interrupted"):
            self._launch(directory, resume=True)

    @staticmethod
    def _refuse_hive(directory: Path, action: str) -> None:
        if is_hive_run(directory):
            raise RuntimeError(f"A Hive run cannot be {action}: stop it, or send it a message")

    def pause(self, run_id: str):
        directory = self.directory(run_id)
        self._refuse_hive(directory, "paused")
        RunStore(directory).update_control(paused=True)
        RunStore(directory).event("pause_requested")

    def interrupt(self, run_id: str):
        directory = self.directory(run_id)
        if is_hive_run(directory):
            hive_stop(directory)
            return
        RunStore(directory).update_control(paused=False, interrupt=True)
        RunStore(directory).event("interrupt_requested")

    def resume(self, run_id: str):
        directory = self.directory(run_id)
        self._refuse_hive(directory, "resumed")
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
        hives = [d for d in self._run_dirs() if hive_is_apps_own(d) and hive_running(d)]
        for directory in hives:
            RunStore(directory).update_control(app_closed=True)
        hive_terminate(hives, grace_s)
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
        return [d.name for d in [*hives, *live]]

    def resume_suspended(self) -> list[str]:
        """The app is open again: the runs it stopped on closing go on from
        where they were (a paused one stays paused)."""
        resumed = []
        for directory in self._run_dirs():
            store = RunStore(directory)
            if not store.control().get("app_closed") or self._running(directory):
                continue
            if is_hive_run(directory):
                store.update_control(app_closed=False)
                hive_resume(directory, self.base_url)
                resumed.append(directory.name)
                continue
            store.update_control(interrupt=False, app_closed=False)
            store.event("app_reopened")
            self._launch(directory, resume=True)
            resumed.append(directory.name)
        return resumed

    def delete(self, run_id: str):
        """Stop the run if it is still working, then remove it with its files."""
        directory = self.directory(run_id)
        if is_hive_run(directory):
            hive_stop(directory)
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
