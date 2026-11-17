"""Swarm v3: stigmergy (docs/swarm-stigmergy.md).

No meetings and no boss. Agents coordinate only through marks on the
board: a task is needed, claimed, done, a dead end, or waiting for its
subtasks. One agent claims a task and either does it, splits it, or marks
it a dead end. The same work is never done twice: a task whose goal was
already solved takes that result; one already claimed is waited for.
The collective only acts where there is disagreement (a quorum of
independent checks). The environment verifies code by running it. The
swarm stops by itself when the goal is done.
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
import re
import time

from .evidence import evidence_errors, file_hashes

from .models import Action

# Safety net only.
MAX_DEPTH = 3
MAX_ATTEMPTS = 3
STALE_STEPS = 3
QUORUM = 3
KINDS = ("build", "check", "research", "analyze", "write", "decide")
_PASSTHROUGH = ("RunInterrupted", "BudgetExceeded", "ReplanRequested")
TERMINAL = {"done", "partial", "blocked", "dead_end"}

AGENT_RULES = (
    "You are one agent of a swarm. There are no meetings: the board shows what is done, claimed and "
    "dead — never redo done work; reuse its results and files. For YOUR task choose exactly one:\n"
    "- kind=final: you did it. answer = the result itself, as readable text for a person (markdown is "
    "fine; never JSON), in the SAME LANGUAGE as the task — the text, the answer with its sources, the "
    "numbers, what the files do. PROVE it, never claim it: facts — cite the sources you actually opened "
    "(web_search, fetch_url), never your memory; numbers — compute them (run_python); code — run it and "
    "its tests; text — meet every requirement of the task (length, tone, points). Set work_kind to what "
    "you did (research/analyze/write/decide/build). An independent agent will check your proof.\n"
    "- kind=split: for a genuinely compound task, create 2-6 independent or dependent subtasks "
    "(id, goal, kind, depends_on naming siblings). You may split on the first attempt. Subtask kind: "
    "research = find, download or extract facts from sources; analyze = compute numbers from data; "
    "build = make a program or files that must run; write = a text; decide = a choice.\n"
    "- kind=dead_end: truly impossible here; answer = the exact reason. First obtain what is missing — "
    "search the web, open the source, install a package. Missing information you can look up is not a "
    "dead end.\n"
    "- kind=conflict: you are integrating subtask results and two of them contradict; between = "
    "their two ids, answer = what they disagree on.\n"
    "If you have subtask results, integrate them into your result instead of redoing them.\n"
    "If the board shows earlier_in_this_conversation, your task is the user's next message in that "
    "conversation: it refers to that earlier work. Open its files and change or extend them — do not "
    "start over unless asked. user_corrections_to_the_current_goal come from the user: follow them."
)

# How an independent agent checks each kind of work: outside evidence, not
# the author's word. Code is checked by running it (the environment).
VERIFY_HOW = {
    "research": "Open every cited source with fetch_url and check each important claim is actually "
                "supported there. An important claim with no source, or a source that does not say it, is "
                "a problem. If sources are missing, look the facts up yourself and report what is wrong.",
    "build": "Run the actual deliverable with run_artifact(path, tests_path if available). Check tests and all "
             "acceptance requirements; a successful unrelated Python command is not verification.",
    "check": "Check every requirement and the supporting artifacts. Report all unresolved issues.",
    "analyze": "Recompute every number independently with run_python from the task's data. Any mismatch "
               "is a problem; give the correct value.",
    "write": "Check the text against every requirement stated in the task: length (count words with "
             "run_python if a length is given), language, tone, required points, format. Each unmet "
             "requirement is a problem.",
    "decide": "Check the choice: are the options described correctly, is the reasoning sound for the "
              "stated situation, is anything important missing or factually wrong? Each is a problem.",
}
VERIFY_RULES = (
    "You are an independent checker in an agent swarm. You did not write this result. Check it with "
    "outside evidence, not with trust: USE YOUR TOOLS before any verdict — a verdict without evidence you "
    "gathered yourself is thrown away. FIRST list every requirement the task states — how many points or "
    "items, length, language, format, what must be included — and check each one separately; any unmet "
    "requirement is a problem, as is a result that is cut off or incomplete. {how}\nFinish with kind=final and answer starting with the word VERIFIED if it holds up, or "
    "with PROBLEMS: followed by one problem per line. For research, analyze and build, VERIFIED also "
    "requires checked_claims: [{{claim, evidence: [{{observation_id, excerpt}}]}}]. Copy exact excerpts "
    "from your successful observations, cover every important claim and every cited source. Research "
    "requires fetch_url; analyze requires an independent calculation; build requires run_artifact. "
    "Check publication/event dates against the requested time, distinguish current state from historical "
    "news, and report unknown or conflicting dates instead of assuming freshness."
)
# Kinds whose check is meaningless without gathered evidence.
EVIDENCE_KINDS = ("research", "analyze", "build")


def _looks_cut_off(text: str) -> bool:
    """An answer that stops mid-way: a model's internal citation markers
    leaked into it, an unclosed code block, or a last line ending on a
    comma, colon or open bracket."""
    text = text.rstrip()
    if not text:
        return True
    if "【" in text or "†" in text or text.count("```") % 2:
        return True
    return text[-1] in ",:;([{«\"'—-"


def _fingerprint(goal: str) -> str:
    # Punctuation can change the task (C++ vs C#, x > y vs x < y).
    return hashlib.sha256(" ".join(goal.casefold().split()).encode()).hexdigest()[:16]


class StigmergyMixin:
    """Mixed into SwarmEngine; uses its workers, board, memory, sandbox and
    resilience."""

    # --------------------------------------------------------------- board
    def _tasks(self) -> dict:
        return self.state.setdefault("tasks", {})

    def _goal_id(self) -> str:
        """The goal of the current turn: each follow-up is a new goal."""
        return self.state.get("goal_id", "goal")

    def _new_task(self, tid: str, goal: str, kind: str = "build", parent: str | None = None,
                  depends_on=(), depth: int = 0, fresh: bool = False) -> dict:
        tasks = self._tasks()
        deps = list(depends_on)
        # Reuse is scoped to the same turn, requirements, inputs and dependencies.
        inputs = self.store.workspace / "inputs"
        input_files = [str(p.relative_to(self.store.workspace)) for p in inputs.rglob("*") if p.is_file()]
        scope = {"goal": _fingerprint(goal), "kind": kind, "turn": self._goal_id(),
                 "revision": self.state.get("requirements_revision", 0), "parent": parent,
                 "inputs": file_hashes(self.store.workspace, input_files), "dependencies": deps}
        fp = hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()
        task = {"id": tid, "goal": goal, "kind": kind if kind in KINDS or kind == "auto" else "build",
                "parent": parent, "depends_on": deps, "depth": depth, "fp": fp, "status": "needed",
                "attempts": 0, "notes": [], "children": [], "result": "", "files": [], "verified": False}
        # Dependent work is cheap to execute again and unsafe to memoize before
        # dependency versions are known. Transient dead ends are never reused.
        twin = None if fresh or deps else next(
            (t for t in tasks.values() if t["fp"] == fp and self._reusable(t)), None)
        if twin:
            self._reuse(task, twin)
        elif not fresh and not deps:
            busy = next((t for t in tasks.values() if t["fp"] == fp and t["id"] != tid
                         and t["status"] in ("needed", "claimed", "waiting")), None)
            if busy:
                task["depends_on"].append(busy["id"])
                task["twin"] = busy["id"]
        tasks[tid] = task
        self.store.event("task_posted", task=tid, goal=goal[:300], work_kind=task["kind"], parent=parent,
                         depends_on=list(depends_on), status=task["status"])
        return task

    def _reusable(self, task):
        return (task["status"] == "done" and task.get("verified")
                and task.get("work_kind") not in ("research", "decide")
                and task.get("verified_at", 0) + 86400 > time.time()
                and task.get("artifact_hashes", {}) == file_hashes(self.store.workspace, task["files"]))

    def _reuse(self, task, twin):
        task.update(status="done", result=twin["result"], files=list(twin["files"]), verified=True,
                    reused=twin["id"], assessment="accepted", verified_at=twin["verified_at"],
                    artifact_hashes=dict(twin.get("artifact_hashes", {})), work_kind=twin.get("work_kind"))
        self.store.event("task_reused", task=task["id"], twin=twin["id"], status="done")

    def _ready_tasks(self) -> list[dict]:
        tasks = self._tasks()
        ready = []
        for t in tasks.values():
            if t["status"] != "needed":
                continue
            twin = tasks.get(t.get("twin", ""))
            if twin and twin["status"] in TERMINAL - {"done"}:
                t["depends_on"].remove(t.pop("twin"))
            if any(dep not in tasks or tasks[dep]["status"] in TERMINAL - {"done"}
                   for dep in t["depends_on"]):
                t.update(status="blocked", assessment="blocked",
                         result="Required dependency is missing or was not accepted")
                continue
            if all(tasks[dep]["status"] == "done" for dep in t["depends_on"]):
                ready.append(t)
        # Untouched work before rework: a task sent back by its checker must
        # not take the agents again while its siblings have not started.
        return sorted(ready, key=lambda t: (t["attempts"] > 0, -t["depth"]))

    def _wake_parents(self):
        """A parent waiting on its subtasks is needed again when all of them
        are finished: its agent integrates their results."""
        tasks = self._tasks()
        for t in tasks.values():
            if t["status"] == "waiting" and all(tasks[c]["status"] in TERMINAL for c in t["children"]):
                t["status"] = "needed"
                self.store.event("task_ready_to_integrate", task=t["id"])

    def _swarm_follow_up(self, messages: list[dict]):
        """The user wrote into this run. After the goal is finished that is
        the next request of the same conversation: a new goal on the same
        board, workspace and files. While the goal is still being worked on
        it is a correction every agent of the goal sees."""
        tasks = self._tasks()
        text = "\n\n".join(m["text"] for m in messages)
        goal = tasks.get(self._goal_id())
        if goal is None or goal["status"] not in TERMINAL:
            self.state.setdefault("corrections", []).append(text)
            self.state["requirements_revision"] = self.state.get("requirements_revision", 0) + 1
            for tid in self._goal_tree():
                t = tasks[tid]
                t.update(status="waiting" if t["children"] else "needed", verified=False,
                         assessment="pending", attempts=0)
                for field in ("active_key", "twin", "reused", "verify_fails", "unresolved_conflict"):
                    t.pop(field, None)
                t["notes"].append("Requirements changed; recheck the work against the user correction.")
            return
        turn = self.state["turn"] = self.state.get("turn", 1) + 1
        tid = f"goal{turn}"
        self.state.setdefault("turns", [{"goal": "goal", "request": self.state["task"]}]).append(
            {"goal": tid, "request": text})
        self.state["goal_id"] = tid
        self.state["corrections"] = []
        self.state["swarm_stale"] = 0
        self.state["round"] = self.state.get("round", 1) + 1
        self._new_task(tid, text, kind="auto", fresh=True)

    def _conversation(self) -> list[dict]:
        """Earlier requests of this run and what the swarm answered them."""
        tasks = self._tasks()
        turns = self.state.get("turns") or []
        return [{"request": t["request"][:2000], "status": tasks[t["goal"]]["status"],
                 "result": tasks[t["goal"]]["result"][:3000], "files": tasks[t["goal"]]["files"]}
                for t in turns if t["goal"] != self._goal_id() and t["goal"] in tasks]

    def _goal_tree(self) -> set[str]:
        tasks = self._tasks()
        tree, todo = set(), [self._goal_id()]
        while todo:
            tid = todo.pop()
            if tid in tasks and tid not in tree:
                tree.add(tid)
                todo += tasks[tid]["children"] + [d for d in tasks[tid]["depends_on"] if d in tasks]
        return tree

    # ---------------------------------------------------------------- step
    def _swarm_step(self):
        tasks = self._tasks()
        if not tasks:
            # What kind of work the goal is, the agent says when it finishes.
            self._new_task("goal", self.state["task"], kind="auto")
            self.state.setdefault("acceptance", [self.state["task"]])
        if not self.state.get("swarm_recovered"):
            # A claim held by a run that died is no one's claim now.
            for t in tasks.values():
                if t["status"] == "claimed":
                    t["status"] = "needed"
            self.state["swarm_recovered"] = True
        self._wake_parents()
        goal = tasks[self._goal_id()]
        if goal["status"] in TERMINAL:
            self._swarm_finish(goal)
            return
        marks_before = json.dumps({tid: t["status"] for tid, t in tasks.items()}, sort_keys=True)
        self._run_queue(goal)
        with self.budget.lock:
            marks_after = json.dumps({tid: t["status"] for tid, t in tasks.items()}, sort_keys=True)
        if marks_after == marks_before:
            stale = self.state["swarm_stale"] = self.state.get("swarm_stale", 0) + 1
            if stale >= STALE_STEPS:
                self._swarm_finish(goal, reason=f"{stale} steps without a single mark changing")
        else:
            self.state["swarm_stale"] = 0

    def _run_queue(self, goal: dict):
        """Keep every agent busy: the moment one finishes, the next ready
        task goes to it. Waiting for a whole batch left a slot idle behind
        the slowest agent, and a rejected task that came straight back took
        the slots again while its siblings never started.

        Returns when nothing is ready and nothing is running, or early (after
        the running agents finish) when the user wrote, a worker failed, or
        the goal is over — the engine loop handles those between steps."""
        slots = max(1, self.config.concurrency)
        tasks = self._tasks()
        running: dict = {}
        error: BaseException | None = None
        with ThreadPoolExecutor(max_workers=slots) as pool:
            while True:
                stop = (error is not None or goal["status"] in TERMINAL
                        or bool(self.store.control().get("messages")))
                if not stop and len(running) < slots:
                    try:
                        self.budget.check()
                    except Exception as exc:  # noqa: BLE001 - raised after the rest finish
                        error, stop = exc, True
                if not stop:
                    with self.budget.lock:
                        self._wake_parents()
                        ready = [t for t in self._ready_tasks() if t["id"] not in running]
                        for task in ready[: slots - len(running)]:
                            task["status"] = "claimed"  # no second agent takes it
                            running[task["id"]] = pool.submit(self._swarm_work, task)
                if not running:
                    break
                done, _ = wait(list(running.values()), return_when=FIRST_COMPLETED)
                for tid in [tid for tid, f in running.items() if f in done]:
                    future = running.pop(tid)
                    try:
                        future.result()
                    except Exception as exc:  # noqa: BLE001
                        if error is None:
                            error = exc
                        if tasks[tid]["status"] == "claimed":
                            tasks[tid]["status"] = "needed"
        if error is not None:
            raise error

    def _swarm_finish(self, goal: dict, reason: str = ""):
        if goal["status"] == "dead_end" and goal.get("gave_up"):
            # Honest: the swarm failed to finish; the task is not impossible.
            self.state["draft"] = (f"Not finished after {goal['attempts']} attempts. Reason: {goal['result']}\n"
                                   "Below is what was done.")
        elif goal["status"] == "dead_end":
            self.state["draft"] = "Not possible in this environment: " + goal["result"]
        else:
            self.state["draft"] = goal["result"] or self._partial_results()
        mine = [t for tid, t in self._tasks().items() if tid in self._goal_tree()]
        wrote_code = any(f.endswith(".py") for t in mine for f in t["files"])
        ran = any(t["verified"] for t in mine)
        if goal["status"] == "done" and wrote_code and not ran and self.config.allow_python:
            self.state["draft"] += "\n\n---\nNot verified by running."
        self.state["draft"] += self._package_files()
        accepted = goal["status"] == "done" and goal.get("verified") and not reason
        self.state["status"] = "completed" if accepted else "partial"
        if not accepted:
            self.state["error"] = reason or goal.get("assessment") or "Goal was not accepted"
            self.state["draft"] += "\n\n---\nPartial result: " + self.state["error"]
        self.store.event("swarm_done", goal_status=goal["status"], verified=bool(accepted))
        self.store.event("swarm_result", round=self.state["round"], text=self.state["draft"])

    def _package_files(self) -> str:
        """The product is the files, whatever the agent chose to say: list
        them and include the code. Build byproducts are not the product."""
        noise = ("__pycache__", ".dist-info", "/.", "Library/Caches", "/include/", "/bin/", "/lib/")
        tree = self._goal_tree()
        tasks = [t for tid, t in self._tasks().items() if tid in tree]
        files = sorted({f for t in tasks if t["status"] == "done" for f in t["files"] if not any(n in f for n in noise)})
        if not files and self._tasks()[self._goal_id()]["status"] != "done":
            # The goal was not finished: show what the attempts left on disk.
            files = sorted({f for key in self.state.get("records", {})
                            if key.startswith("t:") and key.split(":")[1] in tree
                            for f in self._artifacts_for(key) if not any(n in f for n in noise)})
        if not files:
            return ""
        parts = ["\n\n---\nResult files:\n" + "\n".join(f"- {f}" for f in files)]
        code = [f for f in files if f.endswith((".py", ".md", ".txt", ".json", ".toml"))][:4]
        for f in code:
            try:
                text = (self.store.workspace / f).read_text()
            except (OSError, UnicodeDecodeError):
                continue
            if len(text) <= 20000:
                lang = "python" if f.endswith(".py") else ""
                parts.append(f"\n### {f}\n```{lang}\n{text}\n```")
        return "\n".join(parts)

    def _partial_results(self) -> str:
        tree = self._goal_tree()
        done = [t for t in self._tasks().values()
                if t["status"] == "done" and t["id"] in tree and t["id"] != self._goal_id()]
        return "\n\n".join(f"## {t['id']}\n{t['result'][:4000]}" for t in done)

    # ---------------------------------------------------------------- work
    def _board_brief(self, task: dict) -> dict:
        # Other workers may publish a split while this worker builds context.
        tasks = {tid: dict(value) for tid, value in list(self._tasks().items())}
        chain, parent = [], task.get("parent")
        while parent:
            chain.append(tasks[parent]["goal"][:500])
            parent = tasks[parent].get("parent")
        brief = {
            "board": self._board_view(),
            "your_task": {"id": task["id"], "goal": task["goal"], "kind": task["kind"]},
            "goals_above": chain,
            "subtask_results": [{"id": c, "status": tasks[c]["status"], "result": tasks[c]["result"][:4000],
                                 "total_chars": len(tasks[c]["result"]),
                                 "files": tasks[c]["files"], "verified": tasks[c]["verified"]}
                                for c in task["children"]],
            "done_on_board": [{"id": t["id"], "goal": t["goal"][:200], "result": t["result"][:800],
                               "files": t["files"]}
                              for t in tasks.values() if t["status"] == "done" and t["id"] not in task["children"]][-12:],
            "dead_ends": [{"goal": t["goal"][:200], "reason": t["result"][:300]}
                          for t in tasks.values() if t["status"] == "dead_end"][-8:],
            "notes_from_previous_attempts": task["notes"][-3:],
        }
        if conversation := self._conversation():
            # A follow-up means nothing without what it follows: "make it
            # faster" is about the game written one turn ago, whose files
            # are still in the workspace.
            brief["earlier_in_this_conversation"] = conversation
        if corrections := self.state.get("corrections"):
            brief["user_corrections_to_the_current_goal"] = corrections[-5:]
        return brief

    def _swarm_work(self, task: dict):
        twin = self._tasks().get(task.get("twin") or "")
        if twin and self._reusable(twin):
            self._reuse(task, twin)
            return
        task["status"] = "claimed"
        key = task.get("active_key")
        if not key:
            task["attempts"] += 1
            revision = self.state.get("requirements_revision", 0)
            key = f"t:{task['id']}:{task['attempts']}" + (f":rev{revision}" if revision else "")
            task["active_key"] = key
        task["phase"] = "executing"
        self.store.event("task_claimed", task=task["id"], attempt=task["attempts"], work_kind=task["kind"])
        avoid = self._poor_families(f"swarm-{task.get('work_kind') or task['kind']}") + task.get("tried_families", [])
        try:
            # Whoever is near tries first; the heavy load goes to the strong:
            # a first attempt may run on a mid-size model, a retry after a
            # failure asks for a large one.
            answer = self._worker(f"swarm agent ({task['kind']})", AGENT_RULES,
                                  json.dumps(self._board_brief(task), ensure_ascii=False), key,
                                  avoid_families=avoid or None,
                                  tier_hint="M" if task["attempts"] == 1 else "L")
        except Exception as exc:  # noqa: BLE001
            if type(exc).__name__ in _PASSTHROUGH + ("ModelUnavailable",):
                # No model answered: that says nothing about the task. The
                # attempt stays open and the engine waits for models, then
                # runs the same step again — an outage must not burn the
                # task's attempts and mark it a dead end in seconds.
                task["status"] = "needed"
                raise
            task.pop("active_key", None)
            return self._attempt_failed(task, f"{type(exc).__name__}: {str(exc)[:300]}")
        record = self.state["records"].get(key, {})
        if record.get("family"):
            task.setdefault("tried_families", []).append(record["family"])
        outcome = record.get("outcome") or {"kind": "final", "answer": answer}
        if str(answer).startswith("STUCK:"):
            task.pop("active_key", None)
            return self._attempt_failed(task, answer)
        try:
            getattr(self, f"_on_{outcome['kind']}")(task, outcome, key, record)
        except Exception as exc:
            if type(exc).__name__ in _PASSTHROUGH:
                task["status"] = "needed"
            raise
        task.pop("active_key", None)

    def _attempt_failed(self, task: dict, why: str):
        task["notes"].append(f"attempt {task['attempts']} failed: {why}")
        if task["attempts"] >= MAX_ATTEMPTS:
            task["gave_up"] = True  # not impossible: not finished
            self._mark_dead(task, f"gave up after {task['attempts']} attempts: {why}")
        else:
            task["status"] = "needed"
            self.store.event("task_retry", task=task["id"], why=why[:300])

    def _mark_dead(self, task: dict, reason: str):
        task.update(status="dead_end", result=reason)
        self._post("dead_end", f"{task['goal'][:200]}: {reason[:300]}", task["id"])
        self.store.event("task_dead_end", task=task["id"], reason=reason[:400])
        self._note_kind(task, success=False)

    # ------------------------------------------------------------ outcomes
    def _on_final(self, task, outcome, key, record):
        # Preserve artifacts from earlier attempts as well as the latest one.
        prefix = f"t:{task['id']}:"
        files = sorted({f for k in list(self.state["records"]) if k.startswith(prefix)
                        for f in self._artifacts_for(k)})
        answer = str(outcome.get("answer", ""))
        kind = outcome.get("work_kind") or task["kind"]
        if kind in ("auto", None):
            kind = "build" if any(f.endswith(".py") for f in files) else "write"
        # A child cannot downgrade its assigned evidence requirements. A
        # research helper script must not turn research into a build task.
        if task["kind"] in EVIDENCE_KINDS:
            # Splitters label "download and extract the forecast" as build;
            # an agent that found facts and wrote no code did research, and
            # a build check (run the program) can never accept it. Research
            # still needs evidence, so nothing escapes checking.
            no_code = not any(f.endswith(".py") for f in files)
            if task["kind"] == "build" and outcome.get("work_kind") == "research" and no_code:
                kind = "research"
            else:
                kind = task["kind"]
        elif kind == "write" and any(f.endswith(".py") for f in files):
            kind = "build"
        task.update(result=answer, files=files, work_kind=kind, phase="verifying")
        self.budget.checkpoint()
        problems = []
        if _looks_cut_off(answer):
            problems = ["The answer is cut off or contains internal citation markers"]
        # JSON is a valid deliverable if explicitly requested; never ban it globally.
        if task.get("unresolved_conflict"):
            problems.append("Conflicting results have no evidence-backed majority")
        if not problems:
            check = self._verify(task, kind, answer, files)
            if check is None:
                task.update(status="partial", verified=False, assessment="verification_unavailable")
                self.store.event("verification_unavailable", task=task["id"])
                return
            ok, problems = check
        else:
            ok = False
        if not ok:
            task["verify_fails"] = task.get("verify_fails", 0) + 1
            self.store.event("verify_failed", task=task["id"], work_kind=kind, problems=problems[:8])
            if task["attempts"] < MAX_ATTEMPTS:
                task["notes"].append("Fix the independent review findings:\n- " + "\n- ".join(problems[:8]))
                task["status"] = "needed"
                return
            task.update(status="partial", verified=False, assessment="rejected",
                        result=answer + "\n\nNot confirmed by verification:\n" + "\n".join(problems))
            self._note_kind(task, success=False)
            return
        task.update(status="done", verified=True, assessment="accepted", verified_at=time.time(),
                    artifact_hashes=file_hashes(self.store.workspace, files), phase="finished")
        self.store.event("mark_done", task=task["id"], verified=True, files=files, work_kind=kind)
        self._post("fact", f"{task['id']} accepted: {answer[:200]}", task["id"])
        self._note_kind(task, success=True)

    def _verify(self, task: dict, kind: str, answer: str, files: list[str]):
        context = json.dumps({"task": task["goal"], "goals_above": self._board_brief(task)["goals_above"],
                              "requirements": self.state.get("corrections", []),
                              "subtask_results": self._board_brief(task)["subtask_results"],
                              "result_to_check": answer, "files": files}, ensure_ascii=False)
        retry_note = ""
        for round_no in (1, 2):
            revision = self.state.get("requirements_revision", 0)
            key = f"v:{task['id']}:{task['attempts']}" + (f":rev{revision}" if revision else "")
            key += "" if round_no == 1 else "#2"
            instruction = VERIFY_RULES.format(how=VERIFY_HOW.get(kind, VERIFY_HOW["check"])) + retry_note
            try:
                verdict = self._worker("independent checker", instruction, context, key, read_only=True,
                                       avoid_families=task.get("tried_families") or None,
                                       max_failures=1, tier_hint="M")
            except Exception as exc:
                if type(exc).__name__ in _PASSTHROUGH:
                    raise
                self.store.event("verify_unavailable", task=task["id"], error=str(exc)[:200])
                return None
            text = str(verdict).strip()
            record = self.state["records"].get(key, {})
            if text.startswith("STUCK:"):
                # The checker got stuck, which says nothing about the work:
                # it is not a rejection. Another checker tries; if that one
                # gets stuck too, verification is unavailable.
                self.store.event("checker_stuck", task=task["id"], round=round_no, reason=text[:300])
                if round_no == 2:
                    self.store.event("verify_unavailable", task=task["id"], error=text[:200])
                    return None
                retry_note = ("\nA previous checker got stuck repeating steps that brought nothing new. "
                              "Gather the evidence you need directly and finish with a verdict.")
                continue
            if not re.match(r"^VERIFIED(?:\s|:|$)", text, re.I):
                body = text.split(":", 1)[1] if text.upper().startswith("PROBLEMS:") else text
                problems = [line.strip(" -•\t") for line in body.splitlines() if line.strip()]
                if problems:
                    return False, problems
                # PROBLEMS with none named is a checker that failed to finish,
                # not a finding about the work: it must not send good work
                # back for rework. Another checker tries, as for a stuck one.
                self.store.event("checker_no_verdict", task=task["id"], round=round_no)
                if round_no == 2:
                    self.store.event("verify_unavailable", task=task["id"], error="no verdict")
                    return None
                retry_note = ("\nA previous checker gave no verdict. Finish with VERIFIED, or PROBLEMS: "
                              "followed by each concrete problem on its own line.")
                continue
            checked_kind = (record.get("outcome") or {}).get("work_kind")
            required_kind = kind if kind in EVIDENCE_KINDS else checked_kind or kind
            errors = evidence_errors(record, required_kind, answer, self.store.workspace, files) if required_kind in EVIDENCE_KINDS else []
            if errors:
                self.store.event("verdict_without_evidence", task=task["id"], round=round_no, problems=errors)
                if round_no == 2:
                    return False, errors
                retry_note = "\nPrevious acceptance lacked valid evidence. Gather it and supply checked_claims."
                continue
            task["verification_record"] = key
            self.store.event("verified", task=task["id"], work_kind=kind)
            return True, []
        return None

    def _on_dead_end(self, task, outcome, key, record):
        """One ant's alarm does not stop the colony: a dead end is only a
        suspicion until a second agent, on another model, confirms it. A
        live run gave up a snake game because pygame was not installed —
        which pip fixes in seconds."""
        reason = str(outcome.get("answer", ""))
        if task.get("suspected_dead"):
            self._mark_dead(task, reason)
            return
        task["suspected_dead"] = reason
        task["notes"].append(f"Another agent reported this impossible: {reason} — Check it yourself before "
                             "agreeing: install missing packages with pip, try another way. Confirm dead_end "
                             "only if it truly cannot be done here; otherwise do the task.")
        task["status"] = "needed"
        self.store.event("dead_end_suspected", task=task["id"], reason=reason[:400])

    def _on_split(self, task, outcome, key, record):
        # Validate the whole proposed graph before touching the shared board.
        try:
            action = Action.model_validate(outcome)
        except ValueError as exc:
            return self._attempt_failed(task, f"Invalid split: {exc}")
        if task["depth"] >= MAX_DEPTH:
            return self._attempt_failed(task, f"Depth {MAX_DEPTH} reached; finish this task without splitting")
        if task["children"]:
            return self._attempt_failed(task, "Already split: integrate or repair existing subtasks")
        tasks = self._tasks()
        ids = {spec.id: f"{task['id']}.{spec.id}" for spec in action.subtasks}
        with self.budget.lock:
            if self.config.max_tasks is not None and len(tasks) + len(ids) > self.config.max_tasks:
                return self._attempt_failed(task, "Task count budget would be exceeded")
            if any(tid in tasks for tid in ids.values()):
                return self._attempt_failed(task, "Subtask ID already exists")
            for spec in action.subtasks:
                self._new_task(ids[spec.id], spec.goal, spec.kind, parent=task["id"],
                               depends_on=[ids[d] for d in spec.depends_on], depth=task["depth"] + 1)
            task["children"] = list(ids.values())
            task["status"] = "waiting"
            self.budget.checkpoint()
        self.store.event("task_split", task=task["id"], children=task["children"])

    def _on_conflict(self, task, outcome, key, record):
        tasks = self._tasks()
        a, b = (outcome.get("between") or [None, None])[:2]
        if a == b or any(tid not in task["children"] for tid in (a, b)):
            return self._attempt_failed(task, "Conflict must name two different direct subtasks")
        brief = {"question": outcome.get("answer", ""), a: tasks[a]["result"], b: tasks[b]["result"],
                 "files": {a: tasks[a]["files"], b: tasks[b]["files"]}}
        heard, votes = [], []
        for n in range(QUORUM):
            vote_key = f"q:{task['id']}:{task['attempts']}:{n + 1}"
            try:
                self._worker("conflict checker", "Independently investigate this conflict using tools. "
                             "Finish with kind=final, winner equal to one task ID (or null if unresolved), "
                             "answer explaining why, and checked_claims with observation_id and exact excerpt. "
                             "Do not choose without evidence.", json.dumps(brief, ensure_ascii=False),
                             vote_key, read_only=True, avoid_families=heard or None, max_failures=1)
            except Exception as exc:
                if type(exc).__name__ in _PASSTHROUGH:
                    raise
                continue
            vote_record = self.state["records"].get(vote_key, {})
            family = vote_record.get("family")
            vote = vote_record.get("outcome", {})
            winner = vote.get("winner")
            if not family or family in heard or winner not in (a, b):
                continue
            heard.append(family)
            kind = tasks[winner].get("work_kind") or tasks[winner]["kind"]
            if not evidence_errors(vote_record, kind, tasks[winner]["result"],
                                   self.store.workspace, tasks[winner]["files"]):
                votes.append(winner)
        winner = next((tid for tid in (a, b) if votes.count(tid) >= 2), None)
        self.store.event("quorum", task=task["id"], between=[a, b], votes=votes, winner=winner)
        if winner is None:
            task["unresolved_conflict"] = True
            return self._attempt_failed(task, "No evidence-backed majority; keep both alternatives unresolved")
        # A minority finding is evidence to retain, not an impossible task.
        task.pop("unresolved_conflict", None)
        task.setdefault("resolutions", []).append({"between": [a, b], "winner": winner})
        task["notes"].append(f"Evidence-backed majority supports {winner}; explain the disagreement when integrating.")
        task["status"] = "needed"

    # --------------------------------------------------------------- memory
    def _note_kind(self, task: dict, success: bool):
        """Response thresholds: a family's record per kind of work is what
        makes it asked first (or last) for that kind next time."""
        family = (task.get("tried_families") or [None])[-1]
        if family:
            stats = self.state.setdefault("kind_stats", {}).setdefault(f"swarm-{task.get('work_kind') or task['kind']}", {})
            entry = stats.setdefault(family, {"ok": 0, "fail": 0})
            entry["ok" if success else "fail"] += 1
            used = self.state.setdefault("families_used", {}).setdefault(f"swarm-{task.get('work_kind') or task['kind']}", [])
            if family not in used:
                used.append(family)
