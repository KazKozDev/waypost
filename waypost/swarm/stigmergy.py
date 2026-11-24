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

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import time
from datetime import datetime

from . import claims
from . import registry as reg
from . import spec as specs
from .evidence import (NumberNotInSpan, board_attachment, cited_urls, evidence_errors, file_hashes, observations, quoted_source_claims,
                       research_findings)

from .llm import Answer, TaskTimeLimit
from .roles import ROLES, agent_hints, checker_hints
from .models import Action

# Safety net only.
# A split's subtasks may split once more, no deeper: a live run's third
# level re-created all five sources its siblings were already researching.
MAX_DEPTH = 2
MAX_ATTEMPTS = 3
STALE_STEPS = 3
QUORUM = 3
KINDS = ("build", "check", "research", "analyze", "write", "decide")
_PASSTHROUGH = ("RunInterrupted", "BudgetExceeded", "ReplanRequested")
# A task's own clock, as a share of the run when task_seconds is not set.
TASK_SHARE = 0.3
# Time kept back at the end of a run for the answer to be put together from
# what is ready: at least this, as a share of the run, within the bounds.
SYNTHESIS_RESERVE_S = 180.0
SYNTHESIS_SHARE = (0.15, 0.25)
SYNTHESIS_RESERVE_CALLS = 12
# The last stretch of the run: whoever is still working writes up what it has,
# in one call. The summary that kept working to the end used 64 of 200 calls
# looking for a way online and the run ended with no answer at all.
FINISH_FLOOR_S = 90.0      # at most 5 % of the run
FINISH_FLOOR_CALLS = 4     # at most 2 % of the calls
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
    "build = make a program or files that must run; write = a text; decide = a choice. Never create a "
    "subtask that repeats the work of a sibling_task or of another task on the board, and never one that "
    "only checks or verifies another: an independent checker verifies every result.\n"
    "- kind=dead_end: truly impossible here; answer = the exact reason. First obtain what is missing — "
    "search the web, open the source, install a package. Missing information you can look up is not a "
    "dead end.\n"
    "- kind=conflict: you are integrating subtask results and two of them contradict; between = "
    "their two ids, answer = what they disagree on.\n"
    "If you have subtask results, integrate them into your result instead of redoing them.\n"
    "If dependency_results or subtask_results are partial, unverified or missing, integrate what there is: "
    "mark what is unconfirmed as such and name what is missing — never redo them and never wait for them.\n"
    "If the board shows earlier_in_this_conversation, your task is the user's next message in that "
    "conversation: it refers to that earlier work. Open its files and change or extend them — do not "
    "start over unless asked. user_corrections_to_the_current_goal come from the user: follow them."
)

# How an independent agent checks each kind of work: outside evidence, not
# the author's word. Code is checked by running it (the environment).
VERIFY_HOW = {
    "research": "Inspect every cited source: read its saved passage with read_board_source when available, "
                "or open it with fetch_url for more context. Check each important claim is actually "
                "supported there. An important claim with no source, or a source that does not say it, is "
                "a problem. For each disputed claim write one PROBLEMS line in this format: "
                "exact words from the answer | obs-ID of the cited page you opened | exact source "
                "excerpt | what needs correcting. For an omitted requirement, use MISSING followed by "
                "the exact requirement from the task in the first field, and look up the missing evidence. "
                "If the result cites no URL, report that omission.",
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
    "requires checked_claims: [{{claim, evidence: [{{span_ids}}]}}] for web pages (the system copies the "
    "spans' text; each number in a claim must stand in them), or [{{observation_id, excerpt}}] with an exact "
    "excerpt of run output. Cover every important claim and every cited source. Research "
    "requires an opened source or its saved passage; analyze requires an independent calculation; build requires run_artifact. "
    "Check publication/event dates against the requested time, distinguish current state from historical "
    "news, and report unknown or conflicting dates instead of assuming freshness."
)
WRAP_RULES = ("Your work on this task has to stop now: {why}. Write up what you found: the facts with "
              "their sources and dates, in the task's language, marking what you could not confirm and "
              "saying what is still missing. Finish now with kind=final; do not start anything new.")
CORRECTION_NOTE = ("The user changed the requirements (see user_corrections_to_the_current_goal). Your "
                   "earlier steps, sources and draft are above: keep what still holds, change what the "
                   "correction asks for, and finish again with the complete result.")
REPAIR_NOTE = ("An independent checker rejected your result for the problems listed here. Your earlier "
               "steps, sources and findings are above: keep what holds and fix only these problems — open "
               "the missing source, add the exact quote, correct the number — then finish again with the "
               "complete corrected result.")
# The board as one agent's brief shows it.
BRIEF_BOARD_SHOWN = 12
BRIEF_BOARD_TEXT = 300
# Kinds whose check is meaningless without gathered evidence.
EVIDENCE_KINDS = ("research", "analyze", "build")


def _role_kind(task: dict) -> str:
    """The role a task's agent plays. An "auto" task (the root, as a rule)
    is whatever its first attempt turned out to be: a retry of a build is
    a build, and so is the verdict on it."""
    if task["kind"] in ROLES:
        return task["kind"]
    return task.get("work_kind") or task["kind"]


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


def _message_time(message: dict) -> float:
    """When the user wrote a message (the control queue stamps it)."""
    try:
        return datetime.fromisoformat(message["time"]).timestamp()
    except (KeyError, TypeError, ValueError):
        return float("inf")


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
                  depends_on=(), depth: int = 0, fresh: bool = False, requested_by: str | None = None) -> dict:
        tasks = self._tasks()
        deps = list(depends_on)
        # Reuse is scoped to the same turn, requirements, inputs and dependencies.
        inputs = self.store.workspace / "inputs"
        input_files = [str(p.relative_to(self.store.workspace)) for p in inputs.rglob("*") if p.is_file()]
        # The parent stays in: a subtask's goal is read against the goals
        # above it — "find the current price" under Bitcoin and under
        # Ethereum are different facts with the same words.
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
            # The same work already under way is waited for. The wait is not a
            # dependency: a task that depends on others combines their
            # results (no web, no split, no claim on the source time), and
            # a duplicate of a source is a source.
            # Never a twin whose wait leads back to this task's own goals
            # above: they wait for this task, and it would wait for them.
            above = self._ancestors(parent)
            busy = next((t for t in tasks.values() if t["fp"] == fp and t["id"] != tid
                         and t["status"] in ("needed", "claimed", "waiting")
                         and not self._waits_on(t["id"]) & above), None)
            if busy:
                task["twin"] = busy["id"]
        tasks[tid] = task
        self.store.event("task_posted", task=tid, goal=goal[:300], work_kind=task["kind"], parent=parent,
                         depends_on=list(depends_on), status=task["status"], requested_by=requested_by)
        return task

    def _ancestors(self, tid: str | None) -> set[str]:
        tasks, above = self._tasks(), set()
        while tid and tid in tasks and tid not in above:
            above.add(tid)
            tid = tasks[tid].get("parent")
        return above

    def _waits_on(self, tid: str) -> set[str]:
        """The task and every task it is waiting for, directly or not."""
        tasks, seen, todo = self._tasks(), set(), [tid]
        while todo:
            tid = todo.pop()
            if tid in seen or tid not in tasks:
                continue
            seen.add(tid)
            t = tasks[tid]
            todo += [t["twin"]] if t.get("twin") else []
            todo += t["depends_on"]
            if t["status"] == "waiting":
                todo += t["children"] + t.get("questions", [])
        return seen

    def _reusable(self, task):
        # Research is reused too: the fingerprint holds it to the same parent,
        # turn and requirements, so the facts are this request's, not a day old.
        # A choice is not: it answers the situation it was made in.
        return (task["status"] == "done" and task.get("verified")
                and task.get("work_kind") != "decide"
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
                t.pop("twin")
            elif twin and twin["status"] not in TERMINAL:
                continue  # the same work is under way: wait for it
            deps = t["depends_on"]
            # A partial dependency is an input with gaps, not a wall: the
            # final summary waited on five sources, one stalled, and the run
            # ended with nothing where four were there to report.
            if any(dep not in tasks for dep in deps) or (
                    deps and all(tasks[dep]["status"] in ("dead_end", "blocked") for dep in deps)):
                t.update(status="blocked", assessment="blocked",
                         result="Required dependency is missing or was not accepted")
                continue
            if all(tasks[dep]["status"] in TERMINAL for dep in deps):
                ready.append(t)
        # Untouched work before rework: a task sent back by its checker must
        # not take the agents again while its siblings have not started.
        return sorted(ready, key=lambda t: (t["attempts"] > 0, -t["depth"]))

    def _ask_peer(self, owner, key, arguments):
        question = str(arguments.get("question") or "").strip()
        kind = arguments.get("kind", "research")
        if not question or len(question) > 4000 or kind not in KINDS:
            raise ValueError("Supply a focused question and valid work kind")
        with self.budget.lock, self._board_lock:
            tasks = self._tasks()
            board = self.state.setdefault("board", [])
            parent_entry = int(arguments["entry_id"]) if "entry_id" in arguments else None
            if parent_entry is not None and not any(e["id"] == parent_entry for e in board):
                raise ValueError("Unknown board entry")
            # A helper can direct more work without creating a chain of
            # helpers waiting for one another on a single available slot.
            if owner.get("question_entry"):
                owner = tasks[self._goal_id()]
            for tid in owner.get("questions", []):
                if (tasks[tid].get("reply_to") == parent_entry and
                        _fingerprint(tasks[tid]["goal"]) == _fingerprint(question)):
                    return {"task_id": tid, "entry_id": tasks[tid]["question_entry"]}
            if parent_entry:
                for post in board:
                    if (post.get("reply_to") == parent_entry and post.get("goal_id") == self._goal_id()
                            and post.get("revision") == self.state.get("requirements_revision", 0)
                            and post["kind"] == "question" and _fingerprint(post["text"]) == _fingerprint(question)):
                        return {"task_id": post["task_id"], "entry_id": post["id"]}
            if self.config.max_tasks is not None and len(tasks) >= self.config.max_tasks:
                raise ValueError("Task count budget reached")
            number = len(board) + 1
            tid = f"{owner['id']}.peer~{number}"
            peer = self._new_task(tid, question, kind, parent=owner["id"], depth=owner["depth"] + 1,
                                  fresh=True, requested_by=key)
            board.append({"id": number, "kind": "question", "author": key, "text": question,
                          "round": self.state.get("round", 1), "task_id": tid, "status": "needed",
                          "goal_id": self._goal_id(), "revision": self.state.get("requirements_revision", 0),
                          "reply_to": parent_entry, "role": kind, "reason": str(arguments.get("reason", ""))[:2000]})
            owner.setdefault("questions", []).append(tid)
            peer["question_entry"] = number
            peer["reply_to"] = parent_entry
            self.budget.checkpoint()
        self._queue_changed.set()
        return {"task_id": tid, "entry_id": number}

    def _propose_finish(self, key, args):
        answer = str(args.get("answer") or "").strip()
        coverage = str(args.get("coverage") or "").strip()
        kind = args.get("work_kind")
        if not answer or not coverage or kind not in KINDS:
            raise ValueError("Supply the whole answer, requirements covered and work_kind")
        with self.budget.lock, self._board_lock:
            board = self.state.setdefault("board", [])
            goal = self._goal_id()
            revision = self.state.get("requirements_revision", 0)
            entries = args.get("entry_ids", [])
            if not isinstance(entries, list) or any(type(i) is not int or not 1 <= i <= len(board) for i in entries):
                raise ValueError("entry_ids must refer to existing board entries")
            links = sorted(set(entries))
            for entry in board:
                if (entry["kind"] == "proposal" and entry["goal_id"] == goal and entry["revision"] == revision
                        and entry["text"] == answer and entry["coverage"] == coverage
                        and entry["work_kind"] == kind and entry.get("entry_ids", []) == links):
                    return entry["id"]
            entry = {"id": len(board) + 1, "kind": "proposal", "author": key, "text": answer,
                     "goal_id": goal, "revision": revision, "work_kind": kind, "coverage": coverage, "entry_ids": links,
                     "round": self.state.get("round", 1), "status": "proposed"}
            board.append(entry)
            self.budget.checkpoint()
            self.store.event("finish_proposed", author=key, entry_id=entry["id"], coverage=coverage)
            return entry["id"]

    def _pending_proposal(self):
        with self._board_lock:
            return next((e for e in self.state.get("board", []) if e["kind"] == "proposal"
                         and e["goal_id"] == self._goal_id() and e["status"] == "proposed"
                         and e["revision"] == self.state.get("requirements_revision", 0)), None)

    def _sync_questions(self):
        with self._board_lock:
            for post in self.state.get("board", []):
                if post["kind"] == "question":
                    peer = self._tasks()[post["task_id"]]
                    post["status"] = peer["status"]
                    if peer["attempts"]:
                        post["responder"] = peer.get("active_key") or peer.get("last_worker")
                    post["answer"] = peer["result"][:4000] if peer["status"] in TERMINAL else ""
                    post["verified"] = peer["verified"]

    def _wake_parents(self):
        """A parent waiting on its subtasks is needed again when all of them
        are finished: its agent integrates their results."""
        tasks = self._tasks()
        for t in tasks.values():
            if t["status"] == "waiting" and all(tasks[c]["status"] in TERMINAL for c in t["children"] + t.get("questions", [])):
                if t.get("cells_goal"):
                    self._finish_cell_goal(t)
                    continue
                t["status"] = "needed"
                self.store.event("task_ready_to_integrate", task=t["id"])

    def _swarm_follow_up(self, messages: list[dict]):
        """The user wrote into this run. A message written after the goal was
        finished is the next request of the same conversation: a new goal on
        the same board, workspace and files. One written while the goal was
        still being worked on is a correction every agent of the goal sees —
        also when the goal happened to finish before the engine read it: what
        the user meant is decided by when they wrote, not by when the engine
        looked (a correction sent during the last check became a new request
        and the answer it corrected was never delivered)."""
        tasks = self._tasks()
        text = "\n\n".join(m["text"] for m in messages)
        goal = tasks.get(self._goal_id())
        # The goal of the previous step was finished and delivered; the run
        # goes on with what the user wrote.
        self.state["status"] = "running"
        self.state.pop("error", None)
        finished = (goal or {}).get("finished_at")
        written_while_working = finished is not None and any(_message_time(m) < finished for m in messages)
        if goal is None or goal["status"] not in TERMINAL or written_while_working:
            self._swarm_correct(text)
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

    def _swarm_correct(self, text: str):
        """The requirements of the current goal changed. Work that an
        independent check already accepted is kept: it stays on the board,
        marked as accepted under the earlier requirements, and whoever
        integrates it sees the correction and can ask for more. The goal
        itself and everything not accepted is reopened — continuing from
        its last attempt's steps and sources, not from an empty history
        (a change of language used to repeat every search)."""
        tasks = self._tasks()
        records = self.state.get("records", {})
        previous_revision = self.state.get("requirements_revision", 0)
        self.state.setdefault("corrections", []).append(text)
        self.state["requirements_revision"] = previous_revision + 1
        for post in self.state.get("board", []):
            if post["kind"] == "proposal" and post.get("goal_id") == self._goal_id() and post["status"] == "proposed":
                post["status"] = "superseded"
        reopened, kept = [], []
        for tid in self._goal_tree():
            t = tasks[tid]
            if tid != self._goal_id() and t["status"] == "done" and t.get("verified"):
                t.setdefault("accepted_revision", previous_revision)
                kept.append(tid)
                continue
            last = t.get("active_key") or t.get("last_worker")
            t.update(status="waiting" if t["children"] else "needed", verified=False,
                     assessment="pending", attempts=0)
            for field in ("active_key", "twin", "reused", "verify_fails", "unresolved_conflict",
                          "repair_from", "last_problems", "finished_at", "gave_up", "free_attempts"):
                t.pop(field, None)
            if last in records:
                t["repair_from"] = last
                t["repair_note"] = CORRECTION_NOTE
            t["notes"].append("Requirements changed; recheck the work against the user correction.")
            reopened.append(tid)
        self.store.event("requirements_changed", revision=self.state["requirements_revision"],
                         reopened=sorted(reopened), kept=sorted(kept))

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
                todo += tasks[tid]["children"] + tasks[tid].get("questions", []) + [d for d in tasks[tid]["depends_on"] if d in tasks]
        return tree

    # ---------------------------------------------------------------- step
    def _swarm_step(self):
        tasks = self._tasks()
        if not tasks:
            # What kind of work the goal is, the agent says when it finishes.
            self._new_task("goal", self.state["task"], kind="auto")
            self.state.setdefault("acceptance", [self.state["task"]])
            self._plan_cells(tasks["goal"])
        if not self.state.get("swarm_recovered"):
            # A claim held by a run that died is no one's claim now.
            for t in tasks.values():
                if t["status"] == "claimed":
                    t["status"] = "needed"
                if t.get("twin") in t["depends_on"]:
                    # Saved before the wait for a twin was kept apart.
                    t["depends_on"].remove(t["twin"])
            self.state["swarm_recovered"] = True
        self._wake_parents()
        goal = tasks[self._goal_id()]
        if goal["status"] in TERMINAL - {"done"} and self._pending_proposal():
            goal["status"] = "waiting" if any(tasks[t]["status"] not in TERMINAL
                                              for t in goal["children"] + goal.get("questions", [])) else "needed"
        if goal["status"] in TERMINAL:
            self._swarm_finish(goal)
            return
        marks_before = json.dumps({tid: t["status"] for tid, t in tasks.items()}, sort_keys=True)
        self._run_queue(goal)
        with self._board_lock:
            marks_after = json.dumps({tid: t["status"] for tid, t in tasks.items()}, sort_keys=True)
        if goal["status"] in TERMINAL:
            # Delivered now, before any message is read: a follow-up must not
            # replace a goal whose answer nobody got.
            self.state["swarm_stale"] = 0
            self._swarm_finish(goal)
            return
        if marks_after == marks_before:
            stale = self.state["swarm_stale"] = self.state.get("swarm_stale", 0) + 1
            if stale >= STALE_STEPS:
                self._swarm_finish(goal, reason=f"{stale} steps without a single mark changing")
        else:
            self.state["swarm_stale"] = 0

    # ---------------------------------------------------------- cells
    def _plan_cells(self, goal: dict):
        """A request for values of a known indicator from known publishers
        is decomposed by code (spec.py): one subtask per publisher with the
        cells it can serve, one that combines them. What no publisher
        publishes is INFEASIBLE before anyone starts. Anything else is left
        to the goal's agent, as before."""
        from .models import PublisherCheck

        parsed = specs.parse(self.state["task"])
        if parsed is None:
            return
        known = {p: specs.publisher_name(p, "en") for p in reg.PUBLISHERS}
        try:
            check, _ = self._structured_answer(
                "cell-planner",
                "List the organisations this request names as sources of data that are NOT in KNOWN. "
                "Copy each name exactly as the request writes it. Empty list if there are none.",
                json.dumps({"request": self.state["task"], "known": known}, ensure_ascii=False), PublisherCheck, max_failures=1)
            others = [n for n in check.other_publishers
                      if n.strip() and n.lower() in self.state["task"].lower()]
        except Exception as exc:  # noqa: BLE001 - the registry's names stand on their own
            if type(exc).__name__ in _PASSTHROUGH:
                raise
            others = []
            self.store.event("cell_planner_unavailable", error=f"{type(exc).__name__}: {exc}"[:300])
        if others:
            # A source the registry cannot judge: the cell path would drop it.
            self.store.event("cell_path_declined", reason="unknown publishers", publishers=others[:8])
            return
        year = datetime.now().year
        cells = specs.cells(parsed, year)
        self.state["spec"] = parsed
        self.state["cells"] = cells
        lang = parsed["language"]
        children = []
        for publisher in parsed["publishers"]:
            group = [c for c in cells if c["publisher"] == publisher and c["state"] == "QUEUED"]
            if not group:
                continue
            tid = f"goal.{publisher}"
            task = self._new_task(tid, specs.subtask_goal(publisher, group, lang), kind="research",
                                  parent=goal["id"], depth=1, fresh=True)
            task["cells"] = [c["id"] for c in group]
            children.append(tid)
        if children:
            self._admit_cells([self._tasks()[c] for c in children])
            # No combining agent: when the publishers' tasks are finished the
            # code renders the answer from the journal (cells.render).
            goal["children"] = children
            goal["status"] = "waiting"
            goal["cells_goal"] = True
        self.store.event("cells_planned", cells=len(cells), all=cells,
                         queued=sum(c["state"] == "QUEUED" for c in cells),
                         infeasible=[c["id"] for c in cells if c["state"] == "INFEASIBLE"],
                         substitutes=[c["id"] for c in cells if c.get("substitute_for")])
        if children:
            self.store.event("task_split", task=goal["id"], children=children, by="code")

    def _run_queue(self, goal: dict):
        """Keep every agent busy: the moment one finishes, the next ready
        task goes to it. Waiting for a whole batch left a slot idle behind
        the slowest agent, and a rejected task that came straight back took
        the slots again while its siblings never started.

        Returns when nothing is ready and nothing is running, or early (after
        the running agents finish) when the user wrote, a worker failed, or
        the goal is over — the engine loop handles those between steps."""
        tasks = self._tasks()
        running: dict = {}
        error: BaseException | None = None
        workers = max(self.config.concurrency,
                      self.config.max_concurrency if self.config.adaptive_concurrency else 1)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while True:
                self._queue_changed.clear()
                slots = self._slots()
                stop = (error is not None or goal["status"] in TERMINAL
                        or bool(self.store.control().get("messages")))
                if not stop and len(running) < slots:
                    try:
                        self.budget.check()
                    except Exception as exc:  # noqa: BLE001 - raised after the rest finish
                        error, stop = exc, True
                if not stop:
                    with self._board_lock:
                        self._wake_parents()
                        ready = [t for t in self._ready_tasks() if t["id"] not in running]
                        if self._in_synthesis_window():
                            # The rest of the run is for the answer: work not
                            # started yet is reported as not done, and the
                            # tasks waiting on it integrate what there is.
                            for task in [t for t in ready if self._is_source_work(t)]:
                                self._time_up(task, "the run's remaining time is kept for the final answer")
                            self._wake_parents()
                            ready = [t for t in self._ready_tasks() if t["id"] not in running]
                        for task in ready[: slots - len(running)]:
                            task["status"] = "claimed"  # no second agent takes it
                            running[task["id"]] = pool.submit(self._swarm_work, task)
                            running[task["id"]].add_done_callback(lambda _: self._queue_changed.set())
                with self._board_lock:
                    self._sync_questions()
                if not running:
                    break
                if not any(f.done() for f in running.values()):
                    self._queue_changed.wait()
                for tid in [tid for tid, f in running.items() if f.done()]:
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
        if goal["status"] == "done":
            for entry in self.state.get("board", []):
                if entry["kind"] == "proposal" and entry.get("goal_id") == goal["id"] and entry["status"] == "proposed":
                    entry["status"] = "superseded"
        if goal["status"] == "dead_end" and goal.get("gave_up"):
            # Honest: the swarm failed to finish; the task is not impossible.
            self.state["draft"] = (f"Not finished after {goal['attempts']} attempts. Reason: {goal['result']}\n"
                                   "Below is what was done.")
        elif goal["status"] == "dead_end":
            self.state["draft"] = "Not possible in this environment: " + goal["result"]
        else:
            self.state["draft"] = goal["result"] or self._partial_results()
        unrun = self._unrun_code()
        if goal["status"] == "done" and unrun and self.config.allow_python:
            # Accepted is not the same as run: a choice or a text can be
            # accepted with the program it came with never executed.
            self.state["draft"] += "\n\n---\nNot verified by running: " + ", ".join(unrun)
        if infeasible := specs.infeasible_report(self.state.get("cells") or [],
                                                 (self.state.get("spec") or {}).get("language", "en")):
            self.state["draft"] += "\n\n---\n" + infeasible
        self.state["draft"] += self._package_files()
        accepted = goal["status"] == "done" and goal.get("verified") and not reason
        self.state["status"] = "completed" if accepted else "partial"
        if not accepted:
            self.state["error"] = reason or goal.get("assessment") or "Goal was not accepted"
            self.state["draft"] += "\n\n---\nPartial result: " + self.state["error"]
        self.store.event("swarm_done", goal_status=goal["status"], verified=bool(accepted))
        self.store.event("swarm_result", round=self.state["round"], text=self.state["draft"])

    def _unrun_code(self) -> list[str]:
        """Delivered Python files that no agent or checker of this goal ran
        successfully (run_artifact) in their current form."""
        tree = self._goal_tree()
        tasks = [t for tid, t in self._tasks().items() if tid in tree]
        code = sorted({f for t in tasks if t["status"] == "done" for f in t["files"] if f.endswith(".py")})
        if not code:
            return []
        ran: set[str] = set()
        for key, record in self.state.get("records", {}).items():
            parts = key.split(":")
            if len(parts) < 2 or parts[0] not in ("t", "v") or parts[1] not in tree:
                continue
            for tool, data in observations(record).values():
                hashes = data.get("artifact_hashes") or {}
                if (tool == "run_artifact" and data.get("exit_code") == 0 and not data.get("timed_out")
                        and hashes and file_hashes(self.store.workspace, list(hashes)) == hashes):
                    ran.update(hashes)
        return [f for f in code if f not in ran]

    @staticmethod
    def _check_kind(assigned: str, claimed: str | None, files: list[str]) -> str:
        """How a result is checked — one rule for a task's own finish and for
        a whole-goal proposal. A task assigned work that needs evidence keeps
        that check (facts found under a build label are research). Otherwise
        the label the author gave decides; delivered code that is the result
        itself (a text or an unlabeled answer) is checked by running it. A
        choice or a check that came with a helper program stays a choice or a
        check; if that program never ran, the answer says so."""
        code = any(f.endswith(".py") for f in files)
        if assigned in EVIDENCE_KINDS:
            return "research" if assigned == "build" and claimed == "research" and not code else assigned
        label = claimed if claimed in KINDS else assigned
        if label in EVIDENCE_KINDS:
            return label
        if code and label in ("auto", "write", None):
            return "build"
        return "write" if label in ("auto", None) else label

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

    def _final_found(self) -> str:
        """What the goal, or its combining subtask, wrote up when time ran
        out: the answer, ahead of the list of every source's findings."""
        tasks = self._tasks()
        goal = tasks.get(self._goal_id(), {})
        for t in [goal] + [tasks[c] for c in goal.get("children", []) if c in tasks]:
            if (t is goal or t["depends_on"]) and (t.get("found") or "").strip():
                return t["found"].strip()
        return ""

    def _partial_results(self) -> str:
        tree = self._goal_tree()
        found = [t for t in self._tasks().values()
                 if t["status"] in ("done", "partial") and t["result"].strip()
                 and t["id"] in tree and t["id"] != self._goal_id()]
        return "\n\n".join(f"## {t['id']}" + ("" if t["verified"] else " (unverified)")
                             + f"\n{t['result'][:4000]}" for t in found)

    # ---------------------------------------------------------------- work
    def _board_brief(self, task: dict) -> dict:
        # Other workers may publish a split while this worker builds context.
        tasks = {tid: dict(value) for tid, value in list(self._tasks().items())}
        chain, parent = [], task.get("parent")
        while parent:
            chain.append(tasks[parent]["goal"][:500])
            parent = tasks[parent].get("parent")
        # An agent gets its own task and what it builds on; the rest of the
        # board in brief, with read_task_result for anything in full. The
        # whole board in every prompt was what made prompts grow with the run.
        brief = {
            "board": [{**e, "text": e["text"][:BRIEF_BOARD_TEXT]}
                      for e in self._board_view()[-BRIEF_BOARD_SHOWN:]],
            "your_task": {"id": task["id"], "goal": task["goal"], "kind": task["kind"]},
            "goals_above": chain,
            "sibling_tasks": [{"id": s, "goal": tasks[s]["goal"][:150], "status": tasks[s]["status"]}
                              for s in (tasks[task["parent"]]["children"] if task.get("parent") in tasks else [])
                              if s != task["id"] and s in tasks],
            "subtask_results": [{"id": c, "status": tasks[c]["status"], "result": tasks[c]["result"][:4000],
                                 "total_chars": len(tasks[c]["result"]),
                                 "files": tasks[c]["files"], "verified": tasks[c]["verified"],
                                 **self._before_correction(tasks[c])}
                                for c in task["children"]],
            "dependency_results": [{"id": d, "status": tasks[d]["status"], "verified": tasks[d]["verified"],
                                    "result": tasks[d]["result"][:3000], "total_chars": len(tasks[d]["result"]),
                                    "files": tasks[d]["files"], **self._before_correction(tasks[d])}
                                   for d in task["depends_on"] if d in tasks],
            "done_on_board": [{"id": t["id"], "goal": t["goal"][:150], "result": t["result"][:300],
                               "files": t["files"]}
                              for t in tasks.values() if t["status"] == "done" and t["id"] not in task["children"]
                              and t["id"] not in task["depends_on"]][-8:],
            "dead_ends": [{"goal": t["goal"][:150], "reason": t["result"][:200]}
                          for t in tasks.values() if t["status"] == "dead_end"][-5:],
            "notes_from_previous_attempts": task["notes"][-3:],
        }
        if self.config.board:
            brief.update(self._shared_goal(task))
        if task.get("question_entry"):
            with self._board_lock:
                post = self.state["board"][task["question_entry"] - 1]
                brief["assignment"] = {k: post[k] for k in ("id", "author", "text", "reason", "reply_to")
                                       if k in post}
                if post.get("reply_to"):
                    origin = self.state["board"][post["reply_to"] - 1]
                    brief["assignment"]["original"] = origin["text"][:2000]
        if task.get("questions"):
            brief["peer_questions"] = [{"id": c, "question": tasks[c]["goal"], "status": tasks[c]["status"],
                                        "answer": tasks[c]["result"][:4000], "verified": tasks[c]["verified"]}
                                       for c in task["questions"]]
        if task.get("last_problems") or task.get("questions"):
            with self._board_lock:
                brief["your_claims"] = [{"entry_id": e["id"], "claim": e["text"], "status": e["status"]}
                                        for e in self.state.get("board", []) if e.get("task_id") == task["id"]
                                        and e["kind"] == "fact" and e.get("revision") == self.state.get("requirements_revision", 0)]
        if (task.get("last_problems") or task.get("questions")) and task.get("result"):
            brief["previous_answer_to_correct"] = task["result"][:8000]
        if task["id"] == self._goal_id() and not task["children"] and task["attempts"] <= 1:
            # Said to the goal only: as a general rule, every subtask that
            # named a source split again into the five sources.
            brief["how_to_start"] = ("If this task names several independent sources, items or parts, it is "
                                     "compound: split it now, one subtask per part, plus one subtask depending "
                                     "on them that combines their results — the parts run in parallel.")
        if conversation := self._conversation():
            # A follow-up means nothing without what it follows: "make it
            # faster" is about the game written one turn ago, whose files
            # are still in the workspace.
            brief["earlier_in_this_conversation"] = conversation
        if corrections := self.state.get("corrections"):
            brief["user_corrections_to_the_current_goal"] = corrections[-5:]
        return brief

    def _before_correction(self, task: dict) -> dict:
        """Marks a result accepted before the user's latest correction: it
        holds against the earlier requirements; check it against the new."""
        accepted = task.get("accepted_revision")
        if accepted is None or accepted >= self.state.get("requirements_revision", 0):
            return {}
        return {"accepted_under_earlier_requirements": True}

    def _shared_goal(self, task):
        with self._board_lock:
            tasks = self._tasks()
            tree = self._goal_tree()
            goal = tasks.get(self._goal_id(), task)
            return {"user_goal": goal["goal"], "corrections": self.state.get("corrections", [])[-5:],
                    **({"inbox": list(task["inbox"])} if task.get("inbox") else {}),
                    "active_tasks": [{"id": t["id"], "role": t["kind"], "goal": t["goal"][:180],
                                      "status": t["status"], "phase": t.get("phase"), "agent": t.get("active_key")}
                                     for t in list(tasks.values())
                                     if t["id"] in tree and t["status"] not in TERMINAL]}

    def _swarm_work(self, task: dict):
        with self._board_lock:
            twin = self._tasks().get(task.pop("twin", None) or "")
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
                note = task.pop("repair_note", None)
                if repair_from := task.pop("repair_from", None):
                    self._seed_repair(key, repair_from, task.get("last_problems", []), note)
            task["phase"] = "executing"
            task["last_worker"] = key
            task["work_started"] = time.time()
            task.setdefault("first_started", task["work_started"])
        self.store.event("task_claimed", task=task["id"], attempt=task["attempts"], work_kind=task["kind"],
                         needs=agent_hints(_role_kind(task), task["attempts"]))
        try:
            self._swarm_attempt(task, key)
        except TaskTimeLimit as exc:
            self._time_up(task, str(exc))
        finally:
            with self._board_lock:
                started = task.pop("work_started", None)
                if started:
                    task["work_seconds"] = task.get("work_seconds", 0.0) + time.time() - started
                if task["id"] == self._goal_id() and task["status"] in TERMINAL:
                    # What the user writes before this moment corrects this goal.
                    task.setdefault("finished_at", time.time())

    def _swarm_attempt(self, task: dict, key: str):
        if self._consider_finish(task):
            return
        if task.get("cells"):
            # A publisher's cells: no agent loop. The code finds and fetches
            # the documents; a model only picks token ids (cells.py).
            self._extract_cells(task, key)
            self._finish_cells(task, key)
            return
        with self._board_lock:
            avoid = self._poor_families(f"swarm-{task.get('work_kind') or task['kind']}") + task.get("tried_families", [])
        try:
            # The role sets what the model must be (roles.py); the router
            # picks one among the living. A first attempt may run on a
            # mid-size model, a retry after a failure asks for a large one.
            answer = self._worker(f"swarm agent ({task['kind']})", AGENT_RULES,
                                  json.dumps(self._board_brief(task), ensure_ascii=False), key,
                                  avoid_families=avoid or None,
                                  hints=agent_hints(_role_kind(task), task["attempts"]))
        except TaskTimeLimit:
            raise
        except Exception as exc:  # noqa: BLE001
            if type(exc).__name__ in _PASSTHROUGH + ("ModelUnavailable",):
                # No model answered: that says nothing about the task. The
                # attempt stays open and the engine waits for models, then
                # runs the same step again — an outage must not burn the
                # task's attempts and mark it a dead end in seconds.
                with self._board_lock:
                    task["status"] = "needed"
                raise
            with self._board_lock:
                task.pop("active_key", None)
                return self._attempt_failed(task, f"{type(exc).__name__}: {str(exc)[:300]}")
        with self._board_lock:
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
                with self._board_lock:
                    task["status"] = "needed"
            raise
        with self._board_lock:
            task.pop("active_key", None)

    # ----------------------------------------------------------- cells

    def _decider(self) -> str | None:
        """The decision model's family when one is configured (llm.SwarmsBackend.decider)."""
        probe = getattr(self.backend, "decider", None)
        return probe() if callable(probe) else None

    def _cell_fetch(self, tools, url: str) -> dict:
        """A candidate fetched by code. A refusal (a private host, a file
        larger than the fetch limit) is that candidate tried, with its reason."""
        try:
            return json.loads(tools.execute("fetch_url", {"url": url}))
        except ValueError as exc:
            return {"url": url, "status": None, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}

    def _cell_tools(self, key: str):
        from .tools import WorkspaceTools
        network = self.config.allow_network
        search_url = self.config.base_url if network and self.config.privacy != "strict" else None
        return WorkspaceTools(self.store.workspace, "artifacts/" + key.replace(":", "/"), False, network,
                              read_only=True, search_url=search_url)

    def _source_cells(self, task: dict, key: str) -> list[dict]:
        """Sourcer: the registry's queries, results on the publisher's
        domains, every candidate fetched by code, newest document first."""
        from . import cells as ex
        from .documents import DocumentStore
        publisher = self._tasks()[task["id"]]["cells"][0].split(".")[0]
        profile = reg.PUBLISHERS[publisher]
        tools = self._cell_tools(key)
        urls = []
        for query in ex.queries(publisher, self.state["spec"], datetime.now().year):
            found = json.loads(tools.execute("web_search", {"query": query}))
            for item in found.get("results") or []:
                url = str(item.get("url") or "")
                if ex.on_domains(url, profile["domains"]) and url not in urls:
                    urls.append(url)
        docs, store = [], DocumentStore(self.store.workspace)
        for url in urls:
            seen = self._cell_fetch(tools, url)
            doc = store.get(seen.get("doc_id")) if seen.get("status") == 200 else None
            if doc is None:
                self.store.event("cell_candidate_failed", task=task["id"], url=url,
                                 status=seen.get("status"), error=seen.get("error"))
            elif all(d["doc_id"] != doc["doc_id"] for d in docs):
                docs.append(doc)
        docs.sort(key=lambda d: (bool(ex.doc_date(d)), ex.doc_date(d)), reverse=True)
        self.store.event("cells_sourced", task=task["id"], candidates=len(urls),
                         documents=[{"doc_id": d["doc_id"], "url": d["url"], "date": ex.doc_date(d)} for d in docs])
        return docs

    def _admit_cells(self, tasks: list[dict]):
        """Budget as admission (step 6): the documents of every publisher are
        sourced by code first, then μ₀ — each part's extraction by every
        family of the pool, plus its one blind check — is known before any
        extraction, and is set against the calls the user gave the run.
        What does not fit is not started, and the report says so."""
        from . import cells as ex
        from .engine import LATEST_OBSERVATION_LIMIT
        with ThreadPoolExecutor(max_workers=max(1, len(tasks))) as pool_:
            sourced = list(pool_.map(lambda t: self._source_cells(t, f"s:{t['id']}"), tasks))
        by_id = {c["id"]: c for c in self.state["cells"]}
        probe = getattr(self.backend, "families", None)
        pool = probe() if callable(probe) else None
        decider = self._decider()
        if pool and decider:
            pool = sorted(set(pool) | {decider})
        # Every family once, the blind check once, and the decision model's
        # second question when its menu spans more than one group.
        per_part = len(pool) + 1 + bool(decider) if pool else None
        queues = []
        for task, docs in zip(tasks, sourced):
            mine = [by_id[i] for i in task["cells"]]
            queues.append([(task, d, part) for d in docs
                           for part in ex.parts(ex.relevant(d, mine), LATEST_OBSERVATION_LIMIT)])
            task["documents"] = [d["doc_id"] for d in docs]
            task["parts"] = []
        # Every publisher's newest document before anyone's second one.
        order = [q[i] for i in range(max((len(q) for q in queues), default=0)) for q in queues if i < len(q)]
        left = (self.config.max_calls - self.state.get("calls", 0)) if self.config.max_calls else None
        mu0, refused = 0, []
        for task, doc, part in order:
            cost = per_part or 0
            if per_part and left is not None and mu0 + cost > left:
                refused.append((task, doc, part))
                continue
            mu0 += cost
            task["parts"].append([doc["doc_id"], [s["id"] for s in part]])
        for task, doc, part in refused:
            task.setdefault("refused_parts", []).append([doc["doc_id"], [s["id"] for s in part]])
        self.state["admission"] = {"mu0": mu0 if per_part else None, "budget": left, "families": pool,
                                   "per_part": per_part, "decider": decider,
                                   "parts": len(order), "refused_parts": len(refused)}
        self.store.event("admission", **self.state["admission"])

    def _extract_cells(self, task: dict, key: str):
        """Extractor: per (document part, family) one call; each answer
        moves every cell of the call on (proposed, absent here, or this
        family struck), so the calls are bounded before the first one."""
        from . import cells as ex
        from .engine import LATEST_OBSERVATION_LIMIT, ModelUnavailable
        with self.budget.lock:
            record = self.state["records"].setdefault(key, {"history": [], "steps": 0, "status": "running"})
        by_id = {c["id"]: c for c in self.state["cells"]}
        mine = [by_id[i] for i in task["cells"]]
        lang = self.state["spec"]["language"]
        labels = {c["id"]: specs.label(c, "en") for c in mine}
        from .documents import DocumentStore
        store = DocumentStore(self.store.workspace)
        pool = (self.state.get("admission") or {}).get("families")
        # The admitted parts; a part is what fits one call: the context the
        # pool's prompts already carry (engine.LATEST_OBSERVATION_LIMIT).
        plan = [(store.get(d), [store.span(s)[1] for s in ids]) for d, ids in task.get("parts", [])]
        docs = [store.get(d) for d in task.get("documents", [])]
        self.store.event("extraction_bound", task=task["id"], parts=len(plan), families=pool,
                         bound=len(plan) * len(pool) if pool else None)
        def extract(doc, part):
            # Each (cell, part) is read once: a cell back in the queue reads on.
            here = part[0]["id"]
            if all(p[0]["id"] != here for _, p in plan):
                plan.append((doc, part))
            open_cells = [c for c in mine if c["state"] == "QUEUED" and here not in c.get("read", [])
                          and any(ex._period_ok(c, s) for s in part)]
            for cell in open_cells:
                cell.setdefault("read", []).append(here)
            tried: list[str] = []
            decider = self._decider()
            while open_cells:
                system, prompt = ex.prompt(open_cells, part, doc, labels)
                role = f"x:{task['id']}:{doc['doc_id']}:{len(tried) + 1}"
                try:
                    if decider and decider not in tried:
                        # The same choice, asked of the decision model first.
                        choices = ex.tournament(lambda state, q: self.backend.decide(role, state, q),
                                                ex.spans_state(part), ex.value_asks(open_cells, part, labels))
                        raw = Answer(ex.value_answer(choices), decider)
                    else:
                        raw = self.backend.ask(role, system, prompt, schema=ex.schema(open_cells, part),
                                               avoid_families=tried or None)
                except Exception as exc:  # noqa: BLE001
                    if type(exc).__name__ in _PASSTHROUGH:
                        raise
                    if not tried:
                        # The router did not answer: no transition, the task waits.
                        with self._board_lock:
                            task["status"] = "needed"
                        raise ModelUnavailable(f"{role}: {type(exc).__name__}: {str(exc)[:200]}") from exc
                    break  # no family left for this part: the pool is spent
                family = getattr(raw, "family", None) or "unknown"
                if family in tried:
                    break  # the router has no other family for it
                tried.append(family)
                verdict = ex.judge(raw, open_cells, part)
                with self._board_lock:
                    for cell in open_cells:
                        outcome, proposal = verdict[cell["id"]]
                        if outcome == "proposed":
                            cell.update(state="PROPOSED", proposal={**proposal, "doc_id": doc["doc_id"],
                                        "part": [s["id"] for s in part],
                                        "url": doc["url"], "published_at": doc.get("published_at"),
                                        "modified_at": doc.get("modified_at"), "family": family})
                        cell.setdefault("tried", []).append({"doc_id": doc["doc_id"], "family": family,
                                                             "outcome": outcome, "reason": proposal if
                                                             outcome == "invalid" else None})
                        self.store.event(f"cell_{outcome}", task=task["id"], cell=cell["id"],
                                         doc_id=doc["doc_id"], family=family,
                                         **({"reason": proposal} if outcome == "invalid" else {}),
                                         **({"proposal": cell["proposal"]} if outcome == "proposed" else {}))
                    self._cells_report()
                    self.budget.checkpoint()
                open_cells = [c for c in open_cells if verdict[c["id"]][0] == "invalid"]
                if pool and set(pool) <= set(tried):
                    break

        docs = [d for d in docs if d]
        per_part = (self.state.get("admission") or {}).get("per_part") or 0
        admitted = True
        while True:
            for doc, part in list(plan):
                if not admitted and self.config.max_calls and self.state.get("calls", 0) + per_part > self.config.max_calls:
                    if any(c["state"] == "QUEUED" and part[0]["id"] not in c.get("read", []) for c in mine):
                        task.setdefault("refused_parts", []).append([doc["doc_id"], [s["id"] for s in part]])
                    continue
                extract(doc, part)
            self._follow_links(task, docs, mine, labels, extract)
            # A check that finds no value where the first read one sends the
            # cell back: the parts it has not read yet may hold it. Parts
            # only run out, so this ends.
            if not self._cross_check_cells(task):
                break
            admitted = False  # these reads were not in μ₀: each is admitted as it comes
        with self._board_lock:
            for cell in mine:
                if cell["state"] == "QUEUED":
                    unread = [d for d, ids in task.get("refused_parts", [])
                              if any(ex._period_ok(cell, store.span(s)[1]) for s in ids if store.span(s))]
                    cell.update(state="NOT_FOUND", basis={"documents": [d["doc_id"] for d in docs],
                                                          "candidates": len(docs),
                                                          **({"budget": sorted(set(unread))} if unread else {})})
                    self.store.event("cell_not_found", task=task["id"], cell=cell["id"], documents=len(docs),
                                     basis=cell["basis"])
            self._cells_report()
        return record

    def _follow_links(self, task: dict, docs: list[dict], mine: list[dict], labels: dict, extract):
        """Step 7: cells still open after the sourced documents. A document
        that does not hold them (listing or report) offers its links; one
        LinkPicker call picks among them; the code fetches the picked ones
        and reads those of a strictly lower level, which may in turn offer
        theirs. Levels only fall, so this ends; each level's calls are
        admitted against the budget before the level starts."""
        from . import cells as ex
        from .engine import LATEST_OBSERVATION_LIMIT, ModelUnavailable
        per_part = (self.state.get("admission") or {}).get("per_part") or 0
        decider = self._decider()
        domains = reg.PUBLISHERS[task["cells"][0].split(".")[0]]["domains"]
        tools = self._cell_tools(f"lp:{task['id']}")
        opened = {d["url"] for d in docs} | {d.get("requested_url") for d in docs}

        def fits(cost: int) -> bool:
            return not self.config.max_calls or self.state.get("calls", 0) + cost <= self.config.max_calls

        frontier = list(docs)
        while frontier:
            following = []
            for parent in frontier:
                open_cells = [c for c in mine if c["state"] == "QUEUED"]
                if not open_cells:
                    return
                level = ex.LEVELS[ex.doc_type(parent, open_cells)]
                menu = ex.link_menu(parent, open_cells, domains, opened) if level else []
                if not menu:
                    continue
                if not fits(1 + bool(decider) + per_part):
                    task.setdefault("refused_links", []).append(parent["doc_id"])
                    self.store.event("link_pick_refused", task=task["id"], doc_id=parent["doc_id"], reason="budget")
                    continue
                system, prompt = ex.link_prompt(menu, open_cells, parent, labels)
                role = f"lp:{task['id']}:{parent['doc_id']}"
                try:
                    if decider:
                        choices = ex.tournament(lambda state, q: self.backend.decide(role, state, q),
                                                f"Page: {parent['url']}", ex.link_asks(menu, open_cells, labels))
                        raw = Answer(ex.links_answer(choices), decider)
                    else:
                        raw = self.backend.ask(role, system, prompt, schema=ex.link_schema(menu, open_cells))
                except Exception as exc:  # noqa: BLE001
                    if type(exc).__name__ in _PASSTHROUGH:
                        raise
                    with self._board_lock:
                        task["status"] = "needed"
                    raise ModelUnavailable(f"{role}: {type(exc).__name__}: {str(exc)[:200]}") from exc
                picked = ex.judge_links(raw, menu, open_cells)
                self.store.event("links_picked", task=task["id"], doc_id=parent["doc_id"], offered=len(menu),
                                 picked=[l["url"] for l in picked] if picked is not None else None,
                                 family=getattr(raw, "family", None))
                for link in picked or []:
                    opened.add(link["url"])
                    seen = self._cell_fetch(tools, link["url"])
                    from .documents import DocumentStore
                    child = DocumentStore(self.store.workspace).get(seen.get("doc_id")) if seen.get("status") == 200 else None
                    if child is None:
                        self.store.event("cell_candidate_failed", task=task["id"], url=link["url"],
                                         status=seen.get("status"), error=seen.get("error"))
                        continue
                    if any(d["doc_id"] == child["doc_id"] for d in docs):
                        continue
                    docs.append(child)
                    task.setdefault("documents", []).append(child["doc_id"])
                    open_cells = [c for c in mine if c["state"] == "QUEUED"]
                    if not open_cells or ex.LEVELS[ex.doc_type(child, open_cells)] >= level:
                        continue  # not lower than where its link was: read no further down this way
                    for part in ex.parts(ex.relevant(child, open_cells), LATEST_OBSERVATION_LIMIT):
                        if not fits(per_part):
                            task.setdefault("refused_parts", []).append([child["doc_id"], [s["id"] for s in part]])
                            continue
                        extract(child, part)
                    following.append(child)
            frontier = following

    def _cross_check_cells(self, task: dict) -> list[dict]:
        """Checker: the same spans, the same closed choice, another family,
        not shown the first answer. The code compares the two values.
        Returns the cells sent back to the queue."""
        from . import cells as ex
        from .documents import DocumentStore
        from .engine import ModelUnavailable
        by_id = {c["id"]: c for c in self.state["cells"]}
        mine = [by_id[i] for i in task["cells"]]
        labels = {c["id"]: specs.label(c, "en") for c in mine}
        store = DocumentStore(self.store.workspace)
        groups: dict = {}
        for cell in mine:
            if cell["state"] == "PROPOSED":
                p = cell["proposal"]
                groups.setdefault((p["doc_id"], tuple(p["part"])), []).append(cell)
        requeued = []
        for (doc_id, part_ids), group in groups.items():
            doc = store.get(doc_id)
            part = [store.span(s)[1] for s in part_ids if store.span(s)]
            first = sorted({c["proposal"]["family"] for c in group})
            system, prompt = ex.prompt(group, part, doc, labels)
            role = f"cx:{task['id']}:{doc_id}"
            try:
                raw = self.backend.ask(role, system, prompt, schema=ex.schema(group, part), avoid_families=first)
            except Exception as exc:  # noqa: BLE001
                if type(exc).__name__ in _PASSTHROUGH:
                    raise
                with self._board_lock:
                    task["status"] = "needed"
                raise ModelUnavailable(f"{role}: {type(exc).__name__}: {str(exc)[:200]}") from exc
            family = getattr(raw, "family", None) or "unknown"
            verdict = ex.judge(raw, group, part) if family not in first else {}
            with self._board_lock:
                for cell in group:
                    outcome, second = verdict.get(cell["id"], ("invalid", "no other family answered"))
                    p = cell["proposal"]
                    # The same value, each choice's period checked in its own spans:
                    # a number a document states twice is still one value.
                    if outcome == "proposed" and second["value"] == p["value"]:
                        cell.update(state="CONFIRMED", check={"family": family})
                    elif outcome == "proposed":
                        cell.update(state="DISPUTED", check={"family": family, **second})
                    elif outcome == "absent":
                        # The second family reads no such value here: the first
                        # read is not this cell's value, the cell reads on.
                        cell.setdefault("rejected", []).append({**p, "check_family": family})
                        cell.pop("proposal")
                        cell.update(state="QUEUED", check={"family": family, "outcome": "absent"})
                        requeued.append(cell)
                    else:
                        # The second family found nothing, or none answered in
                        # type: one extraction, marked so in the report.
                        cell.update(state="SINGLE", check={"family": family, "outcome": outcome,
                                                           "reason": second})
                    self.store.event("cell_checked", task=task["id"], cell=cell["id"], state=cell["state"],
                                     first=p["family"], second=family, check=cell["check"])
                    self._cells_report()
                self.budget.checkpoint()
        return requeued

    def _ledger_cells(self) -> list[dict]:
        from . import cells as ex
        try:
            lines = (self.store.directory / "events.jsonl").read_text().splitlines()
        except OSError:
            return []
        return ex.fold([json.loads(line) for line in lines if line.strip()])

    def _quote_of(self, span_ids) -> str:
        from .documents import DocumentStore, span_text
        store = DocumentStore(self.store.workspace)
        return " / ".join(span_text(store.span(s)[1]) for s in span_ids if store.span(s))

    def _cells_report(self) -> str:
        """The report after every transition, from the journal alone: a run
        killed at any point leaves every cell decided so far in it."""
        from . import cells as ex
        lang = (self.state.get("spec") or {}).get("language", "en")
        report = ex.render(self._ledger_cells(), lang, self._quote_of)
        path = self.store.workspace / "report.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(report)
        tmp.replace(path)
        return report

    def _finish_cell_goal(self, goal: dict):
        import collections
        report = self._cells_report()
        states = collections.Counter(c["state"] for c in self._ledger_cells())
        goal.update(result=report, status="done", verified=True, work_kind="research", phase="finished",
                    assessment="cells: " + ", ".join(f"{k}={v}" for k, v in sorted(states.items())),
                    verified_at=time.time())
        self.store.event("mark_done", task=goal["id"], verified=True, files=[], work_kind="research",
                         cells=dict(states), by="code")

    def _cells_answer(self, task: dict) -> str:
        from .documents import DocumentStore, span_text
        lang = self.state["spec"]["language"]
        store = DocumentStore(self.store.workspace)
        ru = lang == "ru"
        marks = {"CONFIRMED": "подтверждено вторым извлечением" if ru else "confirmed by a second extraction",
                 "SINGLE": "одно извлечение" if ru else "single extraction",
                 "DISPUTED": "расхождение" if ru else "disputed"}
        lines = []
        for cell in (c for c in self.state["cells"] if c["id"] in task["cells"]):
            name = specs.label(cell, lang)
            p = cell.get("proposal")
            if not p:
                lines.append(f"- {name}: " + ("не найдено в документах издателя" if ru
                                              else "not found in the publisher's documents")
                             + f" ({(cell.get('basis') or {}).get('candidates', 0)})")
                continue
            quote = " / ".join(span_text(store.span(s)[1]) for s in p["span_ids"] if store.span(s))
            date = p.get("published_at") or p.get("modified_at") or "?"
            value = p["raw"]
            if cell["state"] == "DISPUTED":
                value += f" / {cell['check']['raw']}"
            lines.append(f"- {name}: {value} [{marks.get(cell['state'], cell['state'])}] — «{quote}» — "
                         f"{p['url']} ({date})")
        return "\n".join(lines)

    def _finish_cells(self, task: dict, key: str):
        """Every cell of the task is in a terminal state: the task is done,
        its result rendered by code. Nothing here is a model's verdict."""
        import collections
        answer = self._cells_answer(task)
        states = collections.Counter(c["state"] for c in self.state["cells"] if c["id"] in task["cells"])
        with self._board_lock:
            record = self.state["records"].setdefault(key, {"history": [], "steps": 0})
            record.update(outcome={"kind": "final", "answer": answer, "work_kind": "research"},
                          answer=answer, status="done")
            task.update(result=answer, files=[], work_kind="research", status="done", verified=True,
                        assessment="cells: " + ", ".join(f"{k}={v}" for k, v in sorted(states.items())),
                        verified_at=time.time(), phase="finished")
            task.pop("active_key", None)
            self.store.event("mark_done", task=task["id"], verified=True, files=[], work_kind="research",
                             cells=dict(states))
            self._post("fact", f"{task['id']} done: {answer[:200]}", task["id"])
            self.budget.checkpoint()

    def _consider_finish(self, task):
        """At the whole-goal boundary a peer's candidate goes straight to an
        independent agent. Its author need not be the integrating worker."""
        if task["id"] != self._goal_id() or not self.config.board:
            return False
        proposal = self._pending_proposal()
        if not proposal:
            return False
        tasks = self._tasks()
        with self._board_lock:
            if any(tasks[t]["status"] not in TERMINAL for t in self._goal_tree() if t != task["id"]):
                return False
            files = {f for t in self._goal_tree() for f in tasks[t]["files"]}
            files.update(self._artifacts_for(task["active_key"]) if task.get("active_key") else [])
            files = sorted(files)
            claimed = task.get("work_kind") if task.get("work_kind") in EVIDENCE_KINDS else proposal["work_kind"]
            kind = self._check_kind(task["kind"], claimed, files)
            if kind not in EVIDENCE_KINDS and cited_urls(proposal["text"]):
                # A peer's proposal can carry facts no subtask checked: its
                # sources are opened whatever it is labelled.
                kind = "research"
            task["phase"] = "verifying"
            questions = set(task.get("questions", []))
            comments = list(proposal.get("comments", []))
        if task.get("unresolved_conflict") or _looks_cut_off(proposal["text"]):
            check = (False, ["Resolve the outstanding conflict or incomplete answer before finishing."])
        else:
            check = self._verify(task, kind, proposal["text"], files, proposal=proposal)
        with self.budget.lock, self._board_lock:
            if questions != set(task.get("questions", [])):
                task.update(status="waiting", phase="waiting_for_answers")
                task.pop("active_key", None)
                self._free_attempt(task)
                self.budget.checkpoint()
                return True
            if any(c not in comments and c["author"] != proposal.get("reviewer")
                   for c in proposal.get("comments", [])):
                task.update(status="needed")
                task.pop("active_key", None)
                self._free_attempt(task)
                self.budget.checkpoint()
                return True
            accepted = check is not None and check[0]
            issues = check[1] if check is not None else ["Independent verification unavailable"]
            proposal.update(status="confirmed" if accepted else "disputed" if check else "unverified",
                            findings=issues)
            self.store.event("finish_reviewed", entry_id=proposal["id"], author=proposal["author"],
                             reviewer=proposal.get("reviewer"), status=proposal["status"], findings=issues)
            if accepted:
                task.update(status="done", verified=True, assessment="accepted", phase="finished",
                            work_kind=kind, result=proposal["text"], files=files,
                            verified_at=time.time(), artifact_hashes=file_hashes(self.store.workspace, files))
                task.pop("active_key", None)
            else:
                task["notes"].append(f"Address the review of whole-goal proposal #{proposal['id']}: " + " ".join(issues))
                task["status"] = "needed"
                previous = task.pop("active_key", None)
                if previous in self.state["records"]:
                    task["repair_from"] = previous
            self.budget.checkpoint()
        return True

    def _slots(self) -> int:
        """Agents at work at once: as many as the router has models free for
        them now, within max_concurrency — a fixed two left free models idle
        and queued on exhausted ones alike."""
        fixed = max(1, self.config.concurrency)
        probe = getattr(self.backend, "capacity", None)
        if not self.config.adaptive_concurrency or probe is None:
            return fixed
        ready = probe()
        slots = fixed if ready is None else max(1, min(self.config.max_concurrency, ready))
        if slots != self.state.get("slots"):
            self.state["slots"] = slots
            self.store.event("concurrency", slots=slots, models_ready=ready)
        return slots

    # ------------------------------------------------------------ time
    def _task_limit(self) -> float | None:
        if self.config.task_seconds is not None:
            return self.config.task_seconds
        return self.config.max_seconds * TASK_SHARE if self.config.max_seconds else None

    def _reserve_s(self) -> float:
        total = self.config.max_seconds
        if not total:
            return 0.0
        low, high = SYNTHESIS_SHARE
        return min(max(SYNTHESIS_RESERVE_S, total * low), total * high)

    def _may_split(self, task: dict) -> bool:
        # A task that combines others' results does not split: offered no web
        # tools, a live summary split itself into research_2026, _2027, …
        # and sent new agents to find what its inputs already held.
        return (task["depth"] < MAX_DEPTH and not task["children"] and not task["depends_on"]
                and not task.get("question_entry") and not task.get("cells"))

    def _call_reserve(self) -> int:
        total = self.config.max_calls
        if not total:
            return 0
        low, high = SYNTHESIS_SHARE
        return int(min(max(SYNTHESIS_RESERVE_CALLS, total * low), total * high))

    def _cell_run(self) -> bool:
        """The cell path: its cost was admitted up front and its answer is
        rendered by code, so no part of the run is held back for one."""
        return bool(self._tasks().get(self._goal_id(), {}).get("cells_goal"))

    def _in_synthesis_window(self) -> bool:
        """The end of the run, by time or by calls, is kept for the answer:
        four source agents spent all 200 calls and the summary had none."""
        if self._cell_run():
            return False
        if self._reserve_s() > 0 and self.budget.remaining() <= self._reserve_s():
            return True
        reserve = self._call_reserve()
        return bool(reserve) and self.config.max_calls - self.state.get("calls", 0) <= reserve

    def _run_ending(self) -> bool:
        """Only enough of the run is left to write the answer up."""
        if self._cell_run():
            return False
        total = self.config.max_seconds
        if total and self.budget.remaining() <= min(FINISH_FLOOR_S, total * 0.05):
            return True
        calls = self.config.max_calls
        floor = min(FINISH_FLOOR_CALLS, int(calls * 0.02)) if calls else 0
        return floor > 0 and calls - self.state.get("calls", 0) <= floor

    def _is_source_work(self, task: dict) -> bool:
        """Work that feeds an answer someone else puts together: it gives way
        to the synthesis at the end of the run. A goal with no subtasks is
        its own answer and keeps the whole run."""
        goal = self._tasks().get(self._goal_id(), {})
        if not goal.get("children") or task["id"] == self._goal_id():
            return False
        # The goal's own combining subtask is synthesis. Everything else —
        # sources, and the middle tasks that split them again — gives way:
        # a middle 'verify' task depending on its sibling used the reserve.
        return not (task.get("parent") == self._goal_id() and task["depends_on"])

    def _task_left(self, task: dict, checking: bool = False) -> float:
        """Seconds this task may still work: its own clock, and for source
        work also the run's time before the synthesis reserve. A checker of
        a finished result may use the reserve down to its floor: two sources
        delivered at minute 11 and their checks, started in the reserve, had
        no time — the answers went to the summary unverified."""
        left = float("inf")
        # The goal is the run itself: its clock is the run's. A goal worked
        # whole, unsplit, was stopped at 540 s of a 1800 s run.
        if task["id"] != self._goal_id() and (limit := self._task_limit()) is not None:
            running = time.time() - task["work_started"] if task.get("work_started") else 0.0
            left = limit - task.get("work_seconds", 0.0) - running
            # The limit is the branch's, not each subtask's: one source split
            # into research then verify ran 9 + 9 minutes and 7 more to put
            # them together, and the summary started in the last reserve.
            branch = self._branch_of(task)
            if branch.get("first_started"):
                left = min(left, limit - (time.time() - branch["first_started"]))
        if self._is_source_work(task):
            if self._reserve_s():
                floor = min(SYNTHESIS_RESERVE_S, self._reserve_s()) if checking else self._reserve_s()
                left = min(left, self.budget.remaining() - floor)
            calls_left = (self.config.max_calls or 0) - self.state.get("calls", 0)
            if self._call_reserve() and self._in_synthesis_window() and not (
                    checking and calls_left > SYNTHESIS_RESERVE_CALLS):
                left = min(left, 0.0)
        if self._run_ending():
            left = min(left, 0.0)
        return left

    def _branch_of(self, task: dict) -> dict:
        """The goal's subtask this task works under (itself at depth 1)."""
        tasks, goal = self._tasks(), self._goal_id()
        while task.get("parent") not in (None, goal) and task["parent"] in tasks:
            task = tasks[task["parent"]]
        return task

    def _task_deadline(self, key: str):
        """For an agent or checker of a swarm task, a function giving its
        seconds left; None for anything else."""
        if not key.startswith(("t:", "v:")):
            return None
        task = self._tasks().get(key.split(":")[1])
        checking = key.startswith("v:")
        return (lambda: self._task_left(task, checking)) if task else None

    def _time_up(self, task: dict, why: str):
        """The task's time is over: it ends with what it found, as an
        unconfirmed partial result, so the answer can be put together."""
        with self._board_lock:
            key = task.pop("active_key", None)
            record = self.state["records"].get(key or "", {})
        wrapped = self._wrap_up(task, key, why) if record.get("history") else None
        with self._board_lock:
            self._time_up_marks(task, why, wrapped, record)

    def _time_up_marks(self, task: dict, why: str, wrapped: str | None, record: dict):
        found = (wrapped or task.get("result") or record.get("working_summary") or "").strip()
        if not found and task["children"]:
            # A task that split hands on what its subtasks found: the answer
            # its combining subtask wrote when there is one, not every source
            # again under it.
            tasks = self._tasks()
            kids = [tasks[c] for c in task["children"] if c in tasks]
            text = {k["id"]: (k.get("found") or k["result"]).strip() for k in kids}
            combined = [k for k in kids if k["depends_on"] and text[k["id"]]]
            if len(combined) == 1:
                found = text[combined[0]["id"]]
            else:
                found = "\n\n".join(f"### {k['id']}\n{text[k['id']][:3000]}"
                                    for k in (combined or kids) if text[k["id"]])
        task["found"] = found
        text = f"Not finished ({why})."
        text += f" What was found, unconfirmed:\n{found}" if found else " Nothing was found."
        task.update(status="partial", verified=False, assessment="time_limit", result=text,
                    phase="finished")
        task.pop("repair_from", None)
        self.store.event("task_time_limit", task=task["id"], why=why[:300], found=bool(found))

    def _wrap_up(self, task: dict, key: str, why: str) -> str | None:
        """One last call for an agent whose limit is reached: write up what
        it found. Agents rarely keep working_summary, and a live run ended
        with 40 steps of research and nothing to show for them."""
        from .documents import DocumentStore
        from .engine import _brief_evidence, _compact_history
        from .native import tool_specs

        record = self.state["records"].get(key, {})
        context = (json.dumps(self._board_brief(task), ensure_ascii=False)
                   + "\nOBSERVATIONS:\n" + json.dumps(_compact_history(
                       record["history"][-8:], self._excerpt_terms(key, record), DocumentStore(self.store.workspace)),
                       ensure_ascii=False)
                   + "\nEVIDENCE:\n" + json.dumps([_brief_evidence(e) for e in
                                                   record.get("evidence_index", [])[-12:]],
                                                  ensure_ascii=False))
        specs = None
        if getattr(self.backend, "native_tools", False):
            specs = [s for s in tool_specs(set(), swarm=False, read_only=True)
                     if s["function"]["name"] == "finish"]
        try:
            action, _ = self._structured_answer(f"{key}:wrap", WRAP_RULES.format(why=why), context, Action,
                                                max_failures=1, tools=specs, accept_prose=True)
        except Exception as exc:  # noqa: BLE001 - the summary or nothing is the fallback
            self.store.event("wrap_up_failed", task=task["id"], error=f"{type(exc).__name__}: {exc}"[:200])
            return None
        if action.kind != "final" or not (action.answer or "").strip():
            return None
        self.store.event("wrap_up", task=task["id"], chars=len(action.answer))
        return action.answer

    def _seed_repair(self, key: str, previous: str, problems: list[str], instruction: str | None = None):
        """Start a repair attempt from where the rejected one stopped. A
        checker missing one quote used to send the task back to an empty
        history: every search and download again, three times a third of
        the run's budget."""
        with self._board_lock:
            self._seed_repair_locked(key, previous, problems, instruction)

    def _seed_repair_locked(self, key: str, previous: str, problems: list[str], instruction: str | None = None):
        old = self.state["records"].get(previous)
        if not old or key in self.state["records"]:
            return
        note = {"checker_problems": problems, "instruction": instruction or (REPAIR_NOTE if problems else
                "Continue from your draft and incorporate the completed peer questions.")}
        self.state["records"][key] = {
            "history": [dict(h) for h in old.get("history", [])]
            + [{"observation": json.dumps(note, ensure_ascii=False), "observation_id": f"repair-{key}"}],
            "steps": 0, "status": "running", "repair_of": previous,
            "working_summary": old.get("working_summary", ""),
            "evidence_index": list(old.get("evidence_index", [])),
        }
        self.store.event("task_repair", task=key, previous=previous, problems=problems[:8])

    @staticmethod
    def _free_attempt(task: dict):
        """The next attempt only goes on with answers someone else asked
        for: it does not count against MAX_ATTEMPTS."""
        task["free_attempts"] = task.get("free_attempts", 0) + 1

    @staticmethod
    def _charged_attempts(task: dict) -> int:
        """Attempts that ended in a failure or a rejection."""
        return task["attempts"] - task.get("free_attempts", 0)

    def _attempt_failed(self, task: dict, why: str):
        with self._board_lock:
            self._attempt_failed_locked(task, why)

    def _attempt_failed_locked(self, task: dict, why: str):
        task["notes"].append(f"attempt {task['attempts']} failed: {why}")
        if self._charged_attempts(task) >= MAX_ATTEMPTS:
            task["gave_up"] = True  # not impossible: not finished
            self._mark_dead(task, f"gave up after {task['attempts']} attempts: {why}")
        else:
            task["status"] = "needed"
            self.store.event("task_retry", task=task["id"], why=why[:300])

    def _mark_dead(self, task: dict, reason: str):
        with self._board_lock:
            task.update(status="dead_end", result=reason)
        self._post("dead_end", f"{task['goal'][:200]}: {reason[:300]}", task["id"])
        self.store.event("task_dead_end", task=task["id"], reason=reason[:400])
        self._note_kind(task, success=False)

    # ------------------------------------------------------------ outcomes
    def _on_final(self, task, outcome, key, record):
        # Marks change under the run's lock; the checks (model calls) run
        # outside it so other agents are not held up.
        with self._board_lock:
            if self._on_final_draft(task, outcome, key, record):
                return
        self._on_final_check(task, outcome, key, record)

    def _on_final_draft(self, task, outcome, key, record) -> bool:
        """Record the answer; True when the task must wait or rework first."""
        # Preserve artifacts from earlier attempts as well as the latest one.
        prefix = f"t:{task['id']}:"
        files = sorted({f for k in list(self.state["records"]) if k.startswith(prefix)
                        for f in self._artifacts_for(k)})
        answer = str(outcome.get("answer", ""))
        # A child cannot downgrade its assigned evidence requirements: a
        # research helper script must not turn research into a build task,
        # and facts found under a build label are checked as research.
        kind = self._check_kind(task["kind"], outcome.get("work_kind"), files)
        task.update(result=answer, files=files, work_kind=kind, phase="verifying")
        if len(task.get("inbox", [])) > record.get("seen_messages", 0):
            task.update(status="needed", repair_from=key)
            task["notes"].append("Read and respond to the new addressed board message before finishing.")
            self.budget.checkpoint()
            return True
        if set(task.get("questions", [])) - set(record.get("seen_answers", [])):
            task.update(status="waiting", phase="waiting_for_answers", repair_from=key)
            task["notes"].append("Integrate the peer answers into your saved draft.")
            self.budget.checkpoint()
            return True
        return False

    def _on_final_check(self, task, outcome, key, record):
        answer, kind, files = task["result"], task["work_kind"], task["files"]
        attachment_problems = []
        if self.config.board and kind in ("research", "build"):
            available = observations(record)
            for claim in outcome.get("checked_claims") or (quoted_source_claims(answer, available, self.store.workspace) if kind == "research" else []):
                attachments = []
                for ref in claim["evidence"]:
                    try:
                        source = board_attachment(available, ref, self.store.workspace, claim=claim["claim"])
                    except NumberNotInSpan as exc:
                        self.store.event("number_not_in_span", task=key, reason=str(exc))
                        continue
                    except ValueError as exc:
                        self.store.event("source_attachment_rejected", task=key, reason=str(exc))
                        continue
                    attachments.append(source)
                if attachments:
                    try:
                        self._publish_claim(task, key, claim["claim"], attachments, entry_id=claim.get("entry_id"),
                                            dependencies=claim.get("depends_on_entries") or [])
                    except ValueError as exc:
                        attachment_problems.append(str(exc))
                else:
                    attachment_problems.append(f"Attach a valid source or successful execution for: {claim['claim']}")
        self.budget.checkpoint()
        if self._consider_finish(task):
            return
        problems = []
        if _looks_cut_off(answer):
            problems.append("The answer is cut off or contains internal citation markers")
        if task.get("unresolved_conflict"):
            problems.append("Conflicting results have no evidence-backed majority")
        ok = False
        if not problems:
            if self.config.board and task["id"] == self._goal_id():
                self.store.event("goal_candidate", author=key, answer=answer)
            check = self._verify(task, kind, answer, files, attachment_problems=attachment_problems)
            with self._board_lock:
                # Questions or messages that came in while the result was
                # checked: the work goes on with their answers, at no cost.
                if set(task.get("questions", [])) - set(record.get("seen_answers", [])):
                    task.update(status="waiting", phase="waiting_for_answers", repair_from=key)
                    self._free_attempt(task)
                    self.budget.checkpoint()
                    return
                if len(task.get("inbox", [])) > record.get("seen_messages", 0):
                    task.update(status="needed", repair_from=key)
                    self._free_attempt(task)
                    self.budget.checkpoint()
                    return
            if self._consider_finish(task):
                return
            if check is None and not attachment_problems:
                with self._board_lock:
                    task.update(status="partial", verified=False, assessment="verification_unavailable")
                self.store.event("verification_unavailable", task=task["id"])
                return
            if check is not None:
                ok, findings = check
                problems.extend(findings)
        problems.extend(attachment_problems)
        with self._board_lock:
            self._on_final_verdict(task, key, answer, kind, files, problems, ok)

    def _on_final_verdict(self, task, key, answer, kind, files, problems, ok):
        self._report_verdict(task, key, not problems and ok)
        if problems or not ok:
            task["verify_fails"] = task.get("verify_fails", 0) + 1
            self.store.event("verify_failed", task=task["id"], work_kind=kind, problems=problems[:8])
            if self._charged_attempts(task) < MAX_ATTEMPTS:
                task["notes"].append("Fix the independent review findings:\n- " + "\n- ".join(problems[:8]))
                # A repair, not a restart: the next attempt continues this
                # one's steps, sources and findings.
                task["repair_from"] = key
                task["last_problems"] = problems[:8]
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

    def _report_verdict(self, task, key, good):
        """A checker's verdict on this attempt, to the router: how the
        model that did it fares in this role. Once per attempt."""
        report = getattr(getattr(self, "backend", None), "report_verdict", None)
        record = self.state["records"].get(key, {})
        role = _role_kind(task)
        needs = ROLES.get(role)
        if report is None or needs is None or not record.get("model_key") or record.get("verdict_reported"):
            return
        record["verdict_reported"] = True
        report(record["model_key"], needs.task_class, role, good)

    def _verify(self, task: dict, kind: str, answer: str, files: list[str], *, attachment_problems=(), proposal=None):
        # A re-check after a repair starts from what was wrong, not from zero.
        retry_note = ("\nThis result is a repair: first check that each of problems_found_last_time "
                      "is fixed; reuse the evidence for previously_confirmed claims." if task.get("last_problems") else "")
        for round_no in (1, 2):
            with self.budget.lock, self._board_lock:
                board = self.state.get("board", [])
                entries = claims.current_claims(board, task["id"], self.state.get("requirements_revision", 0),
                                                self.store.workspace) if self.config.board else []
                retained = [e for e in entries if e["status"] == "confirmed" and e["text"] in answer]
                pending = [e for e in entries if e not in retained]
                versions = {e["id"]: e["version"] for e in entries}
                sources = [{"entry_id": e["id"], "claim": e["text"], "source_index": i, "version": e["version"],
                            **({"depends_on_entries": e["depends_on_entries"]} if e.get("depends_on_entries") else {}),
                            **{k: src[k] for k in ("url", "artifact_hashes") if k in src}}
                           for e in pending for i, src in enumerate(claims.sources(e))]
            if attachment_problems and not pending:
                return False, []
            brief = self._board_brief(task)
            context = json.dumps({"task": task["goal"], "goals_above": brief["goals_above"],
                                  "requirements": self.state.get("corrections", []),
                                  "subtask_results": brief["subtask_results"],
                                  "result_to_check": answer, "files": files,
                                  **({"proposal": {"entry_id": proposal["id"], "author": proposal["author"],
                                                   "coverage": proposal["coverage"], "comments": proposal.get("comments", []),
                                                   "references": [{"id": i, "text": board[i-1]["text"][:1000]}
                                                                  for i in proposal.get("entry_ids", [])]},
                                      "peer_answers": brief.get("peer_questions", [])}
                                     if proposal else {}),
                                  **({"attached_sources": sources} if sources else {}),
                                  **({"already_needs_repair": attachment_problems} if attachment_problems else {}),
                                  **({"previously_confirmed": [e["text"] for e in retained]} if retained else {}),
                                  **({"problems_found_last_time": task["last_problems"]}
                                     if task.get("last_problems") else {})}, ensure_ascii=False)
            revision = self.state.get("requirements_revision", 0)
            key = f"v:{task['id']}:{task['attempts']}" + (f":rev{revision}" if revision else "")
            if proposal:
                key += f":proposal{proposal['id']}"
            key += "" if round_no == 1 else "#2"
            if proposal:
                proposal["reviewer"] = key
            instruction = VERIFY_RULES.format(how=VERIFY_HOW.get(kind, VERIFY_HOW["check"])) + retry_note
            if proposal:
                instruction += (" Decide whether this exact proposal completes the whole user goal. Check the "
                                "claimed coverage, linked entries, outstanding objections and peer answers. "
                                "For a concrete remaining gap, request the appropriate specialist via ask_peer "
                                "or return PROBLEMS naming the unmet requirement. A VERIFIED verdict adopts "
                                "the proposal as the result of the run.")
            if entries:
                instruction += (" Check the complete answer. previously_confirmed claims already have independent "
                                "evidence: reuse those verdicts without reopening their sources. For each "
                                "claim in attached_sources return checked_claims with its entry_id, exact claim, "
                                "verdict confirmed or disputed, reason and evidence from YOUR observations. "
                                "Include supported claims even when returning PROBLEMS. For code rerun run_artifact.")
            if attachment_problems:
                instruction += (" This draft is already queued for repair of the listed attachments. "
                                "Review each claim in attached_sources now and record its grounded verdict.")
            try:
                avoid = list(task.get("tried_families", []))
                if proposal:
                    family = self.state["records"].get(proposal["author"], {}).get("family")
                    if family and family not in avoid:
                        avoid.append(family)
                verdict = self._worker("independent checker", instruction, context, key, read_only=True,
                                       avoid_families=avoid or None,
                                       max_failures=1, hints=checker_hints(kind))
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
            accepted = bool(re.match(r"^VERIFIED(?:\s|:|$)", text, re.I))
            with self.budget.lock, self._board_lock:
                findings = claims.review_claims(board, pending, versions, record, key, kind, self.store.workspace,
                                                files, accepted)
                if findings:
                    return False, findings
                if attachment_problems and accepted:
                    # These receipts survive repair. Only a complete draft can pass whole-task verification.
                    return False, []
            if not accepted:
                body = text.split(":", 1)[1] if text.upper().startswith("PROBLEMS:") else text
                problems = [line.strip(" -•\t") for line in body.splitlines() if line.strip()]
                if kind == "research" and problems:
                    findings = research_findings(record, answer, problems, goal=task["goal"], root=self.store.workspace)
                    if findings:
                        return False, findings
                    self.store.event("verdict_without_evidence", task=task["id"], round=round_no,
                                     problems=["Research rejection has no claim and supporting source excerpt"])
                    if round_no == 2:
                        return None
                    retry_note = ("\nThe previous rejection lacked valid evidence. Open the cited URLs "
                                  "and return a supported verdict using the specified format.")
                    continue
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
            with self._board_lock:
                valid = [e for e in retained if e["status"] == "confirmed" and e["version"] == versions[e["id"]]]
                combined = claims.retained_record(record, valid, self.state["records"]) if valid else record
                errors = evidence_errors(combined, required_kind, answer, self.store.workspace, files) if required_kind in EVIDENCE_KINDS else []
                errors.extend(f"Missing independent verdict for claim #{e['id']}: {e['text']}" for e in entries
                              if e["status"] != "confirmed" or (e in pending and e["receipt"]["checker"] != key))
            if any(c.get("verdict") == "disputed" for c in (record.get("outcome") or {}).get("checked_claims", [])):
                errors.append("A disputed claim requires a grounded PROBLEMS verdict")
            if errors:
                self.store.event("verdict_without_evidence", task=task["id"], round=round_no, problems=errors)
                if round_no == 2:
                    if required_kind == "research":
                        if not cited_urls(answer):
                            return False, research_findings(record, answer, [], goal=task["goal"], root=self.store.workspace)
                        return None
                    return False, errors
                retry_note = "\nPrevious acceptance lacked valid evidence. Gather it and supply checked_claims."
                continue
            if self.config.board and kind in ("research", "build") and not entries:
                available = observations(record)
                for decision in (record.get("outcome") or {}).get("checked_claims", []):
                    attachments = claims.review_sources(decision, available, self.store.workspace)
                    if not attachments:
                        continue
                    with self.budget.lock, self._board_lock:
                        number = self._publish_claim(task, key, decision["claim"], attachments)
                        entry = self.state["board"][number - 1]
                        claims.review_claims(self.state["board"], [entry], {number: entry["version"]},
                                             record, key, kind, self.store.workspace, files, accepted)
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
        with self._board_lock:
            task["suspected_dead"] = reason
            task["status"] = "needed"
        task["notes"].append(f"Another agent reported this impossible: {reason} — Check it yourself before "
                             "agreeing: install missing packages with pip, try another way. Confirm dead_end "
                             "only if it truly cannot be done here; otherwise do the task.")
        self.store.event("dead_end_suspected", task=task["id"], reason=reason[:400])

    def _on_split(self, task, outcome, key, record):
        # Validate the whole proposed graph before touching the shared board.
        try:
            action = Action.model_validate(outcome)
        except ValueError as exc:
            return self._attempt_failed(task, f"Invalid split: {exc}")
        if task.get("question_entry"):
            return self._attempt_failed(task, "Answer the focused peer question directly")
        if task.get("cells"):
            return self._attempt_failed(task, "This task's cells were set by the request; find them, do not split")
        if task["depth"] >= MAX_DEPTH:
            return self._attempt_failed(task, f"Depth {MAX_DEPTH} reached; finish this task without splitting")
        if task["children"]:
            return self._attempt_failed(task, "Already split: integrate or repair existing subtasks")
        if task["depends_on"]:
            return self._attempt_failed(task, "This task combines its dependencies' results: read "
                                              "them with read_task_result and finish, do not split")
        tasks = self._tasks()
        ids = {spec.id: f"{task['id']}.{spec.id}" for spec in action.subtasks}
        with self._board_lock:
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
                             "answer explaining why, and checked_claims with the span_ids that say it. "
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
            with self._board_lock:
                task["unresolved_conflict"] = True
            return self._attempt_failed(task, "No evidence-backed majority; keep both alternatives unresolved")
        # A minority finding is evidence to retain, not an impossible task.
        with self._board_lock:
            task.pop("unresolved_conflict", None)
            task.setdefault("resolutions", []).append({"between": [a, b], "winner": winner})
            task["notes"].append(f"Evidence-backed majority supports {winner}; explain the disagreement when integrating.")
            task["status"] = "needed"

    # --------------------------------------------------------------- memory
    def _note_kind(self, task: dict, success: bool):
        """Response thresholds: a family's record per kind of work is what
        makes it asked first (or last) for that kind next time."""
        with self._board_lock:
            self._note_kind_locked(task, success)

    def _note_kind_locked(self, task: dict, success: bool):
        family = (task.get("tried_families") or [None])[-1]
        if family:
            stats = self.state.setdefault("kind_stats", {}).setdefault(f"swarm-{task.get('work_kind') or task['kind']}", {})
            entry = stats.setdefault(family, {"ok": 0, "fail": 0})
            entry["ok" if success else "fail"] += 1
            used = self.state.setdefault("families_used", {}).setdefault(f"swarm-{task.get('work_kind') or task['kind']}", [])
            if family not in used:
                used.append(family)
