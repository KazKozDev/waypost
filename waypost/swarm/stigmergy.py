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

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import re

from .models import QuorumVote

# Safety net only.
MAX_DEPTH = 3
MAX_ATTEMPTS = 3
STALE_STEPS = 3
QUORUM = 3
KINDS = ("build", "check", "research", "analyze", "write", "decide")
MAX_VERIFY_FAILS = 2
_PASSTHROUGH = ("RunInterrupted", "BudgetExceeded")

AGENT_RULES = (
    "You are one agent of a swarm. There are no meetings: the board shows what is done, claimed and "
    "dead — never redo done work; reuse its results and files. For YOUR task choose exactly one:\n"
    "- kind=final: you did it. answer = the result itself, as readable text for a person (markdown is "
    "fine; never JSON), in the SAME LANGUAGE as the task — the text, the answer with its sources, the "
    "numbers, what the files do. PROVE it, never claim it: facts — cite the sources you actually opened "
    "(web_search, fetch_url), never your memory; numbers — compute them (run_python); code — run it and "
    "its tests; text — meet every requirement of the task (length, tone, points). Set work_kind to what "
    "you did (research/analyze/write/decide/build). An independent agent will check your proof.\n"
    "- kind=split: ONLY after a previous attempt showed the task is too big for one agent (see your "
    "notes): 2-6 subtasks (id, goal, kind of build/research/analyze/write/decide/check, depends_on). Your "
    "first attempt must do the task itself.\n"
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
    "with PROBLEMS: followed by one problem per line."
)
# Kinds whose check is meaningless without gathered evidence.
EVIDENCE_KINDS = ("research", "analyze")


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


def _looks_like_json(text: str) -> bool:
    text = text.strip()
    if not text or text[0] not in "{[":
        return False
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


def _fingerprint(goal: str) -> str:
    words = re.findall(r"\w+", goal.lower())
    return hashlib.sha256(" ".join(words).encode()).hexdigest()[:16]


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
        fp = _fingerprint(goal)
        # A follow-up repeated word for word asks for the work again, not
        # for the old answer.
        twin = None if fresh else next(
            (t for t in tasks.values() if t["fp"] == fp and t["status"] in ("done", "dead_end")), None)
        task = {"id": tid, "goal": goal, "kind": kind if kind in KINDS or kind == "auto" else "build",
                "parent": parent,
                "depends_on": list(depends_on), "depth": depth, "fp": fp, "status": "needed",
                "attempts": 0, "notes": [], "children": [], "result": "", "files": [], "verified": False}
        if twin:
            # Solved (or proven impossible) before: take that mark, not the work.
            task.update(status=twin["status"], result=twin["result"], files=twin["files"],
                        verified=twin["verified"], reused=twin["id"])
            self.store.event("task_reused", task=tid, twin=twin["id"], status=twin["status"])
        else:
            ancestors, up = set(), parent
            while up:
                ancestors.add(up)
                up = tasks[up].get("parent")
            busy = next((t for t in tasks.values() if t["fp"] == fp and t["id"] != tid
                         and t["id"] not in ancestors
                         and t["status"] in ("needed", "claimed", "waiting")), None)
            if busy:
                # Someone already has this work: wait for it and take its result.
                task["depends_on"].append(busy["id"])
                task["twin"] = busy["id"]
        tasks[tid] = task
        self.store.event("task_posted", task=tid, goal=goal[:300], work_kind=task["kind"], parent=parent,
                         depends_on=list(depends_on), status=task["status"])
        return task

    def _ready_tasks(self) -> list[dict]:
        tasks = self._tasks()
        finished = {tid for tid, t in tasks.items() if t["status"] in ("done", "dead_end")}
        ready = []
        for t in tasks.values():
            if t["status"] != "needed":
                continue
            # A dependency on a twin still being worked on waits for it.
            if all(dep in finished or dep not in tasks for dep in t["depends_on"]):
                ready.append(t)
        return sorted(ready, key=lambda t: -t["depth"])  # leaves first

    def _wake_parents(self):
        """A parent waiting on its subtasks is needed again when all of them
        are finished: its agent integrates their results."""
        tasks = self._tasks()
        for t in tasks.values():
            if t["status"] == "waiting" and all(tasks[c]["status"] in ("done", "dead_end") for c in t["children"]):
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
        if goal is None or goal["status"] not in ("done", "dead_end"):
            self.state.setdefault("corrections", []).append(text)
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
        if goal["status"] in ("done", "dead_end"):
            self._swarm_finish(goal)
            return
        ready = self._ready_tasks()
        marks_before = json.dumps({tid: t["status"] for tid, t in tasks.items()}, sort_keys=True)
        if ready:
            batch = ready[: max(1, self.config.concurrency)]
            with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                futures = [pool.submit(self._swarm_work, t) for t in batch]
                errors = []
                for future in as_completed(futures):
                    try:
                        future.result()
                    except Exception as exc:  # noqa: BLE001
                        errors.append(exc)
            if errors:
                raise errors[0]
        marks_after = json.dumps({tid: t["status"] for tid, t in tasks.items()}, sort_keys=True)
        if marks_after == marks_before:
            stale = self.state["swarm_stale"] = self.state.get("swarm_stale", 0) + 1
            if stale >= STALE_STEPS:
                self._swarm_finish(goal, reason=f"{stale} steps without a single mark changing")
        else:
            self.state["swarm_stale"] = 0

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
        if reason:
            self._finish_best_effort(reason)
        else:
            self.state["status"] = "completed"
            self.store.event("swarm_done", goal_status=goal["status"], verified=goal["verified"])
        if self.state["status"] == "completed":
            # In the event log, so every answer of the conversation stays in
            # the transcript, not only the latest one.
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
        tasks = self._tasks()
        chain, parent = [], task.get("parent")
        while parent:
            chain.append(tasks[parent]["goal"][:500])
            parent = tasks[parent].get("parent")
        brief = {
            "your_task": {"id": task["id"], "goal": task["goal"], "kind": task["kind"]},
            "goals_above": chain,
            "subtask_results": [{"id": c, "status": tasks[c]["status"], "result": tasks[c]["result"][:4000],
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
        if twin and twin["status"] in ("done", "dead_end"):
            task.update(status=twin["status"], result=twin["result"], files=twin["files"],
                        verified=twin["verified"], reused=twin["id"])
            self.store.event("task_reused", task=task["id"], twin=twin["id"], status=twin["status"])
            return
        task["status"] = "claimed"
        task["attempts"] += 1
        key = f"t:{task['id']}:{task['attempts']}"
        self.store.event("task_claimed", task=task["id"], attempt=task["attempts"], work_kind=task["kind"])
        avoid = self._poor_families(f"swarm-{task['kind']}") + task.get("tried_families", [])
        try:
            # Whoever is near tries first; the heavy load goes to the strong:
            # a first attempt may run on a mid-size model, a retry after a
            # failure asks for a large one.
            answer = self._worker(f"swarm agent ({task['kind']})", AGENT_RULES,
                                  json.dumps(self._board_brief(task), ensure_ascii=False), key,
                                  avoid_families=avoid or None,
                                  tier_hint="M" if task["attempts"] == 1 else "L")
        except Exception as exc:  # noqa: BLE001
            if type(exc).__name__ in _PASSTHROUGH:
                task["status"] = "needed"
                raise
            return self._attempt_failed(task, f"{type(exc).__name__}: {str(exc)[:300]}")
        record = self.state["records"].get(key, {})
        if record.get("family"):
            task.setdefault("tried_families", []).append(record["family"])
        outcome = record.get("outcome") or {"kind": "final", "answer": answer}
        if str(answer).startswith("STUCK:"):
            return self._attempt_failed(task, answer)
        getattr(self, f"_on_{outcome['kind']}")(task, outcome, key, record)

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

    def _ran_ok(self, record: dict) -> bool:
        """The environment's word: did this attempt run code successfully?"""
        history = record.get("history", [])
        for i, item in enumerate(history):
            action = item.get("action") or {}
            if action.get("tool") == "run_python" and i + 1 < len(history):
                try:
                    if json.loads(history[i + 1].get("observation", "{}")).get("exit_code") == 0:
                        return True
                except (TypeError, ValueError):
                    continue
        return False

    # ------------------------------------------------------------ outcomes
    def _on_final(self, task, outcome, key, record):
        files = self._artifacts_for(key)
        answer = str(outcome.get("answer", ""))
        if _looks_cut_off(answer) and task["attempts"] < MAX_ATTEMPTS:
            # Half an answer is not an answer, whatever a checker would say.
            task["notes"].append("Your answer was cut off or contained internal markers (like 【 or †). Give "
                                 "the COMPLETE result as clean readable text.")
            task["status"] = "needed"
            self.store.event("answer_cut_off", task=task["id"])
            return
        if _looks_like_json(answer) and task["attempts"] < MAX_ATTEMPTS:
            # A person reads the result: a JSON dump is not an answer.
            task["notes"].append("Your answer was JSON. Give the result as readable text for a person, in the "
                                 "language of the task (put code in files or code blocks).")
            task["status"] = "needed"
            self.store.event("answer_not_readable", task=task["id"])
            return
        wrote_code = any(f.endswith(".py") for f in files)
        kind = outcome.get("work_kind") or task["kind"]
        if kind in ("auto", None):
            kind = "build" if wrote_code else "write"
        verified = self._ran_ok(record)
        if kind == "build" or wrote_code:
            # The environment is the checker: code counts once it ran.
            if self.config.allow_python and wrote_code and not verified and task["attempts"] < 2:
                task["notes"].append("You wrote code but did not run it. Run it and its tests with run_python, "
                                     "then finish with the real output.")
                task["status"] = "needed"
                self.store.event("task_unverified", task=task["id"])
                return
        elif kind in VERIFY_HOW:
            check = self._verify(task, kind, answer, files)
            if check is not None:
                ok, problems = check
                if not ok:
                    task["verify_fails"] = task.get("verify_fails", 0) + 1
                    self.store.event("verify_failed", task=task["id"], work_kind=kind, problems=problems[:6])
                    incomplete = any(w in " ".join(problems).lower() for w in
                                     ("truncat", "incomplete", "cut off", "обрез", "не законч", "неполн"))
                    if task["verify_fails"] < MAX_VERIFY_FAILS or (incomplete and task["attempts"] < MAX_ATTEMPTS):
                        task["notes"].append("An independent checker found problems — fix them:\n- "
                                             + "\n- ".join(problems[:8]))
                        task["status"] = "needed"
                        return
                    answer += "\n\n---\nNot confirmed by verification:\n" + "\n".join("- " + p for p in problems[:8])
                verified = ok
        task.update(status="done", result=answer, files=files, verified=verified, work_kind=kind)
        self.store.event("mark_done", task=task["id"], verified=verified, files=files, work_kind=kind)
        self._post("fact", f"{task['id']} done{' (run ok)' if verified else ''}: {task['result'][:200]}", task["id"])
        self._note_kind(task, success=True)

    def _verify(self, task: dict, kind: str, answer: str, files: list[str]):
        """A second agent, on another model, checks the result with outside
        evidence. Returns (ok, problems), or None when no checker could be
        reached — a missing checker does not block the work."""
        context = json.dumps({"task": task["goal"], "goals_above": self._board_brief(task)["goals_above"],
                              "result_to_check": answer[:12000], "files": files}, ensure_ascii=False)
        text = ""
        for round_no in (1, 2):
            key = f"v:{task['id']}:{task['attempts']}" + ("" if round_no == 1 else "#2")
            instruction = VERIFY_RULES.format(how=VERIFY_HOW[kind])
            if round_no == 2:
                instruction += ("\nYour previous verdict was thrown away: you gathered no evidence. Open the "
                                "sources / compute the numbers with your tools this time.")
            try:
                verdict = self._worker("independent checker", instruction, context, key, read_only=True,
                                       avoid_families=task.get("tried_families") or None,
                                       max_failures=1, tier_hint="M")
            except Exception as exc:  # noqa: BLE001
                if type(exc).__name__ in _PASSTHROUGH:
                    raise
                self.store.event("verify_unavailable", task=task["id"], error=str(exc)[:200])
                return None
            text = str(verdict).strip()
            used_tools = any((h.get("action") or {}).get("kind") == "tool"
                             for h in self.state["records"].get(key, {}).get("history", []))
            if used_tools or kind not in EVIDENCE_KINDS:
                break
            # A verdict on facts or numbers without evidence is not evidence.
            self.store.event("verdict_without_evidence", task=task["id"], round=round_no)
        else:
            self.store.event("verify_unavailable", task=task["id"], error="checker gathered no evidence")
            return None
        if text.upper().startswith("VERIFIED"):
            self.store.event("verified", task=task["id"], work_kind=kind)
            return True, []
        body = text.split(":", 1)[1] if text.upper().startswith("PROBLEMS") else text
        problems = [line.strip(" -•\t") for line in body.splitlines() if line.strip(" -•\t")]
        return False, problems or [text[:300]]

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
        subtasks = outcome.get("subtasks") or []
        if task["attempts"] < 2:
            # An ant recruits only after it failed to carry the load alone.
            # First attempt: do it yourself; what you made stays on disk.
            task["notes"].append("You split on your first attempt. Do the task yourself first; you may split "
                                 "only if an attempt shows it is really too big for one agent. Files you "
                                 "already wrote: " + ", ".join(self._artifacts_for(key)[:10]))
            task["status"] = "needed"
            self.store.event("split_refused", task=task["id"], reason="first attempt")
            return
        if task["depth"] >= MAX_DEPTH:
            task["notes"].append(f"Do not split further (depth {MAX_DEPTH} reached): do the task yourself.")
            task["status"] = "needed"
            return
        tasks = self._tasks()
        ids = {}
        for spec in subtasks[:6]:
            tid = f"{task['id']}.{spec['id']}"[:120]
            ids[spec["id"]] = tid
        for spec in subtasks[:6]:
            deps = [ids.get(d, d) for d in spec.get("depends_on", [])]
            if ids[spec["id"]] not in tasks:
                self._new_task(ids[spec["id"]], spec["goal"], spec.get("kind", "build"), parent=task["id"],
                               depends_on=deps, depth=task["depth"] + 1)
            task["children"].append(ids[spec["id"]])
        task["status"] = "waiting"
        self.store.event("task_split", task=task["id"], children=task["children"])

    def _on_conflict(self, task, outcome, key, record):
        """Bees choose by quorum only when there are rival options."""
        tasks = self._tasks()
        a, b = (outcome.get("between") or [None, None])[:2]
        if a not in tasks or b not in tasks:
            task["notes"].append("conflict named unknown subtasks; integrate or report instead")
            task["status"] = "needed"
            return
        brief = {"question": outcome.get("answer", ""), a: tasks[a]["result"][:4000], b: tasks[b]["result"][:4000],
                 "files": {a: tasks[a]["files"], b: tasks[b]["files"]}}
        votes = self._collective(f"quorum:{task['id']}", "Two results contradict. Check independently (read "
                                 f"files, run code if useful) which is right. winner = {a} or {b}.",
                                 json.dumps(brief, ensure_ascii=False), QuorumVote, width=QUORUM)
        tally = [v.winner for v, _ in votes if v.winner in (a, b)]
        winner = max((a, b), key=tally.count) if tally else a
        loser = b if winner == a else a
        self.store.event("quorum", task=task["id"], between=[a, b], votes=tally, winner=winner)
        self._mark_dead(tasks[loser], f"lost the quorum to {winner}: "
                        + "; ".join(v.why for v, _ in votes if v.winner == winner)[:300])
        task["notes"].append(f"Quorum: {winner} is right, {loser} is wrong. Integrate with that.")
        task["status"] = "needed"

    # --------------------------------------------------------------- memory
    def _note_kind(self, task: dict, success: bool):
        """Response thresholds: a family's record per kind of work is what
        makes it asked first (or last) for that kind next time."""
        family = (task.get("tried_families") or [None])[-1]
        if family:
            stats = self.state.setdefault("kind_stats", {}).setdefault(f"swarm-{task['kind']}", {})
            entry = stats.setdefault(family, {"ok": 0, "fail": 0})
            entry["ok" if success else "fail"] += 1
            used = self.state.setdefault("families_used", {}).setdefault(f"swarm-{task['kind']}", [])
            if family not in used:
                used.append(family)
