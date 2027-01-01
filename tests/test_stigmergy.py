"""Swarm v3: stigmergy — marks on the board, no meetings, no duplicate work."""
import json

import pytest

from waypost.swarm import SwarmConfig, SwarmEngine
from waypost.swarm.llm import Answer


def final(text="done"):
    return {"kind": "final", "answer": text}


def split(*subtasks):
    specs = []
    for s in subtasks:
        sid, _, dep = s.partition("<")
        specs.append({"id": sid, "goal": f"goal of {sid}", "kind": "write",
                      "depends_on": [dep] if dep else []})
    return {"kind": "split", "subtasks": specs}


def twice(tid, spec):
    """First attempt's split is refused (do it yourself first); the second
    attempt may split."""
    return {f"t:{tid}:1": [spec], f"t:{tid}:2": [spec]}


def dead(reason):
    return {"kind": "dead_end", "answer": reason}


def write(path, content="print(1)"):
    return {"kind": "tool", "tool": "write_file", "arguments": {"path": path, "content": content}}


RUN = {"kind": "tool", "tool": "run_python", "arguments": {"code": "print(1)"}}


class Script:
    FAMILIES = {"": "llama", "#2": "qwen", "#3": "gemma"}

    def __init__(self, script):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls = []
        self.prompts = {}
        self.systems = {}

    def factory(self, config, budget, store):
        self.budget = budget
        return self

    def ask(self, role, system, prompt, schema=None, avoid_families=None, tier_hint=None,
            prefer_model=None, **hints):
        self.calls.append(role)
        self.hints = getattr(self, "hints", {})
        self.hints[role] = hints
        self.systems[role] = system
        self.tiers = getattr(self, "tiers", {})
        self.tiers[role] = tier_hint
        self.preferred = getattr(self, "preferred", [])
        self.preferred.append((role, prefer_model))
        self.prompts.setdefault(role, []).append(prompt)
        if not self.script.get(role):
            raise KeyError(role)
        value = self.script[role].pop(0)
        if isinstance(value, Exception):
            raise value
        self.budget.reserve()
        suffix = role[role.index("#"):] if "#" in role else ""
        family = self.FAMILIES.get(suffix)
        return Answer(json.dumps(value), family, f"prov/{family}-model")


@pytest.fixture(autouse=True)
def _run_python_ok(monkeypatch):
    """The sandbox has its own tests; here a run just succeeds."""
    from waypost.swarm.tools import WorkspaceTools
    monkeypatch.setattr(WorkspaceTools, "_python", lambda self, code, timeout: json.dumps(
        {"exit_code": 0, "timed_out": False, "output": "1\n", "truncated": False}))


def evidence_verdict(excerpt, obs="obs-1"):
    return {"kind":"final","answer":"VERIFIED","checked_claims":[
        {"claim":"Checked against the source or execution", "evidence":[{"observation_id":obs,"excerpt":excerpt}]}]}

PAGE = "330 m, opened in 1889"  # what every fetched page says here


def page_verdict(text=PAGE, span=0):
    """A checker's verdict citing a span of a fetched page: the system copies the text."""
    from waypost.swarm.documents import doc_id_of
    return {"kind":"final","answer":"VERIFIED","checked_claims":[
        {"claim":"Checked against the source", "evidence":[{"span_ids":[f"{doc_id_of(text)}:s{span}"]}]}]}


@pytest.fixture(autouse=True)
def _fake_source(monkeypatch, request):
    if request.node.name.startswith("test_fetch_url_"):
        return
    from waypost.swarm.tools import WorkspaceTools
    monkeypatch.setattr(WorkspaceTools,"_fetch_url",lambda self,url,offset=0: json.dumps(
        {"url":url,"status":200,"content":PAGE}))


def run(tmp_path, script, **config):
    backend = Script(script)
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", **config), backend.factory).run("Task")
    events = [json.loads(l) for l in (tmp_path / "events.jsonl").read_text().splitlines()]
    return state, backend, events


def test_a_simple_task_is_one_agent_and_an_independent_check(tmp_path):
    state, backend, events = run(tmp_path, {"t:goal:1": [final("42")], "v:goal:1": [final("VERIFIED")]})
    assert state["status"] == "completed" and state["draft"] == "42"
    assert state["calls"] == 2 and backend.calls == ["t:goal:1", "v:goal:1"]


def test_an_impossibility_is_partial_not_success(tmp_path):
    state, backend, events = run(tmp_path, {"t:goal:1": [dead("no DNS")], "t:goal:2": [dead("confirmed: no DNS")]})
    assert state["status"] == "partial" and state["calls"] == 2
    assert "confirmed: no DNS" in state["draft"]


def test_a_false_alarm_is_overturned_by_the_second_agent(tmp_path):
    state, backend, events = run(tmp_path, {
        "t:goal:1": [dead("missing information")], "t:goal:2": [final("Found the requested information")],
        "v:goal:2": [final("VERIFIED")]})
    assert state["tasks"]["goal"]["status"] == "done"
    assert any(e["event"] == "dead_end_suspected" for e in events)


def test_code_counts_as_done_only_after_the_checker_runs_the_artifact(tmp_path):
    state, backend, events = run(tmp_path, {
        "t:goal:1": [write("game.py"), final("written")],
        "v:goal:1": [{"kind": "tool", "tool": "run_artifact", "arguments": {"path": "artifacts/t/goal/1/game.py"}},
                     evidence_verdict("1") ]})
    assert state["status"] == "completed" and state["tasks"]["goal"]["verified"]
    assert "game.py" in state["draft"]
    assert "Not verified by running" not in state["draft"]


def test_a_choice_accepted_with_code_nobody_ran_says_so(tmp_path):
    state, backend, events = run(tmp_path, {
        "t:goal:1": [write("pick.py"), {"kind": "final", "answer": "Choose B", "work_kind": "decide"}],
        "v:goal:1": [final("VERIFIED")]})
    assert state["status"] == "completed" and state["tasks"]["goal"]["work_kind"] == "decide"
    assert "Not verified by running: artifacts/t/goal/1/pick.py" in state["draft"]


def test_one_rule_chooses_how_a_finish_and_a_proposal_are_checked():
    from waypost.swarm.stigmergy import StigmergyMixin
    kind = StigmergyMixin._check_kind
    code = ["artifacts/t/goal/1/app.py"]
    assert kind("auto", "write", code) == kind("auto", None, code) == "build"
    assert kind("auto", "decide", code) == "decide"  # its helper program is disclosed if never run
    assert kind("auto", "write", []) == kind("auto", None, []) == "write"
    assert kind("build", "research", []) == "research" and kind("build", "research", code) == "build"
    assert kind("research", "write", code) == "research"


def test_the_agent_splits_and_then_integrates_its_subtasks(tmp_path):
    state, backend, events = run(tmp_path, {
        "t:goal:1": [split("a", "b<a")],
        "t:goal.a:1": [final("A result")], "v:goal.a:1": [final("VERIFIED")],
        "t:goal.b:1": [final("B result")], "v:goal.b:1": [final("VERIFIED")],
        "t:goal:2": [final("A+B integrated")], "v:goal:2": [final("VERIFIED")]})
    assert state["status"] == "completed" and state["draft"] == "A+B integrated"
    assert [e["task"] for e in events if e["event"] == "mark_done"] == ["goal.a", "goal.b", "goal"]


def test_identical_independent_work_reuses_accepted_result(tmp_path):
    same = {"kind":"split", "subtasks":[
        {"id":"x", "goal":"Write a paragraph", "kind":"write"},
        {"id":"y", "goal":"write a paragraph", "kind":"write"}]}
    state, backend, events = run(tmp_path, {
        "t:goal:1":[same], "t:goal.x:1":[final("Paragraph")], "v:goal.x:1":[final("VERIFIED")],
        "t:goal:2":[final("Integrated")], "v:goal:2":[final("VERIFIED")]})
    assert state["status"] == "completed"
    assert "t:goal.y:1" not in backend.calls
    assert state["tasks"]["goal.y"]["reused"] == "goal.x"


def test_a_duplicate_source_waits_for_its_twin_and_takes_its_checked_facts(tmp_path):
    same = {"kind": "split", "subtasks": [
        {"id": "x", "goal": "Find the height of the Eiffel Tower", "kind": "research"},
        {"id": "y", "goal": "find the height of the Eiffel tower", "kind": "research"}]}
    state, backend, events = run(tmp_path, {
        "t:goal:1": [same],
        "t:goal.x:1": [final_kind("330 m [https://example.org/eiffel]", "research")],
        "v:goal.x:1": [LOOK, page_verdict()],
        "t:goal:2": [final("330 m")], "v:goal:2": [final("VERIFIED")]})
    assert state["status"] == "completed"
    assert not any(c.startswith("t:goal.y") for c in backend.calls)
    assert state["tasks"]["goal.y"]["reused"] == "goal.x"
    assert state["tasks"]["goal.y"]["depends_on"] == []


def test_waiting_for_a_twin_does_not_make_a_source_a_combining_task(tmp_path):
    from waypost.swarm.llm import Budget
    engine = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", memory=False))
    engine.state = {"tasks": {}, "records": {}, "round": 1, "calls": 0, "board": []}
    engine.budget = Budget(engine.config, engine.state, engine.store)
    goal = engine._new_task("goal", "compare two coins", kind="auto")
    first = engine._new_task("goal.a", "Find the current price", kind="research", parent="goal", depth=1)
    second = engine._new_task("goal.b", "find the current price", kind="research", parent="goal", depth=1)
    goal.update(children=["goal.a", "goal.b"], status="waiting")
    assert second["twin"] == first["id"] and second["depends_on"] == []
    assert engine._is_source_work(second) and engine._may_split(second)
    assert [t["id"] for t in engine._ready_tasks()] == ["goal.a"]  # goal.b waits for its twin
    # The same words under another goal are another question.
    for branch in ("goal.btc", "goal.eth"):
        engine._new_task(branch, f"report on {branch}", kind="write", parent="goal", depth=1)
    btc = engine._new_task("goal.btc.p", "Find the current price", kind="research", parent="goal.btc", depth=2)
    eth = engine._new_task("goal.eth.p", "Find the current price", kind="research", parent="goal.eth", depth=2)
    assert "twin" not in btc and "twin" not in eth and btc["fp"] != eth["fp"]


def test_a_checker_cannot_open_work_on_the_task_it_checks(tmp_path):
    ask = {"kind": "tool", "tool": "ask_peer", "arguments": {"kind": "research", "question": "Is it 42?"}}
    propose = {"kind": "tool", "tool": "propose_finish", "arguments": {
        "answer": "43", "coverage": "all", "work_kind": "write"}}
    state, backend, events = run(tmp_path, {
        "t:goal:1": [final("42")], "v:goal:1": [ask, propose, final("VERIFIED")]})
    assert state["status"] == "completed" and state["draft"] == "42"
    assert list(state["tasks"]) == ["goal"] and state["tasks"]["goal"]["attempts"] == 1
    assert not [e for e in state["board"] if e["kind"] in ("question", "proposal")]
    refusals = [h["observation"] for h in state["records"]["v:goal:1"]["history"] if "observation" in h]
    assert all("not available to an independent checker" in r for r in refusals)


def test_a_pause_for_answers_does_not_count_as_a_failed_attempt(tmp_path):
    from waypost.swarm.llm import Budget
    engine = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", memory=False))
    engine.state = {"tasks": {}, "records": {}, "round": 1, "calls": 0, "board": []}
    engine.budget = Budget(engine.config, engine.state, engine.store)
    task = engine._new_task("goal", "Task", kind="write")
    task.update(attempts=3, free_attempts=1)
    engine._attempt_failed(task, "rejected")
    assert task["status"] == "needed" and not task.get("gave_up")
    task["attempts"] = 4
    engine._attempt_failed(task, "rejected again")
    assert task["status"] == "dead_end" and task["gave_up"]


def test_dead_dependency_blocks_consumers(tmp_path):
    state, backend, events = run(tmp_path, {
        "t:goal:1":[split("a", "b<a")],
        "t:goal.a:1":[dead("no network")], "t:goal.a:2":[dead("confirmed")],
        "t:goal:2":[final("Could not finish")], "v:goal:2":[final("PROBLEMS: missing result")],
        "t:goal:3":[final("Still missing")], "v:goal:3":[final("PROBLEMS: missing result")]})
    assert state["tasks"]["goal.b"]["status"] == "blocked"
    assert "t:goal.b:1" not in backend.calls and state["status"] == "partial"


def test_evidence_majority_keeps_both_original_results(tmp_path):
    from waypost.swarm.llm import Budget
    engine = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", memory=False))
    engine.state = {"tasks":{}, "records":{}, "round":1, "calls":0, "board":[]}
    engine.budget = Budget(engine.config, engine.state, engine.store)
    parent = engine._new_task("goal", "choose", kind="write")
    parent.update(children=["a","b"], attempts=1)
    for tid in ("a","b"):
        engine._new_task(tid, tid, kind="analyze").update(status="done",result="42",verified=True)
    def worker(role, instruction, context, key, **kwargs):
        engine.state["records"][key] = {
            "family": key, "history":[{"action":{"tool":"run_python"}},
                {"observation_id":"obs-1", "observation":json.dumps({"exit_code":0,"output":"42"})}],
            "outcome":{**evidence_verdict("42"), "winner":"b"}}
        return "checked"
    engine._worker = worker
    engine._on_conflict(parent,{"between":["a","b"]},"",{})
    assert parent["resolutions"][-1]["winner"] == "b"
    assert engine.state["tasks"]["a"]["status"] == "done"


def test_no_quorum_without_a_conflict(tmp_path):
    state, backend, events = run(tmp_path, {
        "t:goal:1": [split("a", "b")],
        "t:goal.a:1": [final("A")], "v:goal.a:1": [final("VERIFIED")],
        "t:goal.b:1": [final("B")], "v:goal.b:1": [final("VERIFIED")],
        "t:goal:2": [final("A and B")], "v:goal:2": [final("VERIFIED")]})
    assert state["status"] == "completed"
    assert not any(c.startswith("q:") for c in backend.calls)


def test_an_agent_that_keeps_getting_stuck_gives_the_task_up(tmp_path):
    stuck = [{"kind": "tool", "tool": "list_files", "arguments": {}}] * 7
    state, backend, events = run(tmp_path, {
        "t:goal:1": list(stuck), "t:goal:2": list(stuck), "t:goal:3": list(stuck)})
    assert state["tasks"]["goal"]["status"] == "dead_end"
    assert "gave up after 3 attempts" in state["tasks"]["goal"]["result"]
    assert state["status"] == "partial"


CHECKER_STUCK = [{"kind": "tool", "tool": "list_files", "arguments": {}}] * 7


def test_a_stuck_checker_is_replaced_not_counted_as_a_rejection(tmp_path):
    """Live: a checker spent 97 calls, got stuck, and its STUCK note was
    filed as the problem with the work, which was then redone."""
    state, backend, events = run(tmp_path, {
        "t:goal:1": [final("42")], "v:goal:1": list(CHECKER_STUCK), "v:goal:1#2": [final("VERIFIED")]})
    assert state["status"] == "completed" and state["tasks"]["goal"]["attempts"] == 1
    assert not any(e["event"] == "verify_failed" for e in events)
    assert "got stuck" in backend.systems["v:goal:1#2"]


def test_two_stuck_checkers_leave_the_work_unverified_not_rejected(tmp_path):
    state, backend, events = run(tmp_path, {
        "t:goal:1": [final("42")], "v:goal:1": list(CHECKER_STUCK), "v:goal:1#2": list(CHECKER_STUCK)})
    goal = state["tasks"]["goal"]
    assert goal["attempts"] == 1 and goal["status"] == "partial"
    assert goal["assessment"] == "verification_unavailable"
    assert not any(e["event"] == "verify_failed" for e in events)


def test_no_model_answering_waits_instead_of_burning_the_tasks_attempts(tmp_path):
    """Live: the router had no candidates for 30 s; three attempts went in
    seconds and the goal was marked a dead end without one model answer."""
    state, backend, events = run(tmp_path, {
        "t:goal:1": [RuntimeError("503")] * 6 + [final("42")], "v:goal:1": [final("VERIFIED")]})
    assert state["status"] == "completed" and state["draft"] == "42"
    assert state["tasks"]["goal"]["attempts"] == 1
    assert [e["attempt"] for e in events if e["event"] == "waiting_for_models"] == [1, 2]
    assert not any(e["event"] in ("task_retry", "task_dead_end") for e in events)


def test_a_lasting_outage_ends_the_run_without_calling_the_task_impossible(tmp_path):
    state, backend, events = run(tmp_path, {"t:goal:1": [RuntimeError("503")] * 100})
    assert state["tasks"]["goal"]["status"] == "needed"
    assert state["tasks"]["goal"]["attempts"] == 1
    assert "models unavailable" in state["error"]
    assert not any(e["event"] == "task_dead_end" for e in events)


def test_splitting_stops_at_the_depth_limit(tmp_path):
    engine=SwarmEngine(tmp_path,SwarmConfig(engine="swarm",memory=False))
    engine.state={"tasks":{},"board":[]}
    from waypost.swarm.stigmergy import MAX_DEPTH
    task=engine._new_task("goal","deep task",depth=MAX_DEPTH)
    task["attempts"]=1
    engine._on_split(task,split("a","b"),"",{})
    assert not task["children"] and task["status"] == "needed"
    assert f"Depth {MAX_DEPTH}" in task["notes"][-1]


def test_a_task_never_waits_on_its_own_ancestor(tmp_path):
    engine=SwarmEngine(tmp_path,SwarmConfig(engine="swarm",memory=False))
    engine.state={"tasks":{},"board":[]}
    engine._new_task("goal","Task")["status"]="waiting"
    child=engine._new_task("goal.a","Task",parent="goal")
    assert child["depends_on"] == []


def test_first_attempt_can_split_without_a_wasted_retry(tmp_path):
    from waypost.swarm.llm import Budget
    engine=SwarmEngine(tmp_path,SwarmConfig(engine="swarm",memory=False))
    engine.state={"tasks":{},"board":[],"calls":0}
    engine.budget=Budget(engine.config,engine.state,engine.store)
    task=engine._new_task("goal","compound task");task["attempts"]=1
    engine._on_split(task,split("a","b"),"",{})
    assert task["status"] == "waiting" and len(task["children"]) == 2


def test_agent_history_does_not_resend_whole_files():
    from waypost.swarm.engine import HISTORY_TEXT_LIMIT, _compact_history
    big = "x" * 30000
    history = [{"action": {"kind": "tool", "tool": "write_file", "arguments": {"path": "a.py", "content": big}}},
               {"observation": json.dumps({"content": big})}]
    compact = _compact_history(history)
    # the written file in the action is clipped; the latest observation is
    # seen whole up to its own, larger limit
    assert len(json.dumps(compact[0])) < HISTORY_TEXT_LIMIT + 300
    assert "read_file with offset" in json.dumps(compact) and '"path": "a.py"' in json.dumps(compact)


def test_the_result_carries_the_product_files(tmp_path):
    state, backend, events = run(tmp_path, {
        "t:goal:1": [write("snake.py", "print('snake')"), RUN, final("pip output: installed pygame")],
        "v:goal:1": [{"kind":"tool","tool":"run_artifact","arguments":{"path":"artifacts/t/goal/1/snake.py"}}, evidence_verdict("1")]})
    assert state["status"] == "completed"
    assert "Result files" in state["draft"] and "artifacts/t/goal/1/snake.py" in state["draft"]
    assert "print('snake')" in state["draft"]


def test_an_agent_reads_back_what_it_wrote_by_the_same_name(tmp_path):
    from waypost.swarm.tools import WorkspaceTools
    t = WorkspaceTools(tmp_path, "artifacts/t/goal/1")
    t.execute("write_file", {"path": "snake.py", "content": "x"})
    assert json.loads(t.execute("read_file", {"path": "snake.py"}))["content"] == "x"
    own = json.loads(t.execute("list_files", {}))
    assert own["entries"] == ["artifacts/t/goal/1/snake.py"]
    whole = json.loads(t.execute("list_files", {"path": "/"}))
    assert whole["entries"] == ["artifacts/"]  # service dirs hidden


def test_first_attempt_asks_for_a_mid_model_a_retry_for_a_large_one(tmp_path):
    state, backend, events = run(tmp_path, {
        "t:goal:1":[final("Draft")], "v:goal:1":[final("PROBLEMS: missing requirement")],
        "t:goal:2":[final("Fixed")], "v:goal:2":[final("VERIFIED")]})
    assert state["status"] == "completed"
    assert backend.tiers["t:goal:1"] == "M" and backend.tiers["t:goal:2"] == "L"


def test_tier_hint_widens_the_pool_and_is_not_sent_upstream(tmp_path):
    from waypost.breaker import CircuitBreaker
    from waypost.classify import classify_l0
    from waypost.ledger import Ledger
    from waypost.registry import Offering, Registry
    from waypost.router import Router
    from waypost.schemas import Capability, ChatMessage, ChatRequest, Tier
    mid = Offering(provider="m", model_id="gemma-27b", base_url="http://m/v1", tier=Tier.M,
                   caps={Capability.JSON}, quality_score=0.8, limit_rpd=100)
    big = Offering(provider="b", model_id="llama-405b", base_url="http://b/v1", tier=Tier.L,
                   caps={Capability.JSON}, quality_score=0.8, limit_rpd=100)
    ledger = Ledger(str(tmp_path / "r.db"))
    for o in (mid, big):
        ledger.register(o)
    router = Router(Registry([mid, big]), ledger, CircuitBreaker(), stochastic=False)
    req = ChatRequest(messages=[ChatMessage(role="user", content="x " * 3000)], tier_hint="M")
    profile = classify_l0(req)
    assert router.plan(req, profile)[0].offering.model_id == "gemma-27b"
    assert "tier_hint" not in req.provider_payload("m")


# ------------------------------------------------ universal verification


def final_kind(text, kind):
    return {"kind": "final", "answer": text, "work_kind": kind}


LOOK = {"kind": "tool", "tool": "fetch_url", "arguments": {"url":"https://example.org/eiffel"}}  # the checker gathers evidence


def test_research_is_checked_against_its_sources(tmp_path):
    state, backend, events = run(tmp_path, {
        "t:goal:1": [final_kind("330 m, 1889 [https://example.org/eiffel]", "research")],
        "v:goal:1": [LOOK, page_verdict()]})
    assert state["tasks"]["goal"]["verified"] is True and state["tasks"]["goal"]["work_kind"] == "research"
    assert "fetch_url" in backend.systems["v:goal:1"]
    assert backend.tiers["v:goal:1"] == "M"
    assert state["draft"].startswith("330 m")


def test_checker_problems_send_the_work_back_and_it_gets_fixed(tmp_path):
    state, backend, events = run(tmp_path, {
        "t:goal:1": [final_kind("It is 300 m tall. [https://example.org/eiffel]", "research")],
        "v:goal:1": [LOOK, final("PROBLEMS:\n- 300 m | obs-1 | 330 m | height today is 330 m")],
        "t:goal:2": [final_kind("330 m [https://example.org/eiffel]", "research")],
        "v:goal:2": [LOOK, page_verdict()]})
    assert state["draft"].startswith("330 m") and state["tasks"]["goal"]["verified"] is True
    assert "height today is 330 m" in backend.prompts["t:goal:2"][0]
    assert any(e["event"] == "verify_failed" for e in events)


def test_unsubstantiated_rejection_goes_to_another_checker(tmp_path):
    answer = "330 m [https://example.org/eiffel]"
    state, _, events = run(tmp_path, {
        "t:goal:1": [final_kind(answer, "research")],
        "v:goal:1": [final("PROBLEMS: sources not verified")],
        "v:goal:1#2": [LOOK, page_verdict()]})
    assert state["status"] == "completed" and state["draft"] == answer
    assert state["tasks"]["goal"]["attempts"] == 1
    assert not any(e["event"] == "task_repair" for e in events)


def test_a_fabricated_source_excerpt_cannot_trigger_research_again(tmp_path):
    answer = "330 m [https://example.org/eiffel]"
    findings = final("PROBLEMS: 330 m | obs-1 | 1234 m | correct the height")
    state, _, events = run(tmp_path, {
        "t:goal:1": [final_kind(answer, "research")],
        "v:goal:1": [LOOK, findings], "v:goal:1#2": [LOOK, findings]})
    assert state["status"] == "partial" and state["draft"].startswith(answer)
    assert state["tasks"]["goal"]["assessment"] == "verification_unavailable"
    assert not any(e["event"] == "task_repair" for e in events)


def test_a_checker_can_supply_a_source_for_an_omitted_requirement():
    from waypost.swarm.evidence import research_findings

    record = {"history": [{"action": LOOK}, {"observation_id": "obs-1", "observation": json.dumps({
        "url": "https://example.org/eiffel", "status": 200, "content": "Opened in 1889."})}]}
    findings = research_findings(record, "Height 330 m (https://example.org/height)",
                                 ["MISSING opening year | obs-1 | Opened in 1889 | Add the date."],
                                 goal="Give the height and opening year")
    assert len(findings) == 1 and "https://example.org/eiffel" in findings[0]


def test_failed_checks_deliver_partial_without_reward(tmp_path):
    script={}
    for i in (1,2,3):
        script[f"t:goal:{i}"]=[final_kind("Too short.","write")]
        script[f"v:goal:{i}"]=[final("PROBLEMS: task asks for 120-150 words")]
    state,backend,events=run(tmp_path,script)
    assert state["status"] == "partial" and not state["tasks"]["goal"]["verified"]
    assert "Not confirmed by verification" in state["draft"]
    assert state["kind_stats"]["swarm-write"]["llama"]["ok"] == 0


def test_a_missing_checker_does_not_block_the_work(tmp_path):
    state, backend, events = run(tmp_path, {"t:goal:1": [final_kind("Average is 144.33", "analyze")]})
    assert state["status"] == "partial" and state["draft"].startswith("Average is 144.33")
    assert any(e["event"] == "verify_unavailable" for e in events)


def test_the_checker_is_another_model_and_cannot_write(tmp_path):
    state, backend, events = run(tmp_path, {
        "t:goal:1": [final_kind("Pick SQLite", "decide")],
        "v:goal:1": [{"kind": "tool", "tool": "write_file", "arguments": {"path": "x", "content": "y"}},
                     final("VERIFIED")]})
    assert state["tasks"]["goal"]["verified"] is True
    assert not (tmp_path / "workspace/artifacts/v/goal/1/x").exists()



def test_a_missing_checker_is_not_a_verification_even_after_a_run(tmp_path):
    # Extracting a PDF with run_python proves nothing about research facts.
    state, backend, events = run(tmp_path, {"t:goal:1": [RUN, final_kind("Facts from the PDF", "research")]})
    assert state["draft"].startswith("Facts from the PDF") and state["tasks"]["goal"]["verified"] is False


def test_the_checker_may_read_the_web(tmp_path, monkeypatch):
    from waypost.swarm.tools import WorkspaceTools
    monkeypatch.setattr(WorkspaceTools, "_fetch_url", lambda self, url, offset=0: json.dumps(
        {"url": url, "status": 200, "content": "330 m"}))
    state, backend, events = run(tmp_path, {
        "t:goal:1": [final_kind("330 m [https://example.org/eiffel]", "research")],
        "v:goal:1": [{"kind": "tool", "tool": "fetch_url", "arguments": {"url": "https://example.org/eiffel"}},
                     page_verdict("330 m")]}, allow_network=True)
    observation = state["records"]["v:goal:1"]["history"][1]["observation"]
    assert "330 m" in observation and "read access" not in observation
    assert state["tasks"]["goal"]["verified"] is True


def test_sloppy_tool_actions_are_understood():
    from waypost.swarm.models import Action
    a = Action.model_validate({"tool": "read_file", "arguments": {"path": "x"}})
    assert (a.kind, a.tool, a.arguments) == ("tool", "read_file", {"path": "x"})
    b = Action.model_validate({"kind": "tool", "arguments": {"tool": "list_files", "arguments": {"path": "d"}}})
    assert (b.tool, b.arguments) == ("list_files", {"path": "d"})
    c = Action.model_validate({"kind": "tool", "arguments": {"name": "read_file", "path": "y"}})
    assert (c.tool, c.arguments) == ("read_file", {"path": "y"})


def test_a_checkers_python_runs_from_the_workspace_root(tmp_path):
    from waypost.swarm.tools import WorkspaceTools
    tools = WorkspaceTools(tmp_path, "artifacts/v/goal/1", allow_python=True, read_only=True)
    assert "workspace root" in tools.describe(read_only=True)
    assert "output directory" in WorkspaceTools(tmp_path, "artifacts/t/goal/1", allow_python=True).describe()

# --------------------------------------------------------- web tools


def _tools_with(tmp_path, monkeypatch, handler):
    import httpx
    from waypost.swarm import tools as tools_mod
    monkeypatch.setattr(tools_mod, "_public_host", lambda host: None)
    monkeypatch.setattr(tools_mod.WorkspaceTools, "_http", httpx.Client(
        transport=httpx.MockTransport(handler), follow_redirects=False))
    return tools_mod.WorkspaceTools(tmp_path, "artifacts/t/goal/1", allow_python=True, allow_network=True)


def test_web_search_returns_titles_urls_and_snippets(tmp_path, monkeypatch):
    import httpx
    html = ('<a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fen.wikipedia.org'
            '%2Fwiki%2FEiffel_Tower&rut=x">Eiffel <b>Tower</b></a> ... <a class="result__snippet" href="x">'
            'It is 330 m tall</a>')
    t = _tools_with(tmp_path, monkeypatch, lambda r: httpx.Response(200, text=html))
    out = json.loads(t.execute("web_search", {"query": "eiffel height"}))
    assert out["results"][0] == {"title": "Eiffel Tower", "url": "https://en.wikipedia.org/wiki/Eiffel_Tower",
                                 "snippet": "It is 330 m tall"}


def test_fetch_url_returns_readable_text(tmp_path, monkeypatch):
    import httpx
    page = "<html><head><script>x=1</script></head><body><h1>Zen</h1><p>Beautiful is better.</p></body></html>"
    t = _tools_with(tmp_path, monkeypatch,
                    lambda r: httpx.Response(200, text=page, headers={"content-type": "text/html"}))
    out = json.loads(t.execute("fetch_url", {"url": "https://peps.python.org/pep-0020/"}))
    text = " ".join(s["text"] for s in out["spans"])
    assert "Beautiful is better." in text and "x=1" not in text
    assert [s["id"] for s in out["spans"]] == [out["doc_id"] + ":s0", out["doc_id"] + ":s1"]


def test_fetch_url_refuses_local_and_private_targets(tmp_path):
    from waypost.swarm.tools import WorkspaceTools
    t = WorkspaceTools(tmp_path, "artifacts/t/goal/1", allow_python=True, allow_network=True)
    for url in ("http://127.0.0.1:8080/health", "http://localhost:11434/", "http://192.168.1.1/"):
        with pytest.raises(ValueError, match="local/private"):
            t.execute("fetch_url", {"url": url})



def test_a_verdict_on_facts_without_evidence_is_thrown_away(tmp_path):
    state, backend, events = run(tmp_path, {
        "t:goal:1": [final_kind("330 m [https://example.org/eiffel]", "research")],
        "v:goal:1": [final("VERIFIED")],        # looked at nothing
        "v:goal:1#2": [LOOK, page_verdict()]})                      # second checker looks
    assert state["tasks"]["goal"]["verified"] is True and state["draft"].startswith("330 m")
    assert any(e["event"] == "verdict_without_evidence" for e in events)
    assert "lacked valid evidence" in backend.systems["v:goal:1#2"]


def test_json_deliverable_is_allowed_when_accepted(tmp_path):
    state,backend,events=run(tmp_path,{
        "t:goal:1":[final_kind('{"plan": [{"day": 1}]}',"write")],
        "v:goal:1":[final("VERIFIED")]})
    assert state["status"] == "completed" and state["draft"].startswith('{"plan"')


def test_a_cut_off_answer_always_goes_back(tmp_path):
    from waypost.swarm.stigmergy import _looks_cut_off
    assert _looks_cut_off('Эрмитаж ≈ 700 ₽ (по информации)【{"id":0,')
    assert _looks_cut_off("```python\nprint(1)\n") and _looks_cut_off("Day 1:")
    assert not _looks_cut_off("День 1: Эрмитаж. Итого 18 000 ₽.")
    state, backend, events = run(tmp_path, {
        "t:goal:1": [final_kind('План: Эрмитаж ≈ 700 ₽【{"id":0,', "write")],
        "t:goal:2": [final_kind("План: Эрмитаж 700 ₽. Итого 18 000 ₽.", "write")],
        "v:goal:2": [final("VERIFIED")]})
    assert state["draft"].startswith("План: Эрмитаж 700") and any(e["event"] == "verify_failed" for e in events)


def test_incomplete_work_is_not_delivered_after_two_checks_if_attempts_remain(tmp_path):
    state, backend, events = run(tmp_path, {
        "t:goal:1": [final_kind("Day 1 plan only.", "write")],
        "v:goal:1": [final("PROBLEMS: the result is incomplete, day 2 is missing")],
        "t:goal:2": [final_kind("Day 1 and part of day 2.", "write")],
        "v:goal:2": [final("PROBLEMS: incomplete, day 2 has no evening")],
        "t:goal:3": [final_kind("Both days complete.", "write")],
        "v:goal:3": [final("VERIFIED")]})
    assert state["draft"] == "Both days complete." and state["tasks"]["goal"]["verified"] is True


def test_the_checker_is_told_to_list_the_tasks_requirements():
    from waypost.swarm.stigmergy import VERIFY_RULES
    assert "list every requirement" in VERIFY_RULES and "how many points" in VERIFY_RULES


def test_the_latest_observation_is_seen_whole():
    from waypost.swarm.engine import _compact_history
    big = "y" * 10000
    history = [{"observation": "x" * 5000}, {"action": {"kind": "tool", "tool": "read_file",
                                                          "arguments": {"path": "ttt.py"}}},
               {"observation": big}]
    compact = _compact_history(history)
    assert len(compact[0]["observation"]) < 1700 and compact[-1]["observation"] == big


def test_a_leading_slash_means_the_workspace(tmp_path):
    from waypost.swarm.tools import WorkspaceTools
    a = WorkspaceTools(tmp_path, "artifacts/t/goal/2")
    a.execute("write_file", {"path": "ttt.py", "content": "x"})
    b = WorkspaceTools(tmp_path, "artifacts/t/goal/3")
    assert json.loads(b.execute("read_file", {"path": "/artifacts/t/goal/2/ttt.py"}))["content"] == "x"


def test_giving_up_is_reported_as_unfinished_with_the_files(tmp_path):
    stuck = [{"kind": "tool", "tool": "list_files", "arguments": {}}] * 8
    state, backend, events = run(tmp_path, {
        "t:goal:1": [write("ttt.py", "print(1)")] + stuck,
        "t:goal:2": stuck, "t:goal:3": stuck})
    assert state["draft"].startswith("Not finished after 3 attempts")
    assert "Невозможно" not in state["draft"] and "ttt.py" in state["draft"]


def test_an_agent_keeps_one_model_across_its_steps(tmp_path):
    state, backend, events = run(tmp_path, {
        "t:goal:1": [write("g.py"), RUN, final_kind("ran: 1", "build")]})
    steps = [p for r, p in backend.preferred if r == "t:goal:1"]
    assert steps == [None, "prov/llama-model", "prov/llama-model"]


def test_router_puts_the_preferred_model_first_while_alive(tmp_path):
    from waypost.breaker import CircuitBreaker
    from waypost.classify import classify_l0
    from waypost.ledger import Ledger
    from waypost.registry import Offering, Registry
    from waypost.router import Router
    from waypost.schemas import Capability, ChatMessage, ChatRequest
    best = Offering(provider="a", model_id="big", base_url="http://a/v1", caps={Capability.JSON},
                    quality_score=0.95, limit_rpd=100)
    mine = Offering(provider="b", model_id="small", base_url="http://b/v1", caps={Capability.JSON},
                    quality_score=0.5, limit_rpd=100)
    ledger = Ledger(str(tmp_path / "r.db"))
    for o in (best, mine):
        ledger.register(o)
    router = Router(Registry([best, mine]), ledger, CircuitBreaker(), stochastic=False)
    req = ChatRequest(messages=[ChatMessage(role="user", content="hi")], prefer_model="b/small")
    assert [c.offering.key for c in router.plan(req, classify_l0(req))] == ["b/small", "a/big"]
    mine.dead_streak = 1  # not alive: no longer first
    assert router.plan(req, classify_l0(req))[0].offering.key == "a/big"
    assert "prefer_model" not in req.provider_payload("m")


def test_a_message_after_the_goal_is_done_continues_the_same_conversation(tmp_path):
    from waypost.swarm.store import RunStore
    backend=Script({"t:goal:1":[write("story.txt","Story"),final("the story")],"v:goal:1":[final("VERIFIED")],
                    "t:goal2:1":[final("shorter story")],"v:goal2:1":[final("VERIFIED")]})
    engine=SwarmEngine(tmp_path,SwarmConfig(engine="swarm"),backend.factory)
    assert engine.run("Write a story")["status"] == "completed"
    RunStore(tmp_path).update_control(message="make it shorter")
    state=SwarmEngine(tmp_path,backend_factory=backend.factory).run(resume=True)
    assert state["status"] == "completed" and state["goal_id"] == "goal2"
    brief=json.loads(backend.prompts["t:goal2:1"][0].split("\nOBSERVATIONS:")[0])
    assert brief["earlier_in_this_conversation"][0]["result"] == "the story"
    assert brief["earlier_in_this_conversation"][0]["files"]


def test_a_message_while_the_goal_is_worked_on_is_a_correction(tmp_path):
    from waypost.swarm.store import RunStore
    RunStore(tmp_path).update_control(message="in Russian, please")
    state, backend, events = run(tmp_path, {"t:goal:1:rev1": [final("42")], "v:goal:1:rev1": [final("VERIFIED")]})
    assert "goal2" not in state["tasks"]
    assert "in Russian, please" in backend.prompts["t:goal:1:rev1"][0]


class Writes(Script):
    """The user writes into the run while one particular call is answered."""

    def __init__(self, script, during, text, written_at=None):
        super().__init__(script)
        self.during, self.text, self.written_at = during, text, written_at

    def ask(self, role, *args, **kwargs):
        if role == self.during:
            from waypost.swarm.store import RunStore
            store = RunStore(self.budget.store.directory)
            store.update_control(message=self.text)
            if self.written_at is not None:
                control = json.loads((store.directory / "control.json").read_text())
                control["messages"][-1]["time"] = self.written_at
                (store.directory / "control.json").write_text(json.dumps(control))
        return super().ask(role, *args, **kwargs)


def test_a_correction_sent_during_the_last_check_corrects_the_goal(tmp_path):
    """Live: written while the checker read the answer, the correction found
    the goal done by the time the engine looked and became a new request;
    the answer it corrected was never delivered."""
    backend = Writes({"t:goal:1": [final("42")], "v:goal:1": [final("VERIFIED")],
                      "t:goal:1:rev1": [final("сорок два")], "v:goal:1:rev1": [final("VERIFIED")]},
                     during="v:goal:1", text="in Russian, please")
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm"), backend.factory).run("Task")
    events = [json.loads(l) for l in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert "goal2" not in state["tasks"]
    assert state["status"] == "completed" and state["draft"] == "сорок два"
    assert "in Russian, please" in backend.prompts["t:goal:1:rev1"][0]
    # The reopened goal goes on from its own attempt, not from nothing.
    assert '"42"' in backend.prompts["t:goal:1:rev1"][0]
    assert [e["text"] for e in events if e["event"] == "swarm_result"] == ["42", "сорок два"]


def test_a_request_written_after_the_goal_is_done_follows_its_delivered_answer(tmp_path):
    backend = Writes({"t:goal:1": [final("42")], "v:goal:1": [final("VERIFIED")],
                      "t:goal2:1": [final("43")], "v:goal2:1": [final("VERIFIED")]},
                     during="v:goal:1", text="now add one", written_at="2999-01-01T00:00:00+00:00")
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm"), backend.factory).run("Task")
    events = [json.loads(l) for l in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert state["tasks"]["goal"]["status"] == "done" and state["tasks"]["goal2"]["status"] == "done"
    assert [e["text"] for e in events if e["event"] == "swarm_result"] == ["42", "43"]
    assert state["status"] == "completed" and state["draft"] == "43"


def test_a_correction_keeps_accepted_subtasks_and_reopens_the_goal_from_its_steps(tmp_path):
    """A correction while the goal integrates: the subtasks an independent
    check accepted are kept, the goal goes on from its own steps."""
    backend = Writes({"t:goal:1": [split("a", "b")],
                      "t:goal.a:1": [final("A")], "v:goal.a:1": [final("VERIFIED")],
                      "t:goal.b:1": [final("B")], "v:goal.b:1": [final("VERIFIED")],
                      "t:goal:2": [final("A+B")],
                      "t:goal:1:rev1": [final("A и B")], "v:goal:1:rev1": [final("VERIFIED")]},
                     during="t:goal:2", text="answer in Russian")
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm"), backend.factory).run("Task")
    events = [json.loads(l) for l in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert state["status"] == "completed" and state["draft"] == "A и B"
    changed = next(e for e in events if e["event"] == "requirements_changed")
    assert changed["kept"] == ["goal.a", "goal.b"] and changed["reopened"] == ["goal"]
    # Accepted work is not done again; the integrator is told it predates the correction.
    assert sorted(c for c in backend.calls if c.startswith(("t:goal.a", "t:goal.b"))) == ["t:goal.a:1", "t:goal.b:1"]
    prompt = backend.prompts["t:goal:1:rev1"][0]
    assert "accepted_under_earlier_requirements" in prompt and "answer in Russian" in prompt
    assert state["records"]["t:goal:1:rev1"]["repair_of"] == "t:goal:2"


# ------------------------------------------------- queue, verdicts, kinds


def test_a_free_agent_takes_the_next_task_without_waiting_for_a_slow_one(tmp_path):
    """Live: agents worked in pairs and each pair waited for its slower
    member, so a third subtask sat idle behind a 5-minute one."""
    import threading
    import time

    class Timed(Script):
        def __init__(self, script):
            super().__init__(script)
            self.started, self.ended, self.lock = {}, {}, threading.Lock()

        def ask(self, role, *args, **kwargs):
            with self.lock:
                self.started.setdefault(role, time.monotonic())
            if role == "t:goal.a:1":
                time.sleep(0.6)
            try:
                return super().ask(role, *args, **kwargs)
            finally:
                with self.lock:
                    self.ended[role] = time.monotonic()

    backend = Timed({
        "t:goal:1": [split("a", "b", "c")],
        "t:goal.a:1": [final("A")], "v:goal.a:1": [final("VERIFIED")],
        "t:goal.b:1": [final("B")], "v:goal.b:1": [final("VERIFIED")],
        "t:goal.c:1": [final("C")], "v:goal.c:1": [final("VERIFIED")],
        "t:goal:2": [final("A B C")], "v:goal:2": [final("VERIFIED")]})
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", concurrency=2), backend.factory).run("Task")
    assert state["status"] == "completed"
    assert backend.started["t:goal.c:1"] < backend.ended["t:goal.a:1"]


def test_untouched_tasks_go_before_rework(tmp_path):
    from waypost.swarm.llm import Budget
    engine = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", memory=False))
    engine.state = {"tasks": {}, "records": {}, "round": 1, "calls": 0, "board": []}
    engine.budget = Budget(engine.config, engine.state, engine.store)
    engine._new_task("deep_retry", "x", kind="write", depth=2)["attempts"] = 1
    engine._new_task("fresh", "y", kind="write", depth=1)
    assert [t["id"] for t in engine._ready_tasks()] == ["fresh", "deep_retry"]


def test_a_checker_naming_no_problem_is_replaced_not_a_rejection(tmp_path):
    """Live: a checker answered "PROBLEMS:" with nothing after it; that was
    filed as "No verdict" and the work was sent back for rework."""
    state, backend, events = run(tmp_path, {
        "t:goal:1": [final("42")], "v:goal:1": [final("PROBLEMS:")], "v:goal:1#2": [final("VERIFIED")]})
    assert state["status"] == "completed" and state["tasks"]["goal"]["attempts"] == 1
    assert not any(e["event"] == "verify_failed" for e in events)
    assert "gave no verdict" in backend.systems["v:goal:1#2"]


def test_two_checkers_without_a_verdict_leave_the_work_unverified(tmp_path):
    state, backend, events = run(tmp_path, {
        "t:goal:1": [final("42")], "v:goal:1": [final("PROBLEMS:")], "v:goal:1#2": [final("PROBLEMS:")]})
    goal = state["tasks"]["goal"]
    assert goal["attempts"] == 1 and goal["assessment"] == "verification_unavailable"
    assert not any(e["event"] == "verify_failed" for e in events)


def _kind_checked(tmp_path, outcome_kind, files=()):
    from waypost.swarm.llm import Budget
    engine = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", memory=False))
    engine.state = {"tasks": {}, "records": {}, "round": 1, "calls": 0, "board": []}
    engine.budget = Budget(engine.config, engine.state, engine.store)
    task = engine._new_task("goal.fetch", "Download the ECB projections", kind="build")
    task["attempts"] = 1
    engine._artifacts_for = lambda key: list(files)
    engine.state["records"]["t:goal.fetch:1"] = {}
    checked = []
    engine._verify = lambda task, kind, answer, files, **kwargs: checked.append(kind) or (True, [])
    engine._on_final(task, {"kind": "final", "answer": "2.1% in 2026", "work_kind": outcome_kind},
                     "t:goal.fetch:1", {})
    return checked[0]


def test_facts_found_under_a_build_label_are_checked_as_research(tmp_path):
    """Live: "download the ECB forecast" was labelled build; the checker kept
    demanding a program run and rejected the found figures three times."""
    assert _kind_checked(tmp_path, "research") == "research"


def test_a_build_task_that_wrote_code_is_still_checked_by_running_it(tmp_path):
    assert _kind_checked(tmp_path, "research", files=["fetch.py"]) == "build"
    assert _kind_checked(tmp_path / "b", "write") == "build"
