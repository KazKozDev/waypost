"""Collective swarm, stage 1: members come from different model families."""
import json

import httpx
import pytest

from waypost.classify import classify_l0
from waypost.ledger import Ledger
from waypost.breaker import CircuitBreaker
from waypost.registry import Offering, Registry
from waypost.router import Router
from waypost.schemas import Capability, ChatMessage, ChatRequest
from waypost.swarm import SwarmConfig, SwarmEngine
from waypost.swarm.llm import Answer, Budget, SwarmsBackend
from waypost.swarm.models import ProgressDecision
from waypost.swarm.store import RunStore

CAPS = {Capability.JSON, Capability.STREAM}


# ------------------------------------------------------------------ router


def _offering(model_id, score):
    return Offering(provider=model_id.split("-")[0], model_id=model_id,
                    base_url=f"http://{model_id}/v1", caps=CAPS, quality_score=score,
                    limit_rpd=100)


def test_router_puts_avoided_families_last(tmp_path):
    offerings = [_offering("llama-70b", 0.95), _offering("qwen-32b", 0.8),
                 _offering("gemma-27b", 0.7)]
    ledger = Ledger(str(tmp_path / "r.db"))
    for o in offerings:
        ledger.register(o)
    router = Router(Registry(offerings), ledger, CircuitBreaker(), stochastic=False)

    def first(avoid):
        req = ChatRequest(messages=[ChatMessage(role="user", content="hi")],
                          avoid_families=avoid)
        return [c.offering.model_id for c in router.plan(req, classify_l0(req))]

    assert first(None)[0] == "llama-70b"
    ladder = first(["llama"])
    assert ladder[0] == "qwen-32b"
    assert ladder[-1] == "llama-70b"  # last, not gone
    assert first(["llama", "qwen", "gemma"])  # everything avoided: still a plan


def test_avoid_families_is_not_sent_upstream():
    req = ChatRequest(messages=[ChatMessage(role="user", content="hi")],
                      avoid_families=["llama"], output_schema={"type": "object"})
    body = req.provider_payload("m")
    assert "avoid_families" not in body and "output_schema" not in body


# ------------------------------------------------------------------- swarm


class Families:
    """Answers each call from the next scripted family, recording what the
    caller asked it to avoid."""

    def __init__(self, families, fail_at=None):
        self.families = list(families)
        self.fail_at = fail_at
        self.calls = []

    def factory(self, config, budget, store):
        self.budget = budget
        return self

    def ask(self, role, system, prompt, schema=None, avoid_families=None):
        self.budget.reserve()
        self.calls.append((role, list(avoid_families or [])))
        if self.fail_at is not None and len(self.calls) - 1 == self.fail_at:
            raise RuntimeError("router refused")
        body = json.dumps({"action": "continue", "reason": "ok"})
        return Answer(body, self.families[len(self.calls) - 1])


def _engine(tmp_path, backend, **config):
    engine = SwarmEngine(tmp_path, SwarmConfig(**config), backend.factory)
    engine.state = {"task": "t", "calls": 0, "round": 1, "phase": "plan", "records": {},
                    "reviews": [], "status": "running"}
    engine.budget = Budget(engine.config, engine.state, engine.store)
    engine.backend = backend.factory(engine.config, engine.budget, engine.store)
    return engine


def _ask(engine):
    return engine._collective("judge", "Decide", "ctx", ProgressDecision)


def test_each_member_is_told_the_families_already_heard(tmp_path):
    backend = Families(["llama", "qwen", "gemma"])
    members = _ask(_engine(tmp_path, backend))
    assert [f for _, f in members] == ["llama", "qwen", "gemma"]
    assert backend.calls == [("judge", []), ("judge#2", ["llama"]),
                             ("judge#3", ["llama", "qwen"])]


def test_collective_stops_when_only_one_family_is_alive(tmp_path):
    backend = Families(["qwen", "qwen", "qwen"])  # e.g. only the local tail answers
    members = _ask(_engine(tmp_path, backend))
    assert len(members) == 1
    assert len(backend.calls) == 2  # tried once more, then stopped


def test_a_later_failure_narrows_instead_of_failing(tmp_path):
    backend = Families(["llama", "qwen", "gemma"], fail_at=1)
    members = _ask(_engine(tmp_path, backend))
    assert [f for _, f in members] == ["llama"]


def test_first_member_failure_is_the_callers(tmp_path):
    backend = Families(["llama"], fail_at=0)
    with pytest.raises(RuntimeError):
        _ask(_engine(tmp_path, backend))


def test_width_one_is_the_old_single_call(tmp_path):
    backend = Families(["llama", "qwen"])
    members = _ask(_engine(tmp_path, backend, collective_width=1))
    assert len(members) == 1 and backend.calls == [("judge", [])]


def test_client_sends_avoid_families_and_reports_the_family(tmp_path, monkeypatch):
    monkeypatch.setenv("SWARMS_TELEMETRY_ON", "false")
    pytest.importorskip("swarms")
    store = RunStore(tmp_path)
    config = SwarmConfig()
    budget = Budget(config, {"calls": 0}, store)
    sent = []

    def post(self, url, **kwargs):
        sent.append(kwargs["json"])
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{"message": {"content": '{"ok":true}'}, "finish_reason": "stop"}],
            "router": {"provider": "ollama", "model": "cloud/gpt-oss:120b"}})

    monkeypatch.setattr(httpx.Client, "post", post)
    answer = SwarmsBackend(config, budget, store).ask("t", "Only JSON", "task",
                                                      avoid_families=["llama"])
    assert sent[0]["avoid_families"] == ["llama"]
    assert answer == '{"ok":true}' and answer.family == "openai"


# -------------------------------------------------------- stage 2: panel


def _plan(tasks=None):
    return {"acceptance": ["Deliver an evidenced answer"], "tasks": tasks or [
        {"id": "a", "role": "analyst", "instruction": "Compute", "depends_on": []}]}


def _final(text="done"):
    return {"kind": "final", "answer": text}


PASS = {"passed": True, "findings": [], "repair": None}


def _fail(finding):
    return {"passed": False, "findings": [finding], "repair": _plan()}


class FamilyScript:
    """Scripted backend whose answers carry a model family per call index:
    role -> list of values; `role#2` etc. answer from other families."""

    FAMILIES = {"": "llama", "#2": "qwen", "#3": "gemma"}

    def __init__(self, script):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls = []

    def factory(self, config, budget, store):
        self.budget = budget
        return self

    def ask(self, role, system, prompt, schema=None, avoid_families=None):
        self.calls.append(role)
        self.avoided = getattr(self, "avoided", {})
        self.avoided[role] = list(avoid_families or [])
        self.prompts = getattr(self, "prompts", {})
        self.prompts.setdefault(role, []).append(prompt)
        if role == "progress-monitor" and role not in self.script:
            return Answer(json.dumps({"action": "continue", "reason": "ok"}), None)
        if role not in self.script or not self.script[role]:
            raise KeyError(role)
        value = self.script[role].pop(0)
        if isinstance(value, Exception):
            raise value
        self.budget.reserve()
        suffix = role[role.index("#"):] if "#" in role else ""
        return Answer(json.dumps(value), self.FAMILIES.get(suffix))


def _run(tmp_path, script, **config):
    base = {"supervisor": [_plan()], "r1:a": [_final()], "r1:synthesis": [_final("answer")],
            "r1:audit": [_final("evidence")]}
    backend = FamilyScript({**base, **script})
    state = SwarmEngine(tmp_path, SwarmConfig(**config), backend.factory).run("Task")
    events = [json.loads(l) for l in (tmp_path / "events.jsonl").read_text().splitlines()]
    return state, backend, events


def test_panel_majority_passes(tmp_path):
    state, backend, events = _run(tmp_path, {
        "review-verdict": [PASS], "review-verdict#2": [_fail("style")],
        "review-verdict#3": [PASS]})
    assert state["status"] == "completed" and state["round"] == 1
    panel = next(e for e in events if e["event"] == "review_panel")
    assert panel["passed"] and len(panel["votes"]) == 3
    assert "review-consensus" not in backend.calls


def test_panel_confirmed_finding_triggers_repair(tmp_path):
    state, backend, events = _run(tmp_path, {
        "review-verdict": [_fail("no tests"), PASS], "review-verdict#2": [_fail("tests missing"), PASS],
        "review-verdict#3": [PASS, PASS],
        "review-consensus": [{"confirmed": ["no tests"], "repair": _plan()}],
        "r2:a": [_final()], "r2:synthesis": [_final("fixed")], "r2:audit": [_final("ok")]})
    assert state["status"] == "completed" and state["round"] == 2
    assert state["reviews"][0] == {"passed": False, "findings": ["no tests"],
                                   "repair": _plan()}


def test_panel_disagreeing_objections_do_not_block(tmp_path):
    state, backend, events = _run(tmp_path, {
        "review-verdict": [_fail("naming")], "review-verdict#2": [_fail("colours")],
        "review-verdict#3": [PASS],
        "review-consensus": [{"confirmed": [], "repair": None}]})
    assert state["status"] == "completed" and state["round"] == 1


def test_lone_objection_is_recorded_not_enforced(tmp_path):
    state, backend, events = _run(tmp_path, {
        "review-verdict": [_fail("I dislike it")], "review-verdict#2": [PASS],
        "review-verdict#3": [PASS]})
    assert state["status"] == "completed"
    assert state["reviews"][0]["findings"] == ["(not confirmed by the panel) I dislike it"]


def test_panel_off_is_a_single_reviewer(tmp_path):
    state, backend, events = _run(tmp_path, {"review-verdict": [PASS]}, review_panel=False)
    assert state["status"] == "completed"
    assert backend.calls.count("review-verdict") == 1
    assert not any(c.startswith("review-verdict#") for c in backend.calls)


# ------------------------------------------------ stage 3: proposals, judge


def _tasks(tag):
    return _plan([{"id": tag, "role": tag, "instruction": "Do " + tag, "depends_on": []}])


def _choice(chosen, merged=None):
    return {"critiques": [{"proposal": 0, "strengths": ["s"], "flaws": ["f"]}],
            "chosen": chosen, "merged": merged}


def test_judge_picks_among_independent_plans(tmp_path):
    state, backend, events = _run(tmp_path, {
        "supervisor": [_tasks("x")], "supervisor#2": [_tasks("y")], "supervisor#3": [_tasks("z")],
        "judge-plan": [_choice(1)],
        "r1:y": [_final()], "review-verdict": [PASS]}, review_panel=False)
    assert state["status"] == "completed"
    assert [t["id"] for t in state["plan"]["tasks"]] == ["y"]
    assert backend.avoided["judge-plan"] == ["llama", "qwen", "gemma"]  # not an author
    judged = next(e for e in events if e["event"] == "proposals_judged")
    assert judged["subject"] == "plan" and judged["chosen"] == 1


def test_judge_can_merge_plans(tmp_path):
    state, backend, events = _run(tmp_path, {
        "supervisor": [_tasks("x")], "supervisor#2": [_tasks("y")],
        "judge-plan": [_choice(0, merged=_tasks("m"))],
        "r1:m": [_final()], "review-verdict": [PASS]}, review_panel=False)
    assert [t["id"] for t in state["plan"]["tasks"]] == ["m"]


def test_failed_judge_falls_back_to_the_first_plan(tmp_path):
    state, backend, events = _run(tmp_path, {
        "supervisor": [_tasks("x")], "supervisor#2": [_tasks("y")],
        "r1:x": [_final()], "review-verdict": [PASS]}, review_panel=False)
    assert state["status"] == "completed"
    assert [t["id"] for t in state["plan"]["tasks"]] == ["x"]
    assert any(e["event"] == "judge_failed" for e in events)


def test_judge_picks_among_independent_drafts(tmp_path):
    state, backend, events = _run(tmp_path, {
        "r1:synthesis": [_final("draft one")], "r1:synthesis#2": [_final("draft two")],
        "judge-draft": [_choice(1)], "review-verdict": [PASS]}, review_panel=False)
    assert state["draft"] == "draft two"
    assert (tmp_path / "result.md").read_text() == "draft two"


def test_width_one_has_no_judge(tmp_path):
    state, backend, events = _run(tmp_path, {"review-verdict": [PASS]}, collective_width=1)
    assert state["status"] == "completed"
    assert not any(c.startswith("judge") or "#" in c for c in backend.calls)


@pytest.mark.asyncio
async def test_fanout_returns_only_a_verified_answer():
    from unittest.mock import AsyncMock, MagicMock
    from waypost.ensemble import fanout_ensemble
    from waypost.router import Candidate
    from waypost.schemas import ChatResponse, RequestProfile, Tier

    def reply(text):
        return ChatResponse(id="x", model="m", choices=[
            {"index": 0, "message": {"role": "assistant", "content": text}}])

    executor = MagicMock()
    executor.execute = AsyncMock(side_effect=[reply("bad"), reply("good")])
    cands = [Candidate(offering=_offering(m, 0.9), score=1.0, reasons={})
             for m in ("qwen-7b", "llama-8b")]

    class Verifier:
        def verify(self, req, profile, body):
            return body["choices"][0]["message"]["content"] == "good", ""

    req = ChatRequest(messages=[ChatMessage(role="user", content="q")])
    profile = RequestProfile(task_probs={"chat": 1.0}, tier=Tier.M)
    res = await fanout_ensemble(executor, req, profile, cands, verifier=Verifier())
    assert res is not None and res.choices[0]["message"]["content"] == "good"

    executor.execute = AsyncMock(side_effect=[reply("bad"), reply("bad")])
    assert await fanout_ensemble(executor, req, profile, cands, verifier=Verifier()) is None


# ------------------------------------------------------------ stage 4: board


def _board(state):
    return [(e["kind"], e["text"]) for e in state["board"]]


def test_specialist_post_reaches_the_next_agent(tmp_path):
    state, backend, events = _run(tmp_path, {
        "r1:a": [{"kind": "tool", "tool": "board_post",
                  "arguments": {"kind": "fact", "text": "the API caps at 50 rows"}}, _final()],
        "review-verdict": [PASS]}, collective_width=1)
    assert ("fact", "the API caps at 50 rows") in _board(state)
    assert "the API caps at 50 rows" in backend.prompts["r1:synthesis"][0]


def test_abandoned_approach_is_a_dead_end_the_next_plan_sees(tmp_path):
    state, backend, events = _run(tmp_path, {
        "supervisor": [_plan(), _plan()],
        "progress-monitor": [{"action": "replan", "reason": "brute force is too slow"}]
                            + [{"action": "continue", "reason": "ok"}] * 5,
        "r2:a": [_final()], "r2:synthesis": [_final("answer")], "r2:audit": [_final("ok")],
        "review-verdict": [PASS]}, collective_width=1)
    assert state["status"] == "completed" and state["round"] == 2
    dead = [t for k, t in _board(state) if k == "dead_end"]
    assert dead and "brute force is too slow" in dead[0]
    assert "brute force is too slow" in backend.prompts["supervisor"][1]


def test_swarm_assumptions_are_in_the_result(tmp_path):
    state, backend, events = _run(tmp_path, {
        "supervisor": [_plan(), _plan()],
        "progress-monitor": [{"action": "needs_input", "reason": "units unspecified"}]
                            + [{"action": "continue", "reason": "ok"}] * 5,
        "r2:a": [_final()], "r2:synthesis": [_final("answer")], "r2:audit": [_final("ok")],
        "review-verdict": [PASS]}, collective_width=1)
    result = (tmp_path / "result.md").read_text()
    assert result.startswith("answer") and "Swarm assumptions" in result and "units unspecified" in result


def test_board_survives_resume(tmp_path):
    state, backend, events = _run(tmp_path, {
        "r1:a": [{"kind": "tool", "tool": "board_post",
                  "arguments": {"kind": "decision", "text": "use SQLite"}}, _final()],
        "review-verdict": [PASS]}, collective_width=1)
    saved = json.loads((tmp_path / "state.json").read_text())
    assert ("decision", "use SQLite") in _board(saved)


def test_board_view_is_bounded(tmp_path):
    engine = _engine(tmp_path, Families(["llama"]))
    engine.state["board"] = []
    for i in range(60):
        engine._post("fact", f"fact {i}", "t")
    engine._post("dead_end", "never again", "t")
    view = engine._board_view()
    assert sum(e["kind"] == "fact" for e in view) == 20
    assert view[-1]["text"] == "never again" and view[0]["text"] == "fact 40"


def test_board_off_adds_nothing(tmp_path):
    state, backend, events = _run(tmp_path, {"review-verdict": [PASS]},
                                  collective_width=1, board=False)
    assert state["board"] == []  # the plan decision was not posted
    assert '"board": []' in backend.prompts["r1:a"][0]


# ----------------------------------------------------------- stage 5: debate


TWO = _plan([{"id": "a", "role": "analyst", "instruction": "Count", "depends_on": []},
             {"id": "b", "role": "auditor", "instruction": "Recount", "depends_on": []}])


def _rebut(*items):
    return {"contradictions": list(items), "corrections": []}


def test_contradiction_reaches_the_synthesizer_and_the_board(tmp_path):
    state, backend, events = _run(tmp_path, {
        "supervisor": [TWO], "r1:a": [_final("42 rows")], "r1:b": [_final("40 rows")],
        "r1:debate:a": [_rebut("a says 42 rows, b says 40")], "r1:debate:b": [_rebut()],
        "review-verdict": [PASS]}, collective_width=1)
    assert state["status"] == "completed"
    assert "a says 42 rows, b says 40" in backend.prompts["r1:synthesis"][0]
    assert any("a says 42 rows" in t for k, t in _board(state) if k == "fact")


def test_no_debate_with_a_single_specialist(tmp_path):
    state, backend, events = _run(tmp_path, {"review-verdict": [PASS]}, collective_width=1)
    assert not any(":debate:" in c for c in backend.calls)


def test_no_second_round_when_nothing_is_claimed(tmp_path):
    state, backend, events = _run(tmp_path, {
        "supervisor": [TWO], "r1:a": [_final()], "r1:b": [_final()],
        "r1:debate:a": [_rebut()], "r1:debate:b": [_rebut()],
        "review-verdict": [PASS]}, collective_width=1, debate_rounds=2)
    assert not any(c.endswith("#2") and ":debate:" in c for c in backend.calls)


def test_second_round_drops_a_false_alarm(tmp_path):
    state, backend, events = _run(tmp_path, {
        "supervisor": [TWO], "r1:a": [_final("42")], "r1:b": [_final("42")],
        "r1:debate:a": [_rebut("maybe b disagrees")], "r1:debate:b": [_rebut()],
        "r1:debate:a#2": [_rebut()], "r1:debate:b#2": [_rebut()],
        "review-verdict": [PASS]}, collective_width=1, debate_rounds=2)
    assert state["contradictions"]["1"] == []
    assert not any("maybe b disagrees" in t for _, t in _board(state))


def test_a_failed_speaker_does_not_fail_the_run(tmp_path):
    state, backend, events = _run(tmp_path, {
        "supervisor": [TWO], "r1:a": [_final()], "r1:b": [_final()],
        "r1:debate:b": [_rebut("conflict")],  # debate:a unscripted -> unreachable
        "review-verdict": [PASS]}, collective_width=1)
    assert state["status"] == "completed"
    assert any(e["event"] == "debate_speaker_failed" for e in events)
    assert state["contradictions"]["1"] == ["[auditor] conflict"]


# ----------------------------------------------------------- stage 6: memory


def _memory(tmp_path):
    path = tmp_path / "swarm-memory.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def test_a_lesson_is_saved_and_steers_the_next_plan(tmp_path):
    first, _, _ = _run(tmp_path / "a", {
        "supervisor": [_plan(), _plan()],
        "progress-monitor": [{"action": "replan", "reason": "regex parsing broke on nested tags"}]
                            + [{"action": "continue", "reason": "ok"}] * 5,
        "r2:a": [_final()], "r2:synthesis": [_final("answer")], "r2:audit": [_final("ok")],
        "review-verdict": [PASS]}, collective_width=1)
    lessons = _memory(tmp_path)
    assert len(lessons) == 1 and lessons[0]["passed"]
    assert "regex parsing broke" in lessons[0]["dead_ends"][0]
    assert lessons[0]["families_used"]["supervisor"] == ["llama"]

    state, backend, _ = _run(tmp_path / "b", {"review-verdict": [PASS]}, collective_width=1)
    assert "regex parsing broke on nested tags" in backend.prompts["supervisor"][0]
    assert len(_memory(tmp_path)) == 2


def test_a_family_that_keeps_failing_a_role_is_asked_last(tmp_path):
    path = tmp_path / "swarm-memory.jsonl"
    failing = {"task": "t", "passed": False, "families_used": {"supervisor": ["llama"]}}
    path.write_text((json.dumps(failing) + "\n") * 2)
    state, backend, _ = _run(tmp_path / "run", {"review-verdict": [PASS]}, collective_width=1)
    assert backend.avoided["supervisor"] == ["llama"]


def test_one_success_clears_a_family(tmp_path):
    path = tmp_path / "swarm-memory.jsonl"
    rows = [{"task": "t", "passed": False, "families_used": {"supervisor": ["llama"]}}] * 2 + \
           [{"task": "t", "passed": True, "families_used": {"supervisor": ["llama"]}}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    state, backend, _ = _run(tmp_path / "run", {"review-verdict": [PASS]}, collective_width=1)
    assert backend.avoided["supervisor"] == []


def test_a_torn_memory_line_does_not_cost_the_run(tmp_path):
    (tmp_path / "swarm-memory.jsonl").write_text('{"task": "t", "pass\n[1,2]\n')
    state, backend, _ = _run(tmp_path / "run", {"review-verdict": [PASS]}, collective_width=1)
    assert state["status"] == "completed"


def test_memory_off_writes_nothing(tmp_path):
    _run(tmp_path / "run", {"review-verdict": [PASS]}, collective_width=1, memory=False)
    assert _memory(tmp_path) == []


# ------------------------------------------------ resilience of model calls


def test_truncated_answer_is_retried_with_more_room(tmp_path, monkeypatch):
    from waypost.swarm.llm import WaypostLLM
    store = RunStore(tmp_path)
    config = SwarmConfig(max_tokens=4096)
    budget = Budget(config, {"calls": 0}, store)
    sent = []

    def post(self, url, **kwargs):
        sent.append(kwargs["json"]["max_tokens"])
        finish = "length" if len(sent) == 1 else "stop"
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{"message": {"content": '{"ok":true}'}, "finish_reason": finish}]})

    monkeypatch.setattr(httpx.Client, "post", post)
    llm = WaypostLLM(config, budget, store, "s", "system")
    assert llm.run("task") == '{"ok":true}'
    assert sent == [4096, 8192] and budget.state["calls"] == 2


def _cut(times, sent):
    def post(self, url, **kwargs):
        sent.append(kwargs["json"]["max_tokens"])
        finish = "length" if len(sent) <= times else "stop"
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{"message": {"content": '{"ok":true}'}, "finish_reason": finish}],
            "router": {"provider": "p", "model": "m"}})
    return post


def test_a_file_too_long_for_one_doubling_gets_more(tmp_path, monkeypatch):
    from waypost.swarm.llm import TruncatedAnswer, WaypostLLM
    store = RunStore(tmp_path)
    config = SwarmConfig(max_tokens=1536)
    budget = Budget(config, {"calls": 0}, store)
    sent = []
    monkeypatch.setattr(httpx.Client, "post", _cut(3, sent))
    assert WaypostLLM(config, budget, store, "s", "system").run("task") == '{"ok":true}'
    assert sent == [1536, 3072, 6144, 12288]
    sent.clear()
    monkeypatch.setattr(httpx.Client, "post", _cut(9, sent))
    with pytest.raises(TruncatedAnswer, match="by p/m"):
        WaypostLLM(config, budget, store, "s", "system").run("task")
    assert sent == [1536, 3072, 6144, 12288]  # three doublings, then the swarm decides


def test_an_agent_starts_its_next_step_with_the_room_it_needed(tmp_path, monkeypatch):
    from waypost.swarm.llm import SwarmsBackend
    store = RunStore(tmp_path)
    config = SwarmConfig(max_tokens=1536)
    backend = object.__new__(SwarmsBackend)  # no swarms package needed for tool calls
    backend.config, backend.budget, backend.store = config, Budget(config, {"calls": 0}, store), store
    backend._room = {}
    sent = []
    tools = [{"type": "function", "function": {"name": "finish", "parameters": {"type": "object"}}}]
    monkeypatch.setattr(httpx.Client, "post", _cut(1, sent))
    backend.ask("t:goal:1", "system", "write the file", tools=tools)
    monkeypatch.setattr(httpx.Client, "post", _cut(0, sent))
    backend.ask("t:goal:1", "system", "next step", tools=tools)
    backend.ask("t:other:1", "system", "another agent", tools=tools)
    assert sent == [1536, 3072, 3072, 1536]


def test_models_back_after_an_outage_continue_the_same_step(tmp_path):
    """Nobody answering says nothing about the approach: the same step is
    retried after a pause, no replan, no dead end on the board."""
    down = [RuntimeError("502")] * 3
    state, backend, events = _run(tmp_path, {
        "r1:synthesis": down + [_final("answer")], "review-verdict": [PASS]}, collective_width=1)
    assert state["status"] == "completed" and state["round"] == 1
    assert state["draft"] == "answer"
    assert any(e["event"] == "waiting_for_models" for e in events)
    assert not any(e["event"] == "replan" for e in events)


def test_models_that_never_come_back_end_the_run_honestly(tmp_path):
    state, backend, events = _run(tmp_path, {
        "r1:a": [RuntimeError("502")] * 60, "review-verdict": [PASS]}, collective_width=1)
    assert state["status"] == "failed"
    assert "without a result" in state["error"]
    waits = [e for e in events if e["event"] == "waiting_for_models"]
    assert len(waits) == SwarmEngine.MODEL_OUTAGE_WAITS


def test_router_restart_is_waited_out_not_counted(tmp_path):
    connect = httpx.ConnectError("Connection refused")
    state, backend, events = _run(tmp_path, {
        "r1:synthesis": [connect] * 5 + [_final("answer")], "review-verdict": [PASS]},
        collective_width=1)
    assert state["status"] == "completed" and state["draft"] == "answer"
    assert sum(e["event"] == "router_unreachable" for e in events) == 5
    assert not any(e["event"] in ("model_call_failed", "waiting_for_models") for e in events)


def test_local_model_is_the_tail_not_the_lead(tmp_path):
    cloud = _offering("gemma-27b", 0.5)
    local = Offering(provider="local", model_id="qwen3.8:27b", base_url="http://l/v1",
                     caps=CAPS, quality_score=0.99, is_local=True, trains_on_data=False)
    ledger = Ledger(str(tmp_path / "r.db"))
    for o in (cloud, local):
        ledger.register(o)
    req = ChatRequest(messages=[ChatMessage(role="user", content="hi")], latency_class="batch")

    def ladder(**kw):
        router = Router(Registry([cloud, local]), ledger, CircuitBreaker(), stochastic=False, **kw)
        return [c.offering.key for c in router.plan(req, classify_l0(req))]

    assert ladder()[0] == "local/qwen3.8:27b"  # scoring alone lets local lead
    assert ladder(local_last=True) == ["gemma/gemma-27b", "local/qwen3.8:27b"]
    router = Router(Registry([local]), ledger, CircuitBreaker(), stochastic=False, local_last=True)
    assert [c.offering.key for c in router.plan(req, classify_l0(req))] == ["local/qwen3.8:27b"]


def test_cli_run_starts_with_collective_defaults(tmp_path, monkeypatch):
    """Every run the app starts goes through this command line. A config
    field without a flag used to crash it before the first call."""
    from waypost.swarm import cli

    seen = {}

    def fake_run(self, task=None, **kw):
        seen["config"] = self.config
        return {"status": "completed"}

    monkeypatch.setattr(cli.SwarmEngine, "run", fake_run)
    code = cli.main(["run", "--task", "snake", "--run-dir", str(tmp_path / "run"),
                     "--concurrency", "3"])
    assert code == 0
    assert seen["config"].concurrency == 3
    assert seen["config"].collective_width == 3 and seen["config"].review_panel
    # No flag: the config default, not a CLI-only number that drifts from it.
    assert seen["config"].max_tokens == cli.SwarmConfig.model_fields["max_tokens"].default


def test_default_room_fits_a_written_file_without_a_retry():
    """At 1536 a step writing a file was cut one call in ten to twenty and
    paid again. The room was kept small so prompt + max_tokens fit Groq's
    6000 TPM, but swarm prompts alone now exceed that (p50 ~7.3k over three
    live runs), so the small room bought nothing."""
    from waypost.swarm.models import SwarmConfig

    largest_answer_seen = 3044  # completion tokens, three live runs
    assert SwarmConfig().max_tokens >= largest_answer_seen


def test_outage_before_synthesis_still_hands_over_the_specialists_work(tmp_path):
    state, backend, events = _run(tmp_path, {
        "r1:a": [{"kind": "tool", "tool": "write_file",
                  "arguments": {"path": "snake.py", "content": "print('snake')"}}, _final("snake written")],
        "r1:synthesis": [RuntimeError("502")] * 60}, collective_width=1)
    assert state["status"] == "completed"
    assert "Final integration and verification did not run" in state["draft"]
    assert "snake written" in state["draft"] and "artifacts/r1/a/snake.py" in state["draft"]
    assert "Finished autonomously" in state["draft"]


def test_ollama_losing_its_model_switches_instead_of_stopping():
    from waypost.providers.openai_compat import Verdict, classify_error
    assert classify_error(400, '{"error":{"message":"model is required"}}').verdict is Verdict.SWITCH
    assert classify_error(400, '{"error":"model \'qwen3.8:27b-mlx\' not found"}').verdict is Verdict.SWITCH
    assert classify_error(400, '{"error":"bad field"}').verdict is Verdict.FATAL


def test_a_model_failing_to_produce_json_hands_the_request_to_the_next_one():
    # Groq json mode: the model wrote invalid JSON. The request was fine, so
    # the ladder must go on rather than return a 400 to the caller.
    from waypost.providers.openai_compat import Verdict, classify_error
    body = ('{"error":{"message":"Failed to generate JSON. Please adjust your prompt. '
            'See \'failed_generation\' for more details.","type":"invalid_request_error",'
            '"code":"json_validate_failed"}}')
    assert classify_error(400, body).verdict is Verdict.SWITCH


def test_a_model_calling_a_tool_it_was_not_offered_hands_the_request_on():
    # Live swarm run: Groq gpt-oss called web_search on a request with no
    # tools; FATAL returned a 400 to the agent instead of the next model.
    from waypost.providers.openai_compat import Verdict, classify_error
    body = ('{"error":{"message":"Tool choice is none, but model called a tool",'
            '"type":"invalid_request_error","code":"tool_use_failed",'
            '"failed_generation":"{\\"name\\": \\"web_search\\"}"}}')
    assert classify_error(400, body).verdict is Verdict.SWITCH


def test_gemini_missing_thought_signature_and_cloudflare_array_content_switch():
    from waypost.providers.openai_compat import Verdict, classify_error
    gemini_body = (
        '[{"error":{"code":400,"message":"Function call is missing a '
        'thought_signature in functionCall parts."}}]'
    )
    cf_body = (
        '{"errors":[{"message":"AiError: Bad input: Error: oneOf at \'/\' '
        'not met, Type mismatch of \'/messages/0/content\', \'array\' not in \'string\'"}]}'
    )
    assert classify_error(400, gemini_body).verdict is Verdict.SWITCH
    assert classify_error(400, cf_body).verdict is Verdict.SWITCH


def test_new_family_local_model_beats_repeating_an_old_cloud_family(tmp_path):
    """Asked for a third opinion with llama and openai already heard, a live
    local qwen must come before llama again — the '2 of 3, got llama again'
    narrowing seen on a live run."""
    llama = _offering("llama-70b", 0.9)
    gpt = _offering("gpt-oss-120b", 0.9)
    local = Offering(provider="local", model_id="qwen3.8:27b", base_url="http://l/v1",
                     caps=CAPS, quality_score=0.8, is_local=True, trains_on_data=False)
    ledger = Ledger(str(tmp_path / "r.db"))
    for o in (llama, gpt, local):
        ledger.register(o)
    router = Router(Registry([llama, gpt, local]), ledger, CircuitBreaker(),
                    stochastic=False, local_last=True)

    def ladder(avoid):
        req = ChatRequest(messages=[ChatMessage(role="user", content="hi")],
                          latency_class="batch", avoid_families=avoid)
        return [c.offering.model_id for c in router.plan(req, classify_l0(req))]

    assert ladder(None)[-1] == "qwen3.8:27b"  # no second opinion asked: local is the tail
    assert ladder(["llama", "openai"])[0] == "qwen3.8:27b"
    assert ladder(["qwen"])[-1] == "qwen3.8:27b"  # local already heard: tail again


# ------------------------------------------ v2 stage 1: traps and messages


def test_same_filename_as_another_agent_is_written_with_a_note(tmp_path):
    from waypost.swarm.tools import WorkspaceTools
    first = WorkspaceTools(tmp_path, "artifacts/r1/synthesis")
    second = WorkspaceTools(tmp_path, "artifacts/r1/synthesis#2")
    first.execute("write_file", {"path": "snake.py", "content": "a"})
    result = json.loads(second.execute("write_file", {"path": "snake.py", "content": "b"}))
    assert result["written"] == "artifacts/r1/synthesis#2/snake.py"
    assert "artifacts/r1/synthesis/snake.py" in result["note"]
    assert (tmp_path / "artifacts/r1/synthesis#2/snake.py").read_text() == "b"


def test_missing_file_says_not_found(tmp_path):
    from waypost.swarm.tools import WorkspaceTools
    tools = WorkspaceTools(tmp_path, "artifacts/r1/a")
    with pytest.raises(ValueError, match="File not found"):
        tools.execute("read_file", {"path": "nope.py"})


def test_record_keys_in_task_ids_are_normalized(tmp_path):
    from waypost.swarm.engine import _normalize_task_ids
    from waypost.swarm.models import Review
    raw = {"passed": False, "findings": ["x"], "repair": {"acceptance": ["a"], "tasks": [
        {"id": "r2:comment_code", "role": "r", "instruction": "i", "depends_on": []},
        {"id": "r2:write_readme", "role": "r", "instruction": "i", "depends_on": ["r2:comment_code"]}]}}
    review = Review.model_validate(_normalize_task_ids(raw))
    assert [t.id for t in review.repair.tasks] == ["comment_code", "write_readme"]
    assert review.repair.tasks[1].depends_on == ["comment_code"]


def test_probe_dead_models_do_not_take_ladder_rungs(tmp_path):
    alive, dead = _offering("gemma-27b", 0.5), _offering("llama-70b", 0.99)
    dead.dead_streak = 1
    ledger = Ledger(str(tmp_path / "r.db"))
    for o in (alive, dead):
        ledger.register(o)
    router = Router(Registry([alive, dead]), ledger, CircuitBreaker(), stochastic=False)
    req = ChatRequest(messages=[ChatMessage(role="user", content="hi")])
    assert [c.offering.model_id for c in router.plan(req, classify_l0(req))] == ["gemma-27b"]
    alive.dead_streak = 1  # nothing alive: the dead are tried rather than refusing
    assert router.plan(req, classify_l0(req))


def test_an_exhausted_gemini_quota_waits_for_the_reset_google_states():
    """Gemini's daily 429 says exactly when the quota returns; retrying it
    every hour cost a refused call per model until then."""
    from waypost.providers.openai_compat import Verdict, classify_error
    body = ('[{"error": {"code": 429, "message": "Quota exceeded ... requests per day limit '
            'exceeded on Free Tier.", "status": "RESOURCE_EXHAUSTED", "details": [{"@type": '
            '"type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "71486s"}]}}]')
    err = classify_error(429, body)
    assert err.verdict is Verdict.SWITCH and err.retry_after_s == 71486.0
    minute = body.replace("71486s", "30s").replace("per day", "per minute")
    # A short stated wait keeps the usual one-minute floor.
    assert classify_error(429, minute).retry_after_s == 60.0
