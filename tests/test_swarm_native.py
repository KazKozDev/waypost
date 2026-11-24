"""Swarm agents on native tool calls, with a short context.

Live run 1f7c3b3f: agents got their tools as text and answered in JSON mode;
Groq's gpt-oss called the tools natively anyway (400 "Tool choice is none,
but model called a tool"), and prompts reached 12.5k tokens (p90 10k) —
beyond Groq's 8K tokens a minute, 40 s a step on the local model.
"""
import json

import httpx
import pytest

from waypost.swarm import SwarmConfig, SwarmEngine
from waypost.swarm.excerpt import page_excerpt, terms_of
from waypost.swarm.llm import Answer, Budget, WaypostLLM
from waypost.swarm.native import call_to_action, text_to_action, tool_specs
from waypost.swarm.store import RunStore


def test_a_native_call_becomes_the_action_the_engine_runs():
    assert call_to_action("fetch_url", '{"url": "https://x", "working_summary": "INE: 2.1"}') == {
        "kind": "tool", "tool": "fetch_url", "arguments": {"url": "https://x"},
        "working_summary": "INE: 2.1"}
    assert call_to_action("finish", {"answer": "2,1 %", "work_kind": "research"}) == {
        "kind": "final", "answer": "2,1 %", "work_kind": "research"}
    assert call_to_action("dead_end", {"answer": "no source"})["kind"] == "dead_end"


def test_a_reply_without_a_call_is_an_old_style_action_or_asked_again():
    """Live: a narrated plan taken as the final answer went to the checker
    ("not a final answer but a set of internal reasoning steps")."""
    assert text_to_action('{"kind": "final", "answer": "ok"}') == {"kind": "final", "answer": "ok"}
    with pytest.raises(ValueError):
        text_to_action("First I will search the Bank of Spain site, then...")


def test_a_checker_judges_and_cannot_direct_the_swarm():
    from waypost.swarm.engine import _engine_tools_for
    checker = _engine_tools_for("v:goal.a:1", swarm=True)
    voter = _engine_tools_for("q:goal:1:1", swarm=True)
    reviewer = _engine_tools_for("v:goal:2:proposal4", swarm=True)
    assert checker == voter == {"board_post"}  # a source on an existing claim, nothing else
    assert reviewer == {"ask_peer", "board_post"}
    assert _engine_tools_for("t:goal:1", swarm=True) == {"ask_peer", "propose_finish", "board_post"}
    names = {t["function"]["name"] for t in tool_specs(
        {"fetch_url"}, swarm=True, read_only=True, can_ask_peer=False, can_propose=False)}
    assert not names & {"ask_peer", "propose_finish"} and "finish" in names


def test_a_checker_can_only_finish_and_never_write():
    names = {t["function"]["name"] for t in tool_specs(
        {"read_file", "fetch_url", "write_file"}, swarm=True, read_only=True)}
    assert "finish" in names and not names & {"split", "dead_end", "conflict"}
    agent = {t["function"]["name"] for t in tool_specs({"fetch_url"}, swarm=True, read_only=False)}
    assert {"finish", "split", "dead_end", "conflict", "fetch_url", "read_task_result"} <= agent


def _llm(tmp_path, handler, **kw):
    config = SwarmConfig(engine="swarm")
    store = RunStore(tmp_path)
    state = {"calls": 0}
    budget = Budget(config, state, store)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return WaypostLLM(config, budget, store, "s", "sys", client=client, **kw)


def test_the_request_offers_real_functions_and_no_json_mode(tmp_path):
    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"finish_reason": "tool_calls", "message": {
            "content": None, "tool_calls": [{"type": "function", "function": {
                "name": "web_search", "arguments": '{"query": "INE IPC 2026"}'}}]}}],
            "router": {"provider": "groq", "model": "openai/gpt-oss-20b"}})

    tools = tool_specs({"web_search"}, swarm=True, read_only=False)
    out = _llm(tmp_path, handler, tools=tools, deadline_s=42.0).run("go")
    assert sent["tools"] == tools and sent["tool_choice"] == "auto"
    assert "response_format" not in sent and "output_schema" not in sent
    assert sent["deadline_s"] == 42.0
    assert json.loads(out) == {"kind": "tool", "tool": "web_search", "arguments": {"query": "INE IPC 2026"}}


def test_a_long_page_reaches_the_prompt_as_its_relevant_paragraphs():
    """The forecast table was past the first screen of menus: the agent saw
    16000 chars of boilerplate and read on with offsets, step after step."""
    menu = "\n".join(f"Menu item number {i} about cookies and navigation" for i in range(600))
    table = "Spain HICP inflation projections: 2026 2.1%, 2027 1.9%, 2028 2.0%"
    page = json.dumps({"url": "https://bde.es", "status": 200, "content": menu + "\n" + table})
    out = json.loads(page_excerpt(page, terms_of("prognoz", "Spain HICP inflation projections")))
    assert table in out["content"]
    assert len(out["content"]) <= 6100 < len(menu)
    assert "read_observation" in out["excerpt"]


class Native:
    """A backend that speaks native tools, like the real one."""
    native_tools = True

    def __init__(self, script):
        self.script = {k: list(v) for k, v in script.items()}
        self.seen = []

    def factory(self, config, budget, store):
        self.budget = budget
        return self

    def ask(self, role, system, prompt, schema=None, avoid_families=None, tier_hint=None,
            prefer_model=None, tools=None, deadline_s=None, **hints):
        self.seen.append({"role": role, "system": system, "prompt": prompt, "tools": tools,
                          "deadline_s": deadline_s, "avoid": avoid_families, "prefer": prefer_model})
        self.budget.reserve()
        value = self.script[role].pop(0)
        return Answer(value if isinstance(value, str) else json.dumps(value), "llama", "prov/llama")


FILLER = "\n".join(f"Navigation link {i} to other sections of the site" for i in range(800))
PAGE = FILLER + "\nSpain inflation 2026: 2.1%"  # what a fetched page says here


def span_of(content, needle):
    """Evidence naming the span of a fetched text that holds needle."""
    from waypost.swarm.documents import doc_id_of, segment_text
    spans = segment_text(content)
    index = next(i for i, s in enumerate(spans) if needle in s["text"])
    return {"span_ids": [f"{doc_id_of(chr(10).join(s['text'] for s in spans))}:s{index}"]}


@pytest.fixture(autouse=True)
def _fake_fetch(monkeypatch):
    from waypost.swarm.tools import WorkspaceTools
    monkeypatch.setattr(WorkspaceTools, "_fetch_url", lambda self, url, offset=0: json.dumps(
        {"url": url, "status": 200, "content": PAGE}))


def test_agents_get_functions_not_a_schema_and_see_page_excerpts(tmp_path):
    backend = Native({
        "t:goal:1": [{"kind": "tool", "tool": "fetch_url", "arguments": {"url": "https://bde.es"}},
                     {"kind": "final", "answer": "2,1 % в 2026", "work_kind": "research"}],
        "v:goal:1": [{"kind": "final", "answer": "VERIFIED"}]})
    SwarmEngine(tmp_path, SwarmConfig(engine="swarm", allow_python=False), backend.factory).run(
        "Spain inflation forecast 2026")
    agent = [c for c in backend.seen if c["role"] == "t:goal:1"]
    assert all(c["tools"] for c in agent)
    assert "SCHEMA:" not in agent[0]["system"] and "Return ONLY a JSON" not in agent[0]["system"]
    after_fetch = agent[1]["prompt"]
    assert "Spain inflation 2026: 2.1%" in after_fetch
    assert len(after_fetch) < 12000  # the page alone was 40000+


def test_a_full_board_does_not_flood_an_agents_brief(tmp_path):
    engine = SwarmEngine(tmp_path, SwarmConfig(engine="swarm"), Native({}).factory)
    engine.state = {"tasks": {}, "board": [], "records": {}}
    engine._new_task("goal", "Big goal", kind="research")
    for i in range(30):
        t = engine._new_task(f"goal.t{i}", f"subtask {i}", kind="research", parent="goal")
        t.update(status="done", result="x" * 5000)
        engine.state["board"].append({"id": i + 1, "kind": "fact", "text": "f" * 500, "author": "a"})
    brief = json.dumps(engine._board_brief(engine.state["tasks"]["goal.t0"]), ensure_ascii=False)
    assert len(brief) < 10000  # was 12 results x 800 + 60 posts x 500


def test_a_rejected_result_is_repaired_from_where_it_stopped(tmp_path):
    """A checker missing one quote sent the task back to an empty history:
    every search and page again. The repair keeps them and gets the list."""
    fetch = {"kind": "tool", "tool": "fetch_url", "arguments": {"url": "https://bde.es"}}
    backend = Native({
        "t:goal:1": [fetch, {"kind": "final", "answer": "2,1 %", "work_kind": "research"}],
        "v:goal:1": [{"kind": "final", "answer": "PROBLEMS:\n- no quote for 2026"}],
        "t:goal:2": [{"kind": "final", "answer": "2,1 % (Spain inflation 2026: 2.1%)",
                      "work_kind": "research"}],
        "v:goal:2": [{"kind": "final", "answer": "PROBLEMS:\n- still no date"}],
        "t:goal:3": [{"kind": "final", "answer": "2,1 % (2026-09)", "work_kind": "research"}],
        "v:goal:3": [{"kind": "final", "answer": "PROBLEMS:\n- x"}]})
    SwarmEngine(tmp_path, SwarmConfig(engine="swarm", allow_python=False), backend.factory).run(
        "Spain inflation forecast 2026")
    repair = next(c for c in backend.seen if c["role"] == "t:goal:2")["prompt"]
    assert "Add source URLs" in repair and "https://bde.es" in repair  # its own earlier step
    assert [c["role"] for c in backend.seen].count("t:goal:2") == 1  # no second fetch
    recheck = next(c for c in backend.seen if c["role"] == "v:goal:2")
    assert "problems_found_last_time" in recheck["prompt"] and "is a repair" in recheck["system"]


def _split(*ids, deps=None):
    deps = deps or {}
    return {"kind": "split", "subtasks": [
        {"id": i, "goal": f"find {i}", "kind": "write" if i == "summary" else "research",
         "depends_on": deps.get(i, [])} for i in ids]}


def _final(text, kind="research"):
    return {"kind": "final", "answer": text, "work_kind": kind}


OK = {"kind": "final", "answer": "VERIFIED"}


@pytest.mark.parametrize("publication", ["board_post", "finish", "quoted_answer"])
def test_checker_can_use_another_agents_saved_passage(tmp_path, publication):
    url, quote = "https://bde.es", "Spain inflation 2026: 2.1%"
    claim = {"claim": "Forecast 2.1%", "evidence": [span_of(PAGE, quote)]}
    answer = _final(f"Forecast 2.1% ({url})")
    author = [{"kind": "tool", "tool": "fetch_url", "arguments": {"url": url}},
              {"kind": "tool", "tool": "read_observation", "arguments": {"observation_id": "obs-1", "offset": 800}}]
    if publication == "finish":
        answer["checked_claims"] = [claim]
    elif publication == "quoted_answer":
        answer = _final(f"Forecast 2.1% ({url}). Source: «{quote}».")
    else:
        author.append({"kind": "tool", "tool": "board_post", "arguments": {
            "kind": "fact", "text": claim["claim"], **claim["evidence"][0]}})
    checker = [{"kind": "tool", "tool": "read_board_source", "arguments": {"entry_id": 1}},
               {"kind": "tool", "tool": "read_observation", "arguments": {"observation_id": "obs-1"}},
               {**OK, "checked_claims": [claim]}]
    backend = Native({"t:goal:1": [*author, answer], "v:goal:1": checker})
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm"), backend.factory).run("Spain inflation 2026")
    assert state["status"] == "completed"
    assert state["board"][0]["source"]["content"] == quote
    assert state["board"][0]["source"]["url"] == url
    assert "attached_sources" in next(c for c in backend.seen if c["role"] == "v:goal:1")["prompt"]
    saved = json.loads((tmp_path / "state.json").read_text())
    assert saved["board"][0] == state["board"][0]


def test_rephrased_searches_end_in_a_verified_answer(tmp_path, monkeypatch):
    from waypost.swarm.excerpt import RESEARCH_IDLE_STEPS
    from waypost.swarm.tools import WorkspaceTools

    url = "https://bde.es"
    monkeypatch.setattr(WorkspaceTools, "_web_search", lambda self, query: json.dumps({
        "query": query, "status": "ok", "results": [{"url": url, "title": query}]}))
    fetch = {"kind": "tool", "tool": "fetch_url", "arguments": {"url": url}}
    searches = [{"kind": "tool", "tool": "web_search", "arguments": {"query": f"Spain HICP {i}"}}
                for i in range(RESEARCH_IDLE_STEPS)]
    answer = "Spain inflation 2026: 2.1% (https://bde.es)"
    backend = Native({
        "t:goal:1": [fetch, *searches, _final(answer)],
        "v:goal:1": [fetch, {**OK, "checked_claims": [{"claim": "2.1%", "evidence": [
            span_of(PAGE, "Spain inflation 2026: 2.1%")]}]}]})
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm"), backend.factory).run("Spain inflation 2026")
    assert state["status"] == "completed" and state["draft"] == answer
    wrap = [c for c in backend.seen if c["role"] == "t:goal:1"][-1]
    assert [s["function"]["name"] for s in wrap["tools"]] == ["finish"]
    assert "opened_sources" in wrap["prompt"] and "Spain inflation 2026: 2.1%" in wrap["prompt"]


def test_reading_new_source_sections_can_continue_past_the_stall_threshold():
    from waypost.swarm.excerpt import RESEARCH_IDLE_STEPS, stalled_research_sources

    def read(tool, data):
        return [{"action": {"tool": tool}}, {"observation": json.dumps(data)}]

    page = {"url": "https://example.org/report", "status": 200, "content": "Long report"}
    history = read("fetch_url", page)
    for n in range(RESEARCH_IDLE_STEPS + 2):
        section = read("read_observation", {"url": page["url"], "offset": n * 8000, "content": str(n)})
        history.extend(section)
        assert stalled_research_sources(history, set()) is None
    history.extend(section * RESEARCH_IDLE_STEPS)
    assert stalled_research_sources(history, set()) == [{"url": page["url"], "content": "Long report"}]


def test_a_summary_is_written_from_partial_sources_instead_of_blocking(tmp_path):
    """Live: four of five sources partial, the summary 'blocked', no answer."""
    rejected = {"kind": "final", "answer": "PROBLEMS:\n- no quote"}
    backend = Native({
        "t:goal:1": [_split("ine", "ecb", "summary", deps={"summary": ["ine", "ecb"]})],
        "t:goal.ine:1": [_final("INE 2,1 %")], "v:goal.ine:1": [OK],
        **{f"t:goal.ecb:{i}": [_final("ECB 1,9 %?")] for i in (1, 2, 3)},
        **{f"v:goal.ecb:{i}": [rejected] for i in (1, 2, 3)},
        "t:goal.summary:1": [_final("2026: INE 2,1 %; ЕЦБ 1,9 % (не подтверждено)", "write")],
        "v:goal.summary:1": [OK],
        "t:goal:2": [_final("Итог: INE 2,1 %; ЕЦБ не подтверждён", "write")], "v:goal:2": [OK]})
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", allow_python=False),
                        backend.factory).run("Inflation")
    assert state["tasks"]["goal.ecb"]["status"] == "partial"
    assert state["tasks"]["goal.summary"]["status"] == "done"
    summary = next(c for c in backend.seen if c["role"] == "t:goal.summary:1")["prompt"]
    assert "dependency_results" in summary and "ECB 1,9 %?" in summary
    assert state["draft"].startswith("Итог")


def test_a_task_that_used_its_time_ends_with_what_it_found(tmp_path, monkeypatch):
    import time as _time
    from waypost.swarm.tools import WorkspaceTools

    def slow(self, url, offset=0):
        _time.sleep(0.3)
        return json.dumps({"url": url, "status": 200, "content": "INE 2.1%"})
    monkeypatch.setattr(WorkspaceTools, "_fetch_url", slow)
    step = {"kind": "tool", "tool": "fetch_url", "arguments": {"url": "https://ine.es"},
            "working_summary": "INE: 2,1 % for 2026 (ine.es)"}
    backend = Native({"t:goal:1": [_split("ine", "bde")],
                      "t:goal.ine:1": [step, step, _final("never")],
                      "t:goal.bde:1": [_final("BdE 2,0 %")], "v:goal.bde:1": [OK],
                      "t:goal:2": [_final("Итог: BdE 2,0 %; INE — не успели", "write")],
                      "v:goal:2": [OK]})
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", allow_python=False, task_seconds=0.2,
                                              concurrency=1, adaptive_concurrency=False),
                        backend.factory).run("Inflation")
    ine = state["tasks"]["goal.ine"]
    assert ine["status"] == "partial" and ine["assessment"] == "time_limit"
    assert "INE: 2,1 % for 2026" in ine["result"]
    assert [c["role"] for c in backend.seen].count("t:goal.ine:1") == 1  # stopped, no second step
    assert state["draft"].startswith("Итог")


def test_an_unsplit_goal_keeps_the_whole_run(tmp_path):
    """Live: a goal worked whole was stopped at its 540 s share of 1800 s."""
    backend = Native({"t:goal:1": [_final("ok", "write")], "v:goal:1": [OK]})
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", allow_python=False, task_seconds=0.000001),
                        backend.factory).run("x")
    assert state["status"] == "completed"
    assert all(c["deadline_s"] is None for c in backend.seen)  # nothing finite to tell the router


def test_at_the_end_of_the_run_the_answer_is_put_together_from_what_is_ready(tmp_path, monkeypatch):
    from waypost.swarm import stigmergy

    backend = Native({
        "t:goal:1": [_split("ine", "bde")],
        "t:goal:2": [_final("По INE и Банку Испании данных собрать не успели", "write")],
        "v:goal:2": [OK]})
    # The synthesis window opens once the goal has split.
    monkeypatch.setattr(stigmergy.StigmergyMixin, "_in_synthesis_window",
                        lambda self: bool(self._tasks().get("goal", {}).get("children")))
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", allow_python=False),
                        backend.factory).run("Inflation")
    roles = [c["role"] for c in backend.seen]
    assert "t:goal.ine:1" not in roles and "t:goal:2" in roles
    assert state["tasks"]["goal.ine"]["assessment"] == "time_limit"
    assert state["draft"].startswith("По INE")


def test_a_run_out_of_budget_hands_over_what_was_found(tmp_path):
    backend = Native({
        "t:goal:1": [_split("ine", "bde")],
        "t:goal.ine:1": [_final("INE 2,1 %")], "v:goal.ine:1": [OK],
        "t:goal.bde:1": [_final("BdE 2,0 %")], "v:goal.bde:1": [OK]})
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", allow_python=False, max_calls=4,
                                              concurrency=1), backend.factory).run("Inflation")
    assert state["status"] == "partial"
    assert "INE 2,1 %" in state["draft"] and "time ran out" in state["draft"]
    assert (tmp_path / "result.md").exists()


# ------------------------------------------------ swarm and router together


def test_the_router_never_spends_longer_than_the_caller_can_wait():
    from waypost.executor import Executor
    from waypost.schemas import ChatMessage, ChatRequest

    req = ChatRequest(messages=[ChatMessage(role="user", content="x")], latency_class="batch",
                      deadline_s=45.0)
    assert Executor.budget_for(_bare_executor(), req) == 45.0
    assert "deadline_s" not in req.provider_payload("m")


def _bare_executor():
    from waypost.executor import DEADLINE_S, Executor
    e = object.__new__(Executor)
    e.deadlines = dict(DEADLINE_S)
    return e


def test_capacity_counts_the_models_a_tool_step_could_go_to_now(tmp_path):
    from waypost.breaker import CircuitBreaker
    from waypost.ledger import Ledger
    from waypost.registry import Offering, Registry
    from waypost.router import Router
    from waypost.schemas import Capability

    def model(name, **kw):
        kw.setdefault("caps", {Capability.TOOLS, Capability.JSON})
        return Offering(provider=name, model_id=name, base_url="http://h/v1", limit_rpd=100, **kw)
    ready, small, no_tools = model("a"), model("b", ctx_window=2000), model("c", caps={Capability.JSON})
    ledger = Ledger(str(tmp_path / "r.db"))
    for o in (ready, small, no_tools):
        ledger.register(o)
    router = Router(Registry([ready, small, no_tools]), ledger, CircuitBreaker(), stochastic=False)
    assert [o.key for o in router.capacity(tokens=6000)] == ["a/a"]


def test_agents_at_work_follow_the_routers_capacity(tmp_path):
    class Capable(Native):
        def capacity(self, tokens=6000):
            return 4

    backend = Capable({"t:goal:1": [_final("ok", "write")], "v:goal:1": [OK]})
    SwarmEngine(tmp_path, SwarmConfig(engine="swarm", allow_python=False), backend.factory).run("x")
    events = [json.loads(l) for l in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert {"slots": 4, "models_ready": 4} in [
        {k: e[k] for k in ("slots", "models_ready")} for e in events if e["event"] == "concurrency"]


def test_an_agent_tells_the_router_how_long_it_can_wait(tmp_path):
    backend = Native({
        "t:goal:1": [{"kind": "split", "subtasks": [
            {"id": "a", "goal": "find a", "kind": "write"}, {"id": "b", "goal": "find b", "kind": "write"}]}],
        "t:goal.a:1": [_final("A", "write")], "v:goal.a:1": [OK],
        "t:goal.b:1": [_final("B", "write")], "v:goal.b:1": [OK],
        "t:goal:2": [_final("A+B", "write")], "v:goal:2": [OK]})
    SwarmEngine(tmp_path, SwarmConfig(engine="swarm", allow_python=False, task_seconds=300),
                backend.factory).run("x")
    sub = next(c for c in backend.seen if c["role"] == "t:goal.a:1")
    assert 0 < sub["deadline_s"] <= 300


def test_an_agent_out_of_steps_writes_up_what_it_found(tmp_path):
    """Live: 40 steps of research, the step budget raised as the run's own,
    and the run ended with nothing at all."""
    look = {"kind": "tool", "tool": "fetch_url", "arguments": {"url": "https://bde.es"}}
    backend = Native({"t:goal:1": [look, look],
                      "t:goal:1:wrap": [_final("BdE: 2,0 % в 2026 (bde.es); ЕЦБ не найден")]})
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", allow_python=False, max_steps=2),
                        backend.factory).run("Inflation")
    assert state["status"] == "partial"
    assert "BdE: 2,0 % в 2026" in state["draft"] and "steps are used up" in state["draft"]
    wrap = next(c for c in backend.seen if c["role"] == "t:goal:1:wrap")
    assert [t["function"]["name"] for t in wrap["tools"]] == ["finish"]


def test_a_tool_step_is_not_failed_for_its_language():
    """Live: every agent step whose note beside the call was English, on a
    Russian task, escalated 2-4 times as language_mismatch."""
    from waypost.schemas import ChatMessage, ChatRequest
    from waypost.verify import Verifier
    from waypost.classify import classify_l0

    req = ChatRequest(messages=[ChatMessage(role="user", content="Прогноз инфляции в Испании " * 20)],
                      tools=tool_specs({"web_search"}, swarm=True, read_only=False))
    note = "I will search the Banco de Espana site for the June 2026 projections table " * 3
    body = {"choices": [{"finish_reason": "tool_calls", "message": {"content": note, "tool_calls": [
        {"type": "function", "function": {"name": "web_search", "arguments": '{"query": "bde"}'}}]}}]}
    assert Verifier().verify(req, classify_l0(req), body).ok


def test_only_the_goal_is_told_to_split_and_subtasks_see_their_siblings(tmp_path):
    engine = SwarmEngine(tmp_path, SwarmConfig(engine="swarm"), Native({}).factory)
    engine.state = {"tasks": {}, "board": [], "records": {}}
    goal = engine._new_task("goal", "Five sources", kind="auto")
    assert "how_to_start" in engine._board_brief(goal)
    a = engine._new_task("goal.a", "source A", kind="research", parent="goal")
    engine._new_task("goal.b", "source B", kind="research", parent="goal")
    goal["children"] = ["goal.a", "goal.b"]
    brief = engine._board_brief(a)
    assert "how_to_start" not in brief
    assert [s["id"] for s in brief["sibling_tasks"]] == ["goal.b"]


def test_rereading_a_page_gives_its_text_not_escaped_json():
    from waypost.swarm.engine import REREAD_CHARS, _reread
    page = json.dumps({"url": "https://bde.es", "content": "Inflación é " * 3000})
    out = json.loads(_reread(page, "obs-3", 100))
    assert out["content"].startswith("ión é") or "é" in out["content"]
    assert "\\u00e9" not in _reread(page, "obs-3", 0)
    assert len(out["content"]) == REREAD_CHARS and out["url"] == "https://bde.es"


def test_the_same_page_fetched_again_counts_as_nothing_new():
    from waypost.swarm.engine import _observation_digest
    a = json.dumps({"url": "u", "content": "x", "fetched_at": "10:00", "cache_hit": False})
    b = json.dumps({"url": "u", "content": "x", "fetched_at": "10:05", "cache_hit": True})
    assert _observation_digest(a) == _observation_digest(b)


def test_calls_are_kept_back_for_the_summary(tmp_path):
    """Live: four source agents spent all 200 calls; the summary had none."""
    engine = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", max_calls=200), Native({}).factory)
    engine.state = {"tasks": {}, "board": [], "records": {}, "calls": 150}
    from waypost.swarm.llm import Budget
    engine.budget = Budget(engine.config, engine.state, engine.store)
    goal = engine._new_task("goal", "g", kind="auto")
    src = engine._new_task("goal.a", "source", kind="research", parent="goal")
    goal["children"] = ["goal.a"]
    assert not engine._in_synthesis_window() and engine._task_left(src) > 0
    engine.state["calls"] = 170  # 30 left, the reserve
    assert engine._in_synthesis_window() and engine._task_left(src) <= 0
    assert engine._task_left(goal) > 0
    # Its checker still runs: a delivered source is not thrown away unverified...
    assert engine._task_left(src, checking=True) > 0
    engine.state["calls"] = 190  # ...until only the summary's own calls are left
    assert engine._task_left(src, checking=True) <= 0


def test_only_the_goal_and_its_combiner_use_the_reserve(tmp_path):
    engine = SwarmEngine(tmp_path, SwarmConfig(engine="swarm"), Native({}).factory)
    engine.state = {"tasks": {}, "board": [], "records": {}}
    goal = engine._new_task("goal", "g", kind="auto")
    ecb = engine._new_task("goal.ecb", "ECB", kind="research", parent="goal")
    combine = engine._new_task("goal.combine", "combine", kind="write", parent="goal",
                               depends_on=["goal.ecb"])
    find = engine._new_task("goal.ecb.find", "find", kind="research", parent="goal.ecb")
    verify = engine._new_task("goal.ecb.verify", "verify", kind="check", parent="goal.ecb",
                              depends_on=["goal.ecb.find"])
    goal["children"] = ["goal.ecb", "goal.combine"]
    ecb["children"] = ["goal.ecb.find", "goal.ecb.verify"]
    assert not engine._is_source_work(goal) and not engine._is_source_work(combine)
    assert all(engine._is_source_work(t) for t in (ecb, find, verify))


def test_a_split_task_out_of_time_hands_on_its_subtasks_findings(tmp_path):
    engine = SwarmEngine(tmp_path, SwarmConfig(engine="swarm"), Native({}).factory)
    engine.state = {"tasks": {}, "board": [], "records": {}}
    engine._new_task("goal", "g", kind="auto")
    ecb = engine._new_task("goal.ecb", "ECB", kind="research", parent="goal")
    find = engine._new_task("goal.ecb.find", "find", kind="research", parent="goal.ecb")
    find.update(status="partial", result="ECB Sept 2026: Spain HICP 2.1 % in 2026")
    ecb["children"] = ["goal.ecb.find"]
    engine._time_up(ecb, "the run's remaining time is kept for the final answer")
    assert "ECB Sept 2026" in ecb["result"] and ecb["status"] == "partial"


def test_a_narrating_agent_is_asked_to_call_a_function(tmp_path):
    backend = Native({"t:goal:1": ["First I will look at the Bank of Spain site.",
                                   _final("BdE: 2,0 % (2026)", "write")],
                      "v:goal:1": [OK]})
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", allow_python=False),
                        backend.factory).run("x")
    assert state["draft"] == "BdE: 2,0 % (2026)"
    again = [c for c in backend.seen if c["role"] == "t:goal:1"][1]["prompt"]
    assert "called no function" in again


def test_a_text_answer_to_a_russian_user_is_still_language_checked():
    from waypost.classify import classify_l0
    from waypost.schemas import ChatMessage, ChatRequest
    from waypost.verify import Verifier

    req = ChatRequest(messages=[ChatMessage(role="user", content="Расскажи про инфляцию в Испании " * 20)],
                      tools=tool_specs({"web_search"}, swarm=False, read_only=True))
    english = "Inflation in Spain is expected to slow down over the next years according to " * 3
    body = {"choices": [{"finish_reason": "stop", "message": {"content": english}}]}
    assert Verifier().verify(req, classify_l0(req), body).reason == "language_mismatch"


def test_a_summary_combines_what_it_has_instead_of_searching_again(tmp_path):
    """Live: the combining task re-searched all five sources for 25 steps."""
    backend = Native({
        "t:goal:1": [_split("ine", "summary", deps={"summary": ["ine"]})],
        "t:goal.ine:1": [_final("INE 2,1 %")], "v:goal.ine:1": [OK],
        "t:goal.summary:1": [_final("Итог: INE 2,1 %", "write")], "v:goal.summary:1": [OK],
        "t:goal:2": [_final("Итог: INE 2,1 %", "write")], "v:goal:2": [OK]})
    SwarmEngine(tmp_path, SwarmConfig(engine="swarm", allow_python=False), backend.factory).run("x")
    names = lambda role: {t["function"]["name"] for t in next(
        c for c in backend.seen if c["role"] == role)["tools"]}
    assert "fetch_url" in names("t:goal.ine:1")
    assert not names("t:goal.summary:1") & {"web_search", "fetch_url"}
    assert "read_task_result" in names("t:goal.summary:1")
    assert not names("t:goal:2") & {"web_search", "fetch_url"}  # the goal integrating its subtasks
    assert "fetch_url" in names("v:goal.summary:1")  # its checker still opens sources


def test_a_branch_shares_one_clock_however_it_is_split(tmp_path):
    """Live: research then verify, 9 min each, and 7 more to integrate."""
    import time
    engine = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", task_seconds=600, max_seconds=None, max_calls=None), Native({}).factory)
    engine.state = {"tasks": {}, "board": [], "records": {}}
    goal = engine._new_task("goal", "g", kind="auto")
    ecb = engine._new_task("goal.ecb", "ECB", kind="research", parent="goal")
    find = engine._new_task("goal.ecb.find", "find", kind="research", parent="goal.ecb")
    other = engine._new_task("goal.ine", "INE", kind="research", parent="goal")
    goal["children"] = ["goal.ecb", "goal.ine"]
    ecb["children"] = ["goal.ecb.find"]
    ecb["first_started"] = time.time() - 500  # the branch began 500 s ago
    assert engine._task_left(find) < 101  # not a fresh 600 s of its own
    assert engine._task_left(ecb) < 101
    assert engine._task_left(other) > 590  # another branch keeps its own


def test_a_summary_does_not_split_into_new_research(tmp_path):
    """Live: with no web tools a summary split into research_2026, _2027, …"""
    backend = Native({
        "t:goal:1": [_split("ine", "summary", deps={"summary": ["ine"]})],
        "t:goal.ine:1": [_final("INE 2,1 %")], "v:goal.ine:1": [OK],
        "t:goal.summary:1": [_split("again", "more")],  # an old-style split it was not offered
        "t:goal.summary:2": [_final("Итог: INE 2,1 %", "write")], "v:goal.summary:2": [OK],
        "t:goal:2": [_final("Итог: INE 2,1 %", "write")], "v:goal:2": [OK]})
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", allow_python=False),
                        backend.factory).run("x")
    summary = next(c for c in backend.seen if c["role"] == "t:goal.summary:1")
    assert "split" not in {t["function"]["name"] for t in summary["tools"]}
    assert "goal.summary.again" not in state["tasks"]
    assert state["tasks"]["goal.summary"]["status"] == "done"


def test_the_summary_writes_its_answer_before_the_run_ends(tmp_path):
    """Live: the summary kept working until the calls ran out and the run
    ended with each source's findings and no answer."""
    busy = [{"kind": "tool", "tool": "board_post", "arguments": {"kind": "fact", "text": f"note {i}"}}
            for i in range(300)]
    backend = Native({
        "t:goal:1": [_split("ine", "summary", deps={"summary": ["ine"]})],
        "t:goal.ine:1": [_final("INE 2,1 %")], "v:goal.ine:1": [OK],
        "t:goal.summary:1": busy,
        "t:goal.summary:1:wrap": [_final("Итог: инфляция 2,1 % (INE), не подтверждено", "write")]})
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", allow_python=False, max_calls=100,
                                              max_steps=None, concurrency=1),
                        backend.factory).run("Inflation")
    assert state["calls"] <= 100
    assert "Итог: инфляция 2,1 %" in state["draft"]
    assert "time ran out before the final answer" not in state["draft"]
    assert "## goal.ine" not in state["draft"]  # the answer, not the list of sources
    assert state["status"] == "partial"


def test_only_disputed_forecast_returns_to_checker(tmp_path, monkeypatch):
    from waypost.swarm.tools import WorkspaceTools

    urls = ["https://forecast.test/2026", "https://forecast.test/2027"]
    passages = ["2026 annual average 2.1%", "2027 annual average 1.9%"]
    # A wrong figure can no longer be attached to a span that lacks it (the
    # code checks); what a checker still disputes is a figure put on the wrong year.
    wrong = "2028 annual average 1.9%"
    monkeypatch.setattr(WorkspaceTools, "_fetch_url", lambda self, url, offset=0: json.dumps(
        {"status": 200, "url": url, "content": passages[urls.index(url)]}))

    def claim(text, n, obs, **kw):
        return {"claim": text, "entry_id": n, "evidence": [span_of(passages[n-1], passages[n-1])], **kw}

    def read(n):
        return {"kind": "tool", "tool": "read_board_source", "arguments": {"entry_id": n}}

    def answer(year2):
        return f"{passages[0]} ({urls[0]})\n{year2} ({urls[1]})"

    author = [{"kind": "tool", "tool": "fetch_url", "arguments": {"url": u}} for u in urls]
    published = [claim(passages[0], 1, "obs-1"), claim(wrong, 2, "obs-2")]
    for c in published:
        c.pop("entry_id")
    backend = Native({
        "t:goal:1": author + [{**_final(answer(wrong)), "checked_claims": published}],
        "v:goal:1": [read(1), read(2), {**_final("PROBLEMS: wrong 2027 figure"), "checked_claims": [
            claim(passages[0], 1, "obs-1", verdict="confirmed"),
            claim(wrong, 2, "obs-2", verdict="disputed", reason="The source gives 1.9%.")]}],
        "t:goal:2": [{**_final(answer(passages[1])), "checked_claims": [claim(passages[1], 2, "obs-2")]}],
        "v:goal:2": [read(2), {**OK, "checked_claims": [claim(passages[1], 2, "obs-1", verdict="confirmed")]}]})
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm"), backend.factory).run("Report both forecasts")
    assert state["status"] == "completed"
    first, second = state["board"][:2]
    assert first["receipt"]["checker"] == "v:goal:1"
    assert second["receipt"]["checker"] == "v:goal:2"
    assert first["status"] == second["status"] == "confirmed"
    assert second["text"] == passages[1]
    assert len([x for x in backend.seen if x["role"] == "v:goal:2"]) == 2


@pytest.mark.parametrize("slots", [1, 2])
def test_question_is_picked_up_and_answered_on_its_original_entry(tmp_path, slots):
    from threading import Event

    peer_started = Event()
    question = {"kind": "tool", "tool": "ask_peer", "arguments": {"kind": "write", "question": "Name the units"}}
    peer = "goal.peer~1"
    class PeerBackend(Native):
        def ask(self, role, *args, **kwargs):
            if role == f"t:{peer}:1":
                peer_started.set()
            elif slots == 2 and role == "t:goal:1" and self.seen:
                assert peer_started.wait(3), "peer must start while the author is still working"
            return super().ask(role, *args, **kwargs)
    backend = PeerBackend({
        "t:goal:1": [question, question, _final("Draft of table.", "write")],
        f"t:{peer}:1": [_final("Percent.", "write")], f"v:{peer}:1": [OK],
        "t:goal:2": [_final("Table in percent.", "write")], "v:goal:2": [OK], "v:goal:1": [OK]})
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", concurrency=slots, adaptive_concurrency=False),
                        backend.factory).run("Draft a table")
    assert state["status"] == "completed"
    delivered = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert any(e["event"] == "result_delivered" and e["sender"] == peer and
               e["recipient"].startswith("t:goal:") and e["text"] == "Percent." for e in delivered)
    assert peer_started.is_set() and state["tasks"][peer]["attempts"] == 1
    questions = [e for e in state["board"] if e["kind"] == "question"]
    assert len(questions) == 1 and questions[0]["answer"] == "Percent." and questions[0]["verified"]
    assert any("Percent." in c["prompt"] for c in backend.seen if c["role"].startswith("t:goal:"))


def test_peer_can_direct_another_role_and_propose_the_verified_run_answer(tmp_path):
    def tool(name, **arguments):
        return {"kind": "tool", "tool": name, "arguments": arguments}

    post = tool("board_post", kind="assumption", text="The period of the number is unclear.")
    assign = tool("ask_peer", kind="check", entry_id=1, question="Identify the period", reason="The label is ambiguous.")
    consult = tool("ask_peer", kind="write", entry_id=1, question="Compare the two labels", reason="One is a monthly label.")
    reply = tool("board_post", kind="decision", entry_id=1, to_task="goal", resolved=True, text="Use December to December.")
    candidate = tool("propose_finish", answer="The period is December to December.",
                     coverage="Identifies the period asked for in the table.", entry_ids=[1, 2, 3], work_kind="write")
    peer, analyst = "goal.peer~2", "goal.peer~3"
    backend = Native({
        "t:goal:1": [post, assign, _final("Preliminary draft.", "write")],
        f"t:{peer}:1": [consult, consult, reply, candidate, _final("Compared the heading.", "write")],
        f"v:{peer}:1": [OK],
        f"t:{analyst}:1": [_final("December to December.", "write")],
        f"v:{analyst}:1": [OK],
        "v:goal:2:proposal4": [OK],
    })
    engine = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", concurrency=1, adaptive_concurrency=False), backend.factory)
    state = engine.run("Identify the reporting period in the table.")
    assert state["status"] == "completed" and state["draft"] == candidate["arguments"]["answer"]
    first, question, followup, proposal = state["board"][:4]
    assert first["comments"] == [{"author": f"t:{peer}:1", "text": "Use December to December.", "to_task": "goal"}]
    assert question["role"] == "check" and followup["role"] == "write" and followup["reply_to"] == 1
    assert followup["author"] == f"t:{peer}:1" and followup["responder"] == f"t:{analyst}:1"
    assert proposal["author"] == f"t:{peer}:1" and proposal["reviewer"] == "v:goal:2:proposal4"
    assert proposal["status"] == "confirmed" and proposal["entry_ids"] == [1, 2, 3]
    review = next(c for c in backend.seen if c["role"] == proposal["reviewer"])
    assert state["task"] in review["prompt"] and first["comments"][0]["text"] in review["prompt"]
    assert not any(c["role"] == "t:goal:2" for c in backend.seen)


def test_review_agent_can_open_question_before_accepting_proposal(tmp_path):
    candidate = {"kind": "tool", "tool": "propose_finish", "arguments": {
        "answer": "Final table.", "coverage": "Includes the period.", "work_kind": "write"}}
    question = {"kind": "tool", "tool": "ask_peer", "arguments": {
        "kind": "check", "question": "Is the heading present?", "entry_id": 1, "reason": "Check the heading."}}
    backend = Native({
        "t:goal:1": [candidate, _final("Draft.", "write")],
        "v:goal:1:proposal1": [question, OK],
        "t:goal.peer~2:1": [_final("Heading present.", "write")], "v:goal.peer~2:1": [OK],
        "v:goal:2:proposal1": [OK],
    })
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", concurrency=1, adaptive_concurrency=False), backend.factory).run("Make a table")
    assert state["status"] == "completed" and state["draft"] == "Final table."
    assert state["board"][1]["author"] == "v:goal:1:proposal1"
    assert "Heading present." in next(c for c in backend.seen if c["role"] == "v:goal:2:proposal1")["prompt"]
    # The reviewer's question paused the goal; it cost the goal no attempt.
    goal = state["tasks"]["goal"]
    assert goal["attempts"] == 2 and goal["free_attempts"] == 1


def test_an_agent_can_reject_the_proposal_and_another_repairs_the_goal(tmp_path):
    candidate = {"kind": "tool", "tool": "propose_finish", "arguments": {
        "answer": "Incomplete table.", "coverage": "All columns.", "work_kind": "write"}}
    backend = Native({
        "t:goal:1": [candidate, _final("Draft.", "write")],
        "v:goal:1:proposal1": [_final("PROBLEMS: Missing units column.", "write")],
        "t:goal:2": [_final("Table with units.", "write")], "v:goal:2": [OK],
    })
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm"), backend.factory).run("Make a table with units.")
    assert state["status"] == "completed" and state["draft"] == "Table with units."
    assert state["board"][0]["status"] == "disputed" and state["board"][0]["findings"] == ["Missing units column."]
    assert "Missing units column." in next(c for c in backend.seen if c["role"] == "t:goal:2")["prompt"]


def test_a_checker_objects_in_its_verdict_not_by_addressing_the_author(tmp_path):
    """An addressed objection from a checker put the draft on hold, threw the
    checker's verdict away and cost the author an attempt; objections go in
    the PROBLEMS verdict, which sends the work back as a repair."""
    decision = {"kind": "tool", "tool": "board_post", "arguments": {"kind": "decision", "text": "Use annual rate"}}
    objection = {"kind": "tool", "tool": "board_post", "arguments": {
        "kind": "decision", "entry_id": 1, "to_task": "goal", "text": "Use the period in the heading instead."}}
    backend = Native({
        "t:goal:1": [decision, _final("Annual.", "write")],
        "v:goal:1": [objection, _final("PROBLEMS: Use the period in the heading instead.", "write")],
        "t:goal:2": [_final("December to December.", "write")], "v:goal:2": [OK],
    })
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm"), backend.factory).run("Label the period.")
    assert state["status"] == "completed" and state["draft"] == "December to December."
    repair = next(c["prompt"] for c in backend.seen if c["role"] == "t:goal:2")
    assert "Use the period in the heading instead." in repair and '"inbox"' not in repair
    assert "comments" not in state["board"][0] and not state["tasks"]["goal"].get("inbox")
    refused = state["records"]["v:goal:1"]["history"][1]["observation"]
    assert "error" in refused and "PROBLEMS verdict" in refused


def test_an_agent_opening_page_after_page_writes_up_at_the_step_limit(tmp_path, monkeypatch):
    """Live: every new page reset the idle count, so a source agent never
    stalled and spent all 40 steps; the board needed its figure at 15."""
    from waypost.swarm.excerpt import RESEARCH_WRAP_STEPS
    from waypost.swarm.tools import WorkspaceTools

    monkeypatch.setattr(WorkspaceTools, "_fetch_url", lambda self, url, offset=0: json.dumps(
        {"url": url, "status": 200, "content": f"Spain inflation 2026: 2.1% ({url})"}))
    pages = [{"kind": "tool", "tool": "fetch_url", "arguments": {"url": f"https://bde.es/{i}"}}
             for i in range(RESEARCH_WRAP_STEPS)]
    answer = "Spain inflation 2026: 2.1% (https://bde.es/0)"
    backend = Native({
        "t:goal:1": [*pages, _final(answer)],
        "v:goal:1": [pages[0], {**OK, "checked_claims": [{"claim": "2.1%", "evidence": [
            span_of("Spain inflation 2026: 2.1% (https://bde.es/0)", "2.1%")]}]}]})
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm"), backend.factory).run("Spain inflation 2026")
    calls = [c for c in backend.seen if c["role"] == "t:goal:1"]
    assert len(calls) == RESEARCH_WRAP_STEPS + 1
    assert [s["function"]["name"] for s in calls[-1]["tools"]] == ["finish"]
    assert f"used {RESEARCH_WRAP_STEPS} research steps" in json.dumps(calls[-1])
    assert len(calls[-2]["tools"]) > 1  # before the limit it keeps its tools
    assert state["status"] == "completed" and state["draft"] == answer


def test_a_single_offered_function_is_required_not_optional(tmp_path):
    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"finish_reason": "tool_calls", "message": {
            "content": None, "tool_calls": [{"type": "function", "function": {
                "name": "finish", "arguments": '{"answer": "2.1%"}'}}]}}],
            "router": {"provider": "groq", "model": "openai/gpt-oss-20b"}})

    finish = [s for s in tool_specs(set(), swarm=True, read_only=False) if s["function"]["name"] == "finish"]
    _llm(tmp_path, handler, tools=finish).run("go")
    assert sent["tool_choice"] == {"type": "function", "function": {"name": "finish"}}


def test_a_model_that_will_not_write_up_hands_the_write_up_to_another_family(tmp_path):
    """Live: Ollama's and Cloudflare's layers ignored the required finish;
    the agent asked for one more search and the task ended unconfirmed."""
    from waypost.swarm.excerpt import RESEARCH_WRAP_STEPS
    from waypost.swarm.tools import WorkspaceTools

    monkeypatch_fetch = lambda self, url, offset=0: json.dumps(  # noqa: E731
        {"url": url, "status": 200, "content": f"Spain inflation 2026: 2.1% ({url})"})
    WorkspaceTools._fetch_url, original = monkeypatch_fetch, WorkspaceTools._fetch_url
    try:
        pages = [{"kind": "tool", "tool": "fetch_url", "arguments": {"url": f"https://bde.es/{i}"}}
                 for i in range(RESEARCH_WRAP_STEPS)]
        answer = "Spain inflation 2026: 2.1% (https://bde.es/0)"
        backend = Native({
            "t:goal:1": [*pages, pages[0], _final(answer)],
            "v:goal:1": [pages[0], {**OK, "checked_claims": [{"claim": "2.1%", "evidence": [
                span_of("Spain inflation 2026: 2.1% (https://bde.es/0)", "2.1%")]}]}]})
        state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm"), backend.factory).run("Spain inflation 2026")
    finally:
        WorkspaceTools._fetch_url = original
    refused, retried = [c for c in backend.seen if c["role"] == "t:goal:1"][-2:]
    assert refused["prefer"] == "prov/llama" and not refused["avoid"]
    assert retried["avoid"] == ["llama"] and retried["prefer"] is None
    assert state["status"] == "completed" and state["draft"] == answer
