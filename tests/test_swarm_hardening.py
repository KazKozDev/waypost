"""Regression cases from the architecture review; no live model or web calls."""
import json
from pathlib import Path

import httpx
import pytest

from waypost.swarm import SwarmConfig, SwarmEngine
from waypost.swarm.evidence import evidence_errors, file_hashes, observations, source_attachment
from waypost.swarm.llm import Answer, Budget, RunInterrupted
from waypost.swarm.models import Action
from waypost.swarm.tools import WorkspaceTools


def final(answer, **kwargs):
    return {"kind": "final", "answer": answer, **kwargs}


def claim(excerpt="42", obs="obs-1"):
    return {"claim": "The result is 42", "evidence": [{"observation_id": obs, "excerpt": excerpt}]}


def span_of(content, needle):
    """Evidence naming the span of a fetched text that holds needle."""
    from waypost.swarm.documents import doc_id_of, segment_text
    spans = segment_text(content)
    index = next(i for i, s in enumerate(spans) if needle in s["text"])
    return {"span_ids": [f"{doc_id_of(chr(10).join(s['text'] for s in spans))}:s{index}"]}


def page_claim(content, needle, text="The result is 42"):
    return {"claim": text, "evidence": [span_of(content, needle)]}


def tool(name, **arguments):
    return {"kind": "tool", "tool": name, "arguments": arguments}


class Backend:
    def __init__(self, script):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls, self.prompts = [], {}

    def factory(self, config, budget, store):
        self.budget = budget
        return self

    def ask(self, role, system, prompt, **kwargs):
        self.calls.append(role)
        self.prompts.setdefault(role, []).append(prompt)
        value = self.script[role].pop(0)
        if isinstance(value, Exception):
            raise value
        self.budget.reserve()
        family = "qwen" if role.startswith("v:") else "llama"
        return Answer(json.dumps(value), family, family + "/model")


def execute(tmp_path, script, **settings):
    backend = Backend(script)
    engine = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", memory=False, **settings), backend.factory)
    state = engine.run("Research the supplied question")
    return engine, backend, state


def bare(tmp_path, **settings):
    engine = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", memory=False, **settings))
    engine.state = {"tasks": {}, "records": {}, "board": [], "round": 1, "calls": 0,
                    "reviews": [], "task": "Task", "draft": ""}
    engine.budget = Budget(engine.config, engine.state, engine.store)
    return engine


@pytest.mark.parametrize("observation", [
    tool("list_files"), tool("read_file", path="missing"),
    tool("fetch_url", url="https://example.org/source"),
])
def test_failed_or_irrelevant_tools_cannot_verify_research(tmp_path, monkeypatch, observation):
    monkeypatch.setattr(WorkspaceTools, "_fetch_url", lambda *a: json.dumps({"status": 429, "error": "rate_limited"}))
    script = {"t:goal:1": [final("42 https://example.org/source", work_kind="research")],
              "v:goal:1": [observation, final("VERIFIED", checked_claims=[claim()])],
              "v:goal:1#2": [observation, final("VERIFIED", checked_claims=[claim()])]}
    # Further attempts cannot be accepted either, even if the model is unavailable.
    _, _, state = execute(tmp_path, script)
    assert not state["tasks"]["goal"]["verified"]
    assert state["status"] != "completed"
    assert not any(v["ok"] for stats in state.get("kind_stats", {}).values() for v in stats.values())


def test_research_helper_script_does_not_bypass_source_check(tmp_path, monkeypatch):
    monkeypatch.setattr(WorkspaceTools, "_python", lambda *a: json.dumps({"exit_code": 0, "output": "42"}))
    _, backend, state = execute(tmp_path, {"t:goal:1": [
        tool("write_file", path="extract.py", content="print(42)"), tool("run_python", code="print(42)"),
        final("42", work_kind="research")]})
    assert "v:goal:1" in backend.calls
    assert state["status"] == "partial" and not state["tasks"]["goal"]["verified"]


def test_research_acceptance_requires_matching_opened_source(tmp_path, monkeypatch):
    monkeypatch.setattr(WorkspaceTools, "_fetch_url", lambda *a: json.dumps(
        {"status": 200, "url": "https://example.org/source", "content": "The value is 42"}))
    _, _, state = execute(tmp_path, {
        "t:goal:1": [final("42 https://example.org/source", work_kind="research")],
        "v:goal:1": [tool("fetch_url", url="https://example.org/source"),
                     final("VERIFIED", checked_claims=[page_claim("The value is 42", "42")])]})
    assert state["status"] == "completed"
    assert state["tasks"]["goal"]["assessment"] == "accepted"
    assert state["kind_stats"]["swarm-research"]["llama"]["ok"] == 1


def test_reread_attachment_uses_only_the_visible_part_of_a_fetched_page():
    page = {"url": "https://example.org/source", "status": 200, "content": "first and second"}
    record = {"history": [
        {"action": tool("fetch_url", url=page["url"])},
        {"observation_id": "obs-1", "observation": json.dumps(page)},
        {"action": tool("read_observation", observation_id="obs-1", offset=10)},
        {"observation_id": "obs-2", "observation": json.dumps(
            {"observation_id": "obs-1", "offset": 10, "content": "second"})},
        {"action": tool("read_file", path="fake-page.json")},
        {"observation_id": "obs-3", "observation": json.dumps(page)}]}
    available = observations(record)
    assert source_attachment(available, "obs-2", "second")["url"] == page["url"]
    for obs, excerpt in [("obs-2", "first"), ("obs-2", "invented"), ("obs-3", "second")]:
        with pytest.raises(ValueError):
            source_attachment(available, obs, excerpt)


def test_source_address_is_metadata_and_still_requires_a_real_passage(tmp_path):
    url = "https://example.org/source"
    def checked(text, excerpt):
        return {"claim": text, "evidence": [{"observation_id": "obs-1", "excerpt": excerpt}]}
    claims = [checked("Source address", url)]
    record = {"history": [{"action": tool("fetch_url", url=url)}, {"observation_id": "obs-1",
               "observation": json.dumps({"url": url, "status": 200, "content": "The value is 42."})}],
              "outcome": {"checked_claims": claims}}
    assert evidence_errors(record, "research", f"42 ({url})", tmp_path, [])
    claims.append(checked("The value is 42", "The value is 42."))
    assert not evidence_errors(record, "research", f"42 ({url})", tmp_path, [])
    claims[0] = checked("Source address", "https://other.example/source")
    assert evidence_errors(record, "research", f"42 ({url})", tmp_path, [])


def test_checker_resume_reuses_worker_output_and_finishes_check(tmp_path):
    engine, backend, state = execute(tmp_path, {
        "t:goal:1": [final("A complete letter", work_kind="write")],
        "v:goal:1": [RunInterrupted("stop during checking"), final("VERIFIED")]})
    assert state["status"] == "interrupted"
    resumed = SwarmEngine(tmp_path, backend_factory=backend.factory).run(resume=True)
    assert resumed["status"] == "completed"
    assert backend.calls.count("t:goal:1") == 1
    assert resumed["tasks"]["goal"]["attempts"] == 1


def test_hard_crash_claim_is_recovered_even_with_persisted_flag(tmp_path):
    engine = bare(tmp_path)
    task = engine._new_task("goal", "Letter", kind="write")
    task.update(status="claimed", attempts=1, active_key="t:goal:1")
    engine.state.update(config=engine.config.model_dump(), status="interrupted", swarm_recovered=True)
    engine.store.save(engine.state)
    backend = Backend({"t:goal:1": [final("Letter")], "v:goal:1": [final("VERIFIED")]})
    state = SwarmEngine(tmp_path, backend_factory=backend.factory).run(resume=True)
    assert state["status"] == "completed" and state["tasks"]["goal"]["attempts"] == 1


def test_reuse_changes_with_dependencies_inputs_and_requirement_revision(tmp_path):
    engine = bare(tmp_path)
    original = engine._new_task("a", "Summarize", kind="write")
    import time
    original.update(status="done", verified=True, verified_at=time.time(), result="Old", artifact_hashes={})
    assert engine._new_task("same", "Summarize", kind="write")["status"] == "done"
    assert engine._new_task("dep", "Summarize", kind="write", depends_on=["new"])["status"] == "needed"
    inputs = engine.store.workspace / "inputs"
    inputs.mkdir()
    (inputs / "data.txt").write_text("new data")
    assert engine._new_task("input", "Summarize", kind="write")["status"] == "needed"
    engine.state["requirements_revision"] = 1
    assert engine._new_task("revision", "Summarize", kind="write")["status"] == "needed"


def test_transient_dead_end_is_not_memoized(tmp_path):
    engine = bare(tmp_path)
    engine._new_task("old", "Fetch source").update(status="dead_end", result="DNS unavailable")
    assert engine._new_task("new", "Fetch source")["status"] == "needed"


def test_missing_dependencies_never_run(tmp_path):
    engine = bare(tmp_path)
    task = engine._new_task("goal", "Use input", depends_on=["missing"])
    assert engine._ready_tasks() == []
    assert task["status"] == "blocked"


@pytest.mark.parametrize("specs", [
    [{"id":"a","goal":"A","depends_on":["b"]},{"id":"b","goal":"B","depends_on":["a"]}],
    [{"id":"a","goal":"A"},{"id":"a","goal":"B"}],
    [{"id":"a","goal":"A","depends_on":["missing"]},{"id":"b","goal":"B"}],
])
def test_invalid_split_is_rejected_without_partial_mutation(tmp_path, specs):
    engine = bare(tmp_path)
    parent = engine._new_task("goal", "Task")
    parent["attempts"] = 1
    with pytest.raises(ValueError):
        Action.model_validate({"kind":"split", "subtasks":specs})
    engine._on_split(parent, {"kind":"split", "subtasks":specs}, "", {})
    assert list(engine._tasks()) == ["goal"] and parent["children"] == []


def test_task_limit_is_enforced_before_split(tmp_path):
    engine = bare(tmp_path, max_tasks=2)
    task = engine._new_task("goal", "Task"); task["attempts"] = 1
    engine._on_split(task, {"kind":"split", "subtasks":[{"id":"a","goal":"A"},{"id":"b","goal":"B"}]}, "", {})
    assert len(engine._tasks()) == 1


@pytest.mark.parametrize("families,winners", [(["one","two",None],["a","b",None]),
                                          (["one","one","one"],["a","a","a"])])
def test_tie_or_same_family_does_not_destroy_alternatives(tmp_path, families, winners):
    engine = bare(tmp_path)
    task=engine._new_task("goal","Choose",kind="analyze"); task.update(children=["a","b"],attempts=1)
    for tid in ("a","b"):
        engine._new_task(tid,tid,kind="analyze").update(status="done",result="42",verified=True)
    def worker(role, instruction, context, key, **kwargs):
        n=int(key.rsplit(":",1)[1])-1
        engine.state["records"][key]={"family":families[n],"outcome":final("checked",winner=winners[n],checked_claims=[claim()]),
            "history":[{"action":{"tool":"run_python"}},
                       {"observation_id":"obs-1","observation":json.dumps({"exit_code":0,"output":"42"})}]}
        return "checked"
    engine._worker=worker
    engine._on_conflict(task,{"between":["a","b"]},"",{})
    assert task["unresolved_conflict"]
    assert all(engine._tasks()[tid]["status"] == "done" for tid in ("a","b"))


def test_board_updates_and_working_summary_survive_history_window(tmp_path):
    actions = [tool("board_post", kind="fact", text="Shared observation 42")]
    actions[0]["working_summary"] = "Keep the source: obs-1"
    actions += [tool("write_file", path=f"note{i}.txt", content=str(i)) for i in range(6)]
    actions += [tool("read_observation", observation_id="obs-1"), final("Finished")]
    _, backend, state = execute(tmp_path, {"t:goal:1": actions, "v:goal:1":[final("VERIFIED")]})
    assert state["status"] == "completed"
    prompt = backend.prompts["t:goal:1"][-1]
    assert "Shared observation 42" in prompt and "Keep the source: obs-1" in prompt
    assert "posted" in state["records"]["t:goal:1"]["history"][-2]["observation"]


def http_tools(tmp_path, monkeypatch, handler):
    import waypost.swarm.tools as module
    monkeypatch.setattr(module, "_public_host", lambda host: None)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(WorkspaceTools, "_http", client)
    return WorkspaceTools(tmp_path, "out", allow_network=True)


def test_search_rate_limit_is_not_an_empty_success(tmp_path, monkeypatch):
    t=http_tools(tmp_path,monkeypatch,lambda req:httpx.Response(429,text="rate limited"))
    result=json.loads(t.execute("web_search",{"query":"news"}))
    assert result["status"] == "rate_limited" and len(result["errors"]) == 2


def test_search_fallback_and_cache_are_shared_across_agents(tmp_path, monkeypatch):
    calls=[]
    def handler(req):
        calls.append(req.url.host)
        if "duckduckgo" in req.url.host:
            return httpx.Response(200,text="captcha")
        return httpx.Response(200,text='<rss><channel><item><title>News</title><link>https://example.org/news</link><pubDate>today</pubDate></item></channel></rss>')
    t=http_tools(tmp_path,monkeypatch,handler)
    args={"query":"news","freshness":"live"}
    result=json.loads(t.execute("web_search",args))
    assert result["status"] == "ok" and result["provider"] == "bing_rss"
    another=WorkspaceTools(tmp_path,"another",allow_network=True)
    assert json.loads(another.execute("web_search",args))["cache_hit"]
    assert len(calls) == 2


@pytest.mark.parametrize("freshness", ["live", "news", "reference", "stable"])
def test_search_freshness_sets_cache_life_not_a_date_filter(tmp_path, monkeypatch, freshness):
    """Live: freshness=live sent DuckDuckGo df=d (last 24 h) and a search for
    Bank of Spain projections returned market news instead of bde.es."""
    forms=[]
    def handler(req):
        forms.append(req.content.decode())
        return httpx.Response(200,text="")
    t=http_tools(tmp_path,monkeypatch,handler)
    t.execute("web_search",{"query":"Banco de España proyecciones","freshness":freshness})
    assert forms and "df=" not in forms[0]


def test_fetch_metadata_and_expiration(tmp_path, monkeypatch):
    calls=[]
    def handler(req):
        calls.append(req.url)
        return httpx.Response(200,headers={"content-type":"text/html"},text='''<html><head>
            <meta property="article:published_time" content="2026-01-01T10:00:00Z">
            <script type="application/ld+json">{"dateModified":"2026-02-01T10:00:00Z"}</script>
            </head><body>42</body></html>''')
    t=http_tools(tmp_path,monkeypatch,handler)
    args={"url":"https://example.org/article","freshness":"live"}
    first=json.loads(t.execute("fetch_url",args))
    assert first["published_at"].startswith("2026-01") and first["modified_at"].startswith("2026-02")
    assert first["fetched_at"] and first["content_hash"] and [s["text"] for s in first["spans"]] == ["42"]
    # Within a run the stored document is the page: opening it again is no
    # fetch, even after the web cache expired, and a model cannot force one.
    assert json.loads(t.execute("fetch_url",args))["already_opened"]
    entry=next((tmp_path / ".web-cache").glob("*.json"))
    data=json.loads(entry.read_text()); data["expires_at"]=0; entry.write_text(json.dumps(data))
    assert json.loads(t.execute("fetch_url",{**args,"refresh":True}))["already_opened"] and len(calls) == 1


def test_a_page_that_failed_to_load_has_been_tried(tmp_path, monkeypatch):
    calls=[]
    def handler(req):
        calls.append(req.url)
        return httpx.Response(503 if len(calls) == 1 else 200, text="42")
    t=http_tools(tmp_path,monkeypatch,handler)
    assert json.loads(t.execute("fetch_url",{"url":"https://example.org/article"}))["status"] == 503
    again=json.loads(t.execute("fetch_url",{"url":"https://example.org/article","freshness":"live"}))
    assert again["status"] == 503 and again["already_tried"] and len(calls) == 1


@pytest.mark.parametrize("control", ["no-store", "no-cache", "private", "max-age=0"])
def test_origin_cache_restrictions(tmp_path, monkeypatch, control):
    t=http_tools(tmp_path,monkeypatch,lambda req:httpx.Response(200,text="42",headers={"cache-control":control}))
    assert not json.loads(t.execute("fetch_url",{"url":"https://example.org/a"}))["cache_hit"]
    # The origin's restriction keeps the page out of the web cache that
    # outlives the run; within the run its stored document is reused.
    import time
    assert all(json.loads(p.read_text())["expires_at"] <= time.time()
               for p in (tmp_path / ".web-cache").glob("*.json"))
    assert json.loads(t.execute("fetch_url",{"url":"https://example.org/a"}))["already_opened"]


def test_successful_unrelated_python_is_not_a_build_check(tmp_path):
    path=tmp_path / "game.py"; path.write_text("raise RuntimeError('broken')")
    record={"outcome":final("VERIFIED",checked_claims=[claim()]),"history":[
        {"action":{"tool":"run_python"}},
        {"observation_id":"obs-1","observation":json.dumps({"exit_code":0,"output":"42"})}]}
    assert evidence_errors(record,"build","game",tmp_path,["game.py"])


def test_modified_artifact_invalidates_execution_evidence(tmp_path):
    path=tmp_path / "game.py";path.write_text("print(42)")
    hashes=file_hashes(tmp_path,["game.py"])
    record={"outcome":final("VERIFIED",checked_claims=[claim()]),"history":[
        {"action":{"tool":"run_artifact"}}, {"observation_id":"obs-1",
          "observation":json.dumps({"exit_code":0,"output":"42","artifact_hashes":hashes})}]}
    assert not evidence_errors(record,"build","game",tmp_path,["game.py"])
    path.write_text("raise RuntimeError('broken')")
    assert evidence_errors(record,"build","game",tmp_path,["game.py"])


def test_defaults_bound_cost_and_latency():
    config=SwarmConfig()
    assert config.max_calls and config.max_steps and config.max_tasks and config.max_seconds


def test_partial_failure_is_not_persisted_as_success(tmp_path):
    engine=bare(tmp_path)
    task=engine._new_task("goal","Task",kind="write")
    task.update(status="partial",verified=False,assessment="rejected")
    engine.state.update(status="partial",config=engine.config.model_dump())
    engine.config.memory=True
    engine._remember()
    lesson=json.loads(engine._memory_path().read_text().splitlines()[-1])
    assert lesson["passed"] is False


def test_old_checkpoint_success_is_not_promoted_to_new_verification(tmp_path):
    engine = bare(tmp_path)
    engine._new_task("goal", "Old research", kind="research").update(
        status="done", result="Legacy result", verified=True)
    engine.state.update(config=engine.config.model_dump(), status="completed", swarm_recovered=True,
                        kind_stats={"swarm-research":{"llama":{"ok":10,"fail":0}}})
    engine.store.save(engine.state)
    backend = Backend({})
    state = SwarmEngine(tmp_path, backend_factory=backend.factory).run(resume=True)
    assert state["swarm_schema_version"] == 2 and state["status"] == "partial"
    assert state["tasks"]["goal"]["assessment"] == "legacy_unverified"
    assert not state["tasks"]["goal"]["verified"] and not state["kind_stats"]
    assert state["draft"].startswith("Legacy result")


def test_old_unverified_feedback_does_not_steer_new_routing(tmp_path):
    engine=bare(tmp_path)
    engine.config.memory=True
    engine._memory_cache=[{"kind_stats":{"swarm-research":{"llama":{"ok":0,"fail":10}}}}]
    assert engine._poor_families("swarm-research") == []
    engine._memory_cache[0]["verification_version"]=2
    assert engine._poor_families("swarm-research") == ["llama"]


def test_changed_artifact_cannot_reuse_accepted_result(tmp_path):
    import time
    engine=bare(tmp_path)
    artifact=engine.store.workspace / "answer.txt";artifact.write_text("old")
    task=engine._new_task("a","Write answer",kind="write")
    task.update(status="done",verified=True,verified_at=time.time(),files=["answer.txt"],
                artifact_hashes=file_hashes(engine.store.workspace,["answer.txt"]))
    artifact.write_text("changed")
    assert engine._new_task("b","Write answer",kind="write")["status"] == "needed"


def test_compressed_page_is_decoded_only_once(tmp_path, monkeypatch):
    import gzip
    t=http_tools(tmp_path,monkeypatch,lambda req:httpx.Response(200,
        content=gzip.compress(b"<html><body>42</body></html>"),
        headers={"content-encoding":"gzip","content-type":"text/html"}))
    data=json.loads(t.execute("fetch_url",{"url":"https://example.org/source"}))
    assert [s["text"] for s in data["spans"]] == ["42"] and data["published_at"] is None
    assert data["date_basis"] == "unknown" and data["fetched_at"]


def test_partial_status_and_counts_reach_the_service(tmp_path):
    from waypost.swarm.service import SwarmService
    from waypost.swarm.store import RunStore
    run_id="a" * 32
    store=RunStore(tmp_path / run_id)
    store.save({"status":"partial","task":"Task","draft":"Partial answer","tasks":{
        "a":{"status":"done","verified":True}, "b":{"status":"partial","verified":False},
        "c":{"status":"dead_end","verified":False}}})
    result=SwarmService(tmp_path,"http://localhost:8080/v1").status(run_id)
    assert result["status"] == "partial" and result["tasks_done"] == 1
    assert result["tasks_partial"] == 2 and result["draft"] == "Partial answer"


def test_the_service_shows_each_task_with_its_status_and_model(tmp_path):
    """The UI showed 'tasks 0/1' and nothing about who works on what."""
    from waypost.swarm.service import SwarmService
    from waypost.swarm.store import RunStore
    run_id="b" * 32
    RunStore(tmp_path / run_id).save({"status":"running","task":"Task","records":{
        "t:goal.ecb:2":{"model_key":"groq/qwen"}},"tasks":{
        "goal":{"goal":"Forecast","kind":"auto","status":"waiting","attempts":1,"depth":0,
                "children":["goal.ecb"],"depends_on":[]},
        "goal.ecb":{"goal":"ECB projections","kind":"research","status":"claimed","phase":"verifying",
                    "attempts":2,"active_key":"t:goal.ecb:2","depth":1,"parent":"goal","depends_on":[]}}})
    tasks={t["id"]:t for t in SwarmService(tmp_path,"http://localhost:8080/v1").status(run_id)["tasks"]}
    assert tasks["goal"]["status"] == "waiting" and tasks["goal"]["model"] is None
    ecb=tasks["goal.ecb"]
    assert (ecb["status"],ecb["phase"],ecb["attempts"],ecb["model"],ecb["parent"]) == (
        "claimed","verifying",2,"groq/qwen","goal")


def test_board_build_requires_checker_execution_of_same_program_and_tests(tmp_path, monkeypatch):
    from waypost.swarm import claims

    monkeypatch.setattr(WorkspaceTools, "_python", lambda *args: json.dumps(
        {"exit_code": 0, "output": "42\nARTIFACT_EXECUTION_OK"}))
    path = "artifacts/t/goal/1/main.py"
    tests = "artifacts/t/goal/1/test_main.py"
    engine, _, state = execute(tmp_path, {
        "t:goal:1": [tool("write_file", path="main.py", content="print(42)"),
                     tool("write_file", path="test_main.py", content="assert 6*7 == 42"),
                     tool("run_artifact", path=path, tests_path=tests),
                     final("The result is 42", work_kind="build", checked_claims=[claim(obs="obs-3")])],
        "v:goal:1": [tool("read_board_source", entry_id=1), final("VERIFIED", checked_claims=[claim()])],
        "v:goal:1#2": [tool("run_artifact", path=path, tests_path=tests),
                       final("VERIFIED", checked_claims=[claim()])]})
    assert state["status"] == "completed"
    entry = state["board"][0]
    assert entry["receipt"]["checker"] == "v:goal:1#2"
    assert set(entry["source"]["artifact_hashes"]) == {path, tests}
    (engine.store.workspace / tests).write_text("assert False")
    assert claims.current_claims(state["board"], "goal", 0, engine.store.workspace)[0]["status"] == "pending"


def test_changing_a_claim_invalidates_only_the_dependent_conclusions():
    from waypost.swarm.claims import publish

    board = []
    def add(text, **kw):
        return publish(board, "goal", 0, "author", text, [{"url": "https://example.org", "content": text}], **kw)
    original = add("value")
    independent = add("separate")
    total = add("total", dependencies=[original["id"]])
    conclusion = add("conclusion", dependencies=[total["id"]])
    for entry in board:
        entry.update(status="confirmed", receipt={"checker": "independent"})
    add("corrected value", entry_id=original["id"])
    assert independent["status"] == "confirmed"
    assert all(e["status"] == "pending" for e in (original, total, conclusion))
    assert original["history"][0]["sources"][0]["content"] == "value"


def test_agents_can_comment_and_read_multiple_passages_on_one_claim(tmp_path, monkeypatch):
    url = "https://example.org/report"
    PAGE = "42 in table\n42 in annex"
    monkeypatch.setattr(WorkspaceTools, "_fetch_url", lambda *args: json.dumps(
        {"status": 200, "url": url, "content": PAGE}))
    _, _, state = execute(tmp_path, {
        "t:goal:1": [tool("fetch_url", url=url),
                     tool("board_post", kind="fact", text="The result is 42", **span_of(PAGE, "table")),
                     final(f"The result is 42 ({url})", work_kind="research")],
        "v:goal:1": [tool("fetch_url", url=url),
                     tool("board_post", kind="fact", entry_id=1, text="See annex too", **span_of(PAGE, "annex")),
                     tool("read_board_source", entry_id=1, source_index=1),
                     final("VERIFIED", checked_claims=[page_claim(PAGE, "annex")])]})
    assert state["status"] == "completed"
    entry = state["board"][0]
    assert len(entry["sources"]) == 2 and entry["comments"][0]["author"] == "v:goal:1"
    assert entry["status"] == "confirmed"


def test_web_quotes_keep_original_spacing_and_require_contiguous_words(tmp_path):
    from waypost.swarm.evidence import quoted_source_claims, research_findings

    url = "https://example.org/report"
    raw = "Indicators 2026 2027 \r\nInflation (%, yoy)\u00a03.9  3.3"
    quote = "Indicators 2026 2027\nInflation (%, yoy) 3.9 3.3"
    record = {"history": [{"action": tool("fetch_url", url=url)}, {"observation_id": "obs-1",
              "observation": json.dumps({"url": url, "status": 200, "content": "Start " + raw + " end"})}],
              "outcome": final("VERIFIED", checked_claims=[claim(quote)])}
    available = observations(record)
    assert source_attachment(available, "obs-1", quote)["content"] == raw
    assert not evidence_errors(record, "research", url, tmp_path, [])
    assert quoted_source_claims(f"«{quote}» {url}", available)
    assert raw in research_findings(record, f"Wrong figure {url}",
                                   [f"Wrong figure | obs-1 | {quote} | Table differs"], goal="Forecast")[0]
    for wrong in [quote.replace("3.9", "3.8"), "Indicators ... 3.3", "2027 Inflation 3.9"]:
        with pytest.raises(ValueError):
            source_attachment(available, "obs-1", wrong)
        record["outcome"] = final("VERIFIED", checked_claims=[claim(wrong)])
        assert evidence_errors(record, "research", url, tmp_path, [])


def test_valid_claim_reaches_checker_while_other_attachment_needs_repair(tmp_path, monkeypatch):
    url = "https://example.org/report"
    monkeypatch.setattr(WorkspaceTools, "_fetch_url", lambda *args: json.dumps(
        {"status": 200, "url": url, "content": "2026 3.9% \n2027 3.3%"}))

    def forecast(year, value):
        return page_claim("2026 3.9% \n2027 3.3%", str(year), text=f"Forecast {year}: {value}")

    good = forecast(2026, "3.9%")
    wrong = forecast(2027, "9.9%")  # 9.9 is not in the cited span: the code refuses it
    fixed = forecast(2027, "3.3%")
    answer = f"Forecast 2026: 3.9% and Forecast 2027: 3.3% ({url})"
    _, backend, state = execute(tmp_path, {
        "t:goal:1": [tool("fetch_url", url=url), final(answer, work_kind="research", checked_claims=[good, wrong])],
        "v:goal:1": [tool("read_board_source", entry_id=1), final("VERIFIED", checked_claims=[good])],
        "t:goal:2": [final(answer, work_kind="research", checked_claims=[fixed])],
        "v:goal:2": [tool("read_board_source", entry_id=2), final("VERIFIED", checked_claims=[fixed])]})
    assert state["status"] == "completed"
    first, second = state["board"][:2]
    assert first["receipt"]["checker"] == "v:goal:1"
    assert second["receipt"]["checker"] == "v:goal:2"
    assert backend.calls.count("t:goal:2") == 1
    assert "already_needs_repair" in backend.prompts["v:goal:1"][0]


def test_checkpoint_survives_an_agent_changing_state_while_it_is_saved(tmp_path):
    """Agents run in threads and add keys to their task and record while
    another thread checkpoints. The saved snapshot must not iterate a dict
    that is changing under it ('dictionary changed size during iteration')."""
    import threading
    from waypost.swarm.llm import Budget
    from waypost.swarm.store import RunStore

    record = {f"k{i}": "x" * 200 for i in range(40)}
    state = {"records": {"t:goal:1": record}, "calls": 0}
    budget = Budget(SwarmConfig(engine="swarm"), state, RunStore(tmp_path))
    stop = threading.Event()

    def agent():
        i = 0
        while not stop.is_set():
            record[f"k{i % 80}"] = "x" * 200
            record.pop(f"k{(i + 40) % 80}", None)
            i += 1

    import sys
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # switch threads often, as a busy run does
    thread = threading.Thread(target=agent)
    thread.start()
    try:
        for _ in range(300):
            budget.checkpoint()
    finally:
        stop.set()
        thread.join()
        sys.setswitchinterval(interval)
    assert json.loads((tmp_path / "state.json").read_text())["records"]["t:goal:1"]
