"""The cell path (docs/swarm-target-architecture.md): a request for values from
known publishers is typed, checked for feasibility and decomposed by code."""
import json
from datetime import datetime

from waypost.swarm import SwarmConfig, SwarmEngine, spec

TASK = ("Прогноз инфляции в Испании на 2026–2029 годы. Дай прогноз по годам 2026, 2027, 2028, 2029 со "
        "ссылками на Банк Испании, ЕЦБ, Еврокомиссию, МВФ и INE с датами публикации.")


def test_parse_reads_only_literals_of_the_request():
    parsed = spec.parse(TASK)
    assert parsed == {"indicator": "inflation", "entity": "ES", "periods": [2026, 2027, 2028, 2029],
                      "kind": "forecast", "publishers": ["bde", "ecb", "ec", "imf", "ine"], "language": "ru"}
    assert spec.parse("Write a snake game in Python") is None
    # 'ine' is a word, not a part of one.
    assert spec.parse("Spain inflation forecast 2027 online from the IMF")["publishers"] == ["imf"]


def test_feasibility_is_decided_by_the_registry_before_any_agent():
    cells = spec.cells(spec.parse(TASK), 2026)
    state = {c["id"]: c["state"] for c in cells}
    assert all(state[f"ecb.ES.forecast.{y}"] == "INFEASIBLE" for y in range(2026, 2030))
    assert all(state[f"ine.ES.forecast.{y}"] == "INFEASIBLE" for y in range(2026, 2030))
    # What the named publisher does publish is offered, marked as a substitute.
    assert [c["id"] for c in cells if c.get("substitute_for")] == [
        "ecb.EA.forecast.2026", "ecb.EA.forecast.2027", "ecb.EA.forecast.2028", "ine.ES.actual.latest"]
    assert sum(s == "QUEUED" for s in state.values()) == 14


class Backend:
    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def factory(self, config, budget, store):
        self.budget = budget
        return self

    def ask(self, role, system, prompt, schema=None, **_):
        self.calls.append(role)
        self.budget.reserve()
        value = self.answers.get(role)
        if value is None:
            raise KeyError(role)
        from waypost.swarm.llm import Answer
        return Answer(json.dumps(value), "llama", "prov/llama")


def test_code_splits_the_goal_into_one_subtask_per_publisher(tmp_path, monkeypatch):
    from waypost.swarm.tools import WorkspaceTools

    # The ECB's horizon is counted from the current year; the task names 2026.
    class In2026(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 11, 19, tzinfo=tz)

    monkeypatch.setattr("waypost.swarm.stigmergy.datetime", In2026)
    # The publishers' sites are not part of this test: no search results.
    monkeypatch.setattr(WorkspaceTools, "_web_search",
                        lambda self, query, window=None: json.dumps({"results": []}))
    backend = Backend({"cell-planner": {"other_publishers": []}})
    engine = SwarmEngine(tmp_path / "run", SwarmConfig(engine="swarm", max_calls=1), backend_factory=backend.factory)
    engine.run(TASK)
    tasks = engine.state["tasks"]
    # No combining agent (step 5): the code renders the answer.
    assert tasks["goal"]["children"] == ["goal.bde", "goal.ecb", "goal.ec", "goal.imf", "goal.ine"]
    assert tasks["goal.ecb"]["cells"] == ["ecb.EA.forecast.2026", "ecb.EA.forecast.2027", "ecb.EA.forecast.2028"]
    assert "еврозона" in tasks["goal.ecb"]["goal"] and "Испания" not in tasks["goal.ecb"]["goal"]
    assert "goal.combine" not in tasks
    assert backend.calls[0] == "cell-planner"


def test_an_unknown_named_source_keeps_the_old_path(tmp_path):
    backend = Backend({"cell-planner": {"other_publishers": ["Банк Испании", "OECD"]}})
    task = TASK + " Сравни с OECD."
    engine = SwarmEngine(tmp_path / "run", SwarmConfig(engine="swarm", max_calls=1), backend_factory=backend.factory)
    engine.run(task)
    assert "cells" not in engine.state and engine.state["tasks"]["goal"]["children"] == []


# ----- step 2: documents are stored whole and cited by span


def test_a_page_is_one_document_and_evidence_is_its_spans(tmp_path, monkeypatch):
    import pytest
    from waypost.swarm.documents import DocumentStore
    from waypost.swarm.evidence import NumberNotInSpan, board_attachment
    from waypost.swarm.tools import WorkspaceTools

    html = ("<html><body><h2>Proyecciones</h2><p>Menu</p><table><tr><th>IAPC</th><th>2026</th><th>2027</th></tr>"
            "<tr><td>Inflación</td><td>2,1</td><td>1,8</td></tr></table></body></html>")
    fetched = []

    def fetch(self, url, offset=0):
        fetched.append(url)
        return json.dumps({"url": url, "status": 200, "content": "", "html": html})
    monkeypatch.setattr(WorkspaceTools, "_fetch_url", fetch)
    tools = WorkspaceTools(tmp_path, "artifacts/t/goal/1", allow_network=True)
    first = json.loads(tools.execute("fetch_url", {"url": "https://bde.es/p"}))
    again = json.loads(tools.execute("fetch_url", {"url": "https://bde.es/p"}))
    assert fetched == ["https://bde.es/p"] and first["doc_id"] == again["doc_id"] and again["already_opened"]
    cell = next(s for s in first["spans"] if s["text"].startswith("2,1"))
    assert cell["text"] == "2,1 [row: Inflación; col: 2026]"  # the year stands in the header

    available = {"obs-1": ("fetch_url", first), "obs-2": ("fetch_url", again)}
    ref = {"span_ids": [cell["id"]]}
    source = board_attachment(available, ref, tmp_path, claim="Spain inflation 2026: 2.1%")
    assert source["content"] == cell["text"] and source["doc_id"] == first["doc_id"]
    with pytest.raises(NumberNotInSpan):
        board_attachment(available, ref, tmp_path, claim="Spain inflation 2026: 2.4%")
    with pytest.raises(ValueError, match="span_ids"):
        board_attachment(available, {"observation_id": "obs-1", "excerpt": "2,1"}, tmp_path)
    assert DocumentStore(tmp_path).span(cell["id"])[1]["numbers"][0]["value"] == 2.1


def test_a_date_written_in_words_is_a_date_not_a_value():
    from waypost.swarm.documents import dates_in, numbers_in
    claim = "Банк Испании в прогнозах от 9 октября 2026 г. оценивает инфляцию в 2026 г. на уровне 3,9 %"
    assert [n["value"] for n in numbers_in(claim)] == [3.9] and dates_in(claim) == ["2026-10-09"]
    assert [n["value"] for n in numbers_in("3 market shares, 1 decline")] == [3, 1]


# ----- step 3: one call per (document part, family) replaces the research loop


def test_a_cell_is_extracted_by_choice_and_garbage_strikes_only_its_family(tmp_path, monkeypatch):
    from waypost.swarm.llm import Answer
    from waypost.swarm.tools import WorkspaceTools

    html = ("<html><body><h2>World Economic Outlook</h2><table><tr><th>Spain</th><th>2026</th><th>2027</th></tr>"
            "<tr><td>Inflation</td><td>3,1</td><td>2,4</td></tr></table></body></html>")
    monkeypatch.setattr(WorkspaceTools, "_web_search", lambda self, query, window=None: json.dumps(
        {"query": query, "status": "ok", "results": [{"url": "https://www.imf.org/weo", "title": "WEO"},
                                                     {"url": "https://blog.example/imf-weo", "title": "x"}]}))
    fetched = []
    monkeypatch.setattr(WorkspaceTools, "_fetch_url", lambda self, url, offset=0: fetched.append(url) or json.dumps(
        {"url": url, "status": 200, "content": "", "html": html}))

    class Pool(Backend):
        families = staticmethod(lambda: ["llama", "qwen"])

        def ask(self, role, system, prompt, schema=None, avoid_families=None, **_):
            self.calls.append(role)
            self.budget.reserve()
            if role == "cell-planner":
                return Answer(json.dumps({"other_publishers": []}), "llama", "prov/llama")
            if role.startswith("cx:"):  # blind: same spans, another family, the first answer unseen
                assert avoid_families == ["qwen"] and "2,4" in prompt and "proposal" not in prompt
                body = json.loads(prompt)
                token = next(k for s in body["spans"] for k, v in s["numbers"].items() if v == "2,4")
                return Answer(json.dumps({"cells": [{"cell_id": "imf.ES.forecast.2027", "value": token}]}),
                              "gemma", "prov/gemma")
            if role.startswith("x:"):
                if not avoid_families:
                    return Answer("placeholder", "llama", "prov/llama")
                body = json.loads(prompt)
                token = next(k for s in body["spans"] for k, v in s["numbers"].items() if v == "2,4")
                return Answer(json.dumps({"cells": [{"cell_id": "imf.ES.forecast.2027", "value": token}]}),
                              "qwen", "prov/qwen")
            raise KeyError(role)

    backend = Pool({})
    engine = SwarmEngine(tmp_path / "run", SwarmConfig(engine="swarm", max_calls=40), backend_factory=backend.factory)
    engine.run("Прогноз инфляции в Испании на 2027 год по данным МВФ")
    cell = next(c for c in engine.state["cells"] if c["id"] == "imf.ES.forecast.2027")
    assert fetched == ["https://www.imf.org/weo"]  # URLs from search results on the publisher's domains
    assert cell["state"] == "CONFIRMED" and cell["proposal"]["value"] == 2.4  # step 4: code compared the two
    task = engine.state["tasks"]["goal.imf"]
    assert task["status"] == "done" and task["verified"] and "2,4 [подтверждено" in task["result"]
    assert not any(r.startswith("v:goal.imf") for r in backend.calls)  # no checker agent
    assert [t["outcome"] for t in cell["tried"]][:2] == ["invalid", "proposed"]
    assert cell["proposal"]["span_ids"][0].startswith(cell["proposal"]["doc_id"] + ":s")
    research = [r for r in backend.calls if r.startswith("x:goal.imf")]
    assert len(research) <= 2 * len({r.split(":")[2] for r in research})  # parts x families, said up front
    events = [json.loads(l) for l in (tmp_path / "run" / "events.jsonl").read_text().splitlines()]
    assert any(e["event"] == "extraction_bound" and e["bound"] == 2 for e in events)
    assert not any(r.startswith("t:goal.imf") for r in backend.calls)

    # Step 5: the answer is rendered by code from the journal, with no model call.
    from waypost.swarm.cells import fold, render
    assert not any(r.startswith(("t:goal:", "t:goal.combine")) for r in backend.calls)
    goal = engine.state["tasks"]["goal"]
    assert goal["status"] == "done" and "| МВФ |" in goal["result"] and "| 2,4 | подтверждено |" in goal["result"]
    assert engine.state["status"] == "completed"
    report = (tmp_path / "run" / "workspace" / "report.md").read_text()
    assert report == render(fold(events), "ru", engine._quote_of) == goal["result"]
    # Killed at any transition, the journal up to it still renders every
    # cell decided by then.
    for cut in range(len(events)):
        prefix = fold(events[:cut])
        done = [c for c in prefix if c["state"] == "CONFIRMED"]
        assert all(c["proposal"]["raw"] in render(prefix, "ru", engine._quote_of) for c in done)


def test_a_different_second_choice_is_a_dispute_with_both_values(tmp_path):
    from waypost.swarm.cells import judge
    span = {"id": "d0000000000:s0", "text": "2,1 1,9", "ctx": {"col": "2027"}, "years": [2027], "dates": [],
            "numbers": [{"id": "d0000000000:n0", "raw": "2,1", "value": 2.1},
                        {"id": "d0000000000:n1", "raw": "1,9", "value": 1.9}]}
    cell = {"id": "bde.ES.forecast.2027", "period": 2027}
    first = judge('{"cells": [{"cell_id": "bde.ES.forecast.2027", "value": "d0000000000:n0"}]}', [cell], [span])
    second = judge('{"cells": [{"cell_id": "bde.ES.forecast.2027", "value": "d0000000000:n1"}]}', [cell], [span])
    assert first[cell["id"]][1]["token_id"] != second[cell["id"]][1]["token_id"]
    assert judge("Searching…", [cell], [span])[cell["id"]][0] == "invalid"


# ----- step 6: budget as admission


def test_the_cost_is_admitted_before_any_extraction_and_the_rest_reported(tmp_path, monkeypatch):
    from waypost.swarm.llm import Answer
    from waypost.swarm.tools import WorkspaceTools

    pages = {f"https://www.imf.org/weo{i}": ("<html><body><table><tr><th>Spain</th><th>2027</th></tr>"
                                            f"<tr><td>Inflation</td><td>{i},5</td></tr></table></body></html>")
             for i in range(3)}
    monkeypatch.setattr(WorkspaceTools, "_web_search", lambda self, query, window=None: json.dumps(
        {"query": query, "status": "ok", "results": [{"url": u, "title": "WEO"} for u in pages]}))
    monkeypatch.setattr(WorkspaceTools, "_fetch_url", lambda self, url, offset=0: json.dumps(
        {"url": url, "status": 200, "content": "", "html": pages[url]}))

    class Pool(Backend):
        families = staticmethod(lambda: ["llama", "qwen"])

        def ask(self, role, system, prompt, schema=None, avoid_families=None, **_):
            self.calls.append(role)
            self.budget.reserve()
            if role == "cell-planner":
                return Answer(json.dumps({"other_publishers": []}), "llama", "prov/llama")
            # Every document says nothing for the cell: each is struck in turn.
            return Answer(json.dumps({"cells": [{"cell_id": "imf.ES.forecast.2027", "value": "ABSENT"}]}),
                          "qwen" if avoid_families else "llama", "prov/x")

    backend = Pool({})
    # 1 call for the planner, 7 for the cells: one part costs 2 families + 1 check = 3.
    engine = SwarmEngine(tmp_path / "run", SwarmConfig(engine="swarm", max_calls=8), backend_factory=backend.factory)
    state = engine.run("Прогноз инфляции в Испании на 2027 год по данным МВФ")
    admission = state["admission"]
    assert admission == {"mu0": 6, "budget": 7, "families": ["llama", "qwen"], "parts": 3, "refused_parts": 1,
                         "per_part": 3, "decider": None}
    cell = next(c for c in state["cells"] if c["id"] == "imf.ES.forecast.2027")
    assert cell["state"] == "NOT_FOUND" and len(cell["basis"]["budget"]) == 1
    assert "не вошли в бюджет вызовов" in state["draft"]
    assert state["calls"] - 1 <= admission["mu0"] and state["status"] == "completed"


# ----- step 7: the document lattice and the LinkPicker


def test_a_listing_leads_by_a_picked_link_to_the_table_that_holds_the_value(tmp_path, monkeypatch):
    from waypost.swarm.llm import Answer
    from waypost.swarm.tools import WorkspaceTools

    listing = ("<html><body><h1>World Economic Outlook</h1><ul>"
               "<li><a href='/weo/2026/october/projections'>Projections, October 2026</a></li>"
               "<li><a href='/about'>About the IMF</a></li>"
               "<li><a href='https://other.example/weo-projections'>Mirror</a></li></ul></body></html>")
    table = ("<html><body><table><tr><th>Spain</th><th>2027</th></tr>"
             "<tr><td>Inflation</td><td>2,4</td></tr></table></body></html>")
    pages = {"https://www.imf.org/weo": listing, "https://www.imf.org/weo/2026/october/projections": table}
    fetched = []
    monkeypatch.setattr(WorkspaceTools, "_web_search", lambda self, query, window=None: json.dumps(
        {"query": query, "status": "ok", "results": [{"url": "https://www.imf.org/weo", "title": "WEO"}]}))
    monkeypatch.setattr(WorkspaceTools, "_fetch_url", lambda self, url, offset=0: fetched.append(url) or json.dumps(
        {"url": url, "status": 200, "content": "", "html": pages[url]}))
    offered = []

    class Pool(Backend):
        families = staticmethod(lambda: ["llama", "qwen"])

        def ask(self, role, system, prompt, schema=None, avoid_families=None, **_):
            self.calls.append(role)
            self.budget.reserve()
            body = json.loads(prompt) if prompt.startswith("{") else {}
            if role == "cell-planner":
                return Answer(json.dumps({"other_publishers": []}), "llama", "prov/llama")
            if role.startswith("lp:"):
                offered.extend(l["url"] for l in body["links"])
                return Answer(json.dumps({"links": [body["links"][0]["link_id"]]}), "llama", "prov/llama")
            token = next(k for s in body["spans"] for k, v in s["numbers"].items() if v == "2,4")
            return Answer(json.dumps({"cells": [{"cell_id": "imf.ES.forecast.2027", "value": token}]}),
                          "gemma" if role.startswith("cx:") else "llama", "prov/x")

    backend = Pool({})
    engine = SwarmEngine(tmp_path / "run", SwarmConfig(engine="swarm", max_calls=40), backend_factory=backend.factory)
    state = engine.run("Прогноз инфляции в Испании на 2027 год по данным МВФ")
    cell = next(c for c in state["cells"] if c["id"] == "imf.ES.forecast.2027")
    # Only links on the publisher's domains that name the kind of value are offered.
    assert offered == ["https://www.imf.org/weo/2026/october/projections"]
    assert fetched == ["https://www.imf.org/weo", "https://www.imf.org/weo/2026/october/projections"]
    assert cell["state"] == "CONFIRMED" and cell["proposal"]["url"].endswith("/projections")
    assert [r.split(":")[0] for r in backend.calls] == ["cell-planner", "lp", "x", "cx"]


def test_levels_only_fall_so_links_end():
    from waypost.swarm.cells import doc_type
    cell = {"id": "imf.ES.forecast.2027", "period": 2027, "indicator": "inflation", "kind": "forecast"}
    data = {"spans": [{"kind": "cell", "numbers": [{"id": "n"}], "years": [2027], "dates": []}]}
    report = {"spans": [{"kind": "para", "numbers": [{"id": "n"}], "years": [2027], "dates": []}]}
    assert [doc_type(d, [cell]) for d in (data, report, {"spans": []})] == ["data", "report", "listing"]


def test_a_refused_fetch_is_a_tried_candidate_not_a_failed_run(tmp_path, monkeypatch):
    from waypost.swarm.tools import WorkspaceTools
    engine = SwarmEngine(tmp_path / "run", SwarmConfig(engine="swarm"), backend_factory=Backend({}).factory)

    def too_big(self, url, offset=0):
        raise ValueError("Response exceeds the 2 MB fetch limit")
    monkeypatch.setattr(WorkspaceTools, "_fetch_url", too_big)
    seen = engine._cell_fetch(engine._cell_tools("s:goal.imf"), "https://www.imf.org/big.xlsx")
    assert seen["status"] is None and "2 MB" in seen["error"]


# ----- the closed choices asked of a decision model (/v1/systemone)


def test_a_long_menu_is_decided_in_two_rounds_and_out_of_type_is_invalid():
    from waypost.swarm.cells import GROUP, tournament
    menu = [(f"k{i}", f"number {i}") for i in range(GROUP * 2 + 3)]  # three groups
    seen = []

    def decide(state, questions):
        seen.append(questions)
        assert all(len(q["criteria"]) <= GROUP + 1 for q in questions.values())
        if len(seen) == 1:  # each group answers: g0 none, g1 its 4th, g2 its 1st; "b" says garbage
            return {"q0g0": {"choice": "none"}, "q0g1": {"choice": "o3"}, "q0g2": {"choice": "o0"},
                    "q1g0": {"choice": "maybe"}}
        (name, q), = questions.items()
        assert list(q["criteria"].values()) == ["number 28", "number 50"]  # winners only, no "none"
        return {name: {"choice": "o1"}}

    out = tournament(decide, "state", {"a": ("which?", menu, "none"), "b": ("which?", menu[:3], "none"),
                                       "c": ("which?", [], "none")})
    assert out == {"a": ("pick", "k50"), "b": ("invalid", "not an option of the question: 'maybe'"),
                   "c": ("none", None)}
    assert len(seen) == 2


def test_the_decision_model_extracts_and_another_family_checks_it_blind(tmp_path, monkeypatch):
    from waypost.swarm.llm import Answer
    from waypost.swarm.tools import WorkspaceTools

    html = ("<html><body><h2>World Economic Outlook</h2><table><tr><th>Spain</th><th>2026</th><th>2027</th></tr>"
            "<tr><td>Inflation</td><td>3,1</td><td>2,4</td></tr></table></body></html>")
    monkeypatch.setattr(WorkspaceTools, "_web_search", lambda self, query, window=None: json.dumps(
        {"query": query, "status": "ok", "results": [{"url": "https://www.imf.org/weo", "title": "WEO"}]}))
    monkeypatch.setattr(WorkspaceTools, "_fetch_url", lambda self, url, offset=0: json.dumps(
        {"url": url, "status": 200, "content": "", "html": html}))

    class Pool(Backend):
        families = staticmethod(lambda: ["llama", "qwen"])
        decider = staticmethod(lambda: "qwen")

        def decide(self, role, state, questions):
            self.calls.append(role)
            self.budget.reserve()
            assert role.startswith("x:") and "2,4" in state
            name, q = next(iter(questions.items()))
            pick = next(k for k, v in q["criteria"].items() if v.startswith("2,4 "))
            return {name: {"choice": pick}}

        def ask(self, role, system, prompt, schema=None, avoid_families=None, **_):
            self.calls.append(role)
            self.budget.reserve()
            if role == "cell-planner":
                return Answer(json.dumps({"other_publishers": []}), "llama", "prov/llama")
            assert role.startswith("cx:") and avoid_families == ["qwen"]  # not the decider's family
            token = next(k for s in json.loads(prompt)["spans"] for k, v in s["numbers"].items() if v == "2,4")
            return Answer(json.dumps({"cells": [{"cell_id": "imf.ES.forecast.2027", "value": token}]}),
                          "llama", "prov/llama")

    backend = Pool({})
    engine = SwarmEngine(tmp_path / "run", SwarmConfig(engine="swarm", max_calls=40), backend_factory=backend.factory)
    engine.run("Прогноз инфляции в Испании на 2027 год по данным МВФ")
    cell = next(c for c in engine.state["cells"] if c["id"] == "imf.ES.forecast.2027")
    assert cell["state"] == "CONFIRMED" and cell["proposal"]["family"] == "qwen"
    assert [r.split(":")[0] for r in backend.calls] == ["cell-planner", "x", "cx"]
    assert engine.state["admission"]["per_part"] == 4  # two families, the check, a second round


def test_a_cloud_decision_model_is_not_used_under_strict_privacy():
    from waypost.swarm.llm import SwarmsBackend
    backend = SwarmsBackend.__new__(SwarmsBackend)
    backend.config = SwarmConfig(decision_model="clef:cloud", privacy="strict")
    assert backend.decider() is None
    backend.config = SwarmConfig(decision_model="clef:cloud")
    assert backend.decider() == "qwen"


def test_a_value_the_check_cannot_find_sends_the_cell_on_to_the_next_document(tmp_path, monkeypatch):
    from waypost.swarm.llm import Answer
    from waypost.swarm.tools import WorkspaceTools

    pages = {"https://www.imf.org/news": "<html><body><p>EU inflation is set to reach 3,3 in 2027.</p></body></html>",
             "https://www.imf.org/weo": ("<html><body><table><tr><th>Spain</th><th>2027</th></tr>"
                                         "<tr><td>Inflation</td><td>2,4</td></tr></table></body></html>")}
    monkeypatch.setattr(WorkspaceTools, "_web_search", lambda self, query, window=None: json.dumps(
        {"query": query, "status": "ok", "results": [{"url": u, "title": "x"} for u in pages]}))
    monkeypatch.setattr(WorkspaceTools, "_fetch_url", lambda self, url, offset=0: json.dumps(
        {"url": url, "status": 200, "content": "", "html": pages[url]}))

    def token(text, raw):
        return next(k for s in json.loads(text)["spans"] for k, v in s["numbers"].items() if v == raw)

    class Pool(Backend):
        families = staticmethod(lambda: ["llama", "qwen"])
        decider = staticmethod(lambda: "qwen")

        def decide(self, role, state, questions):
            self.calls.append(role)
            self.budget.reserve()
            name, q = next(iter(questions.items()))
            return {name: {"choice": "o0"}}  # always some number: never "none"

        def ask(self, role, system, prompt, schema=None, avoid_families=None, **_):
            self.calls.append(role)
            self.budget.reserve()
            if role == "cell-planner":
                return Answer(json.dumps({"other_publishers": []}), "llama", "prov/llama")
            value = token(prompt, "2,4") if "2,4" in prompt else "ABSENT"
            return Answer(json.dumps({"cells": [{"cell_id": "imf.ES.forecast.2027", "value": value}]}),
                          "llama", "prov/llama")

    backend = Pool({})
    engine = SwarmEngine(tmp_path / "run", SwarmConfig(engine="swarm", max_calls=40), backend_factory=backend.factory)
    engine.run("Прогноз инфляции в Испании на 2027 год по данным МВФ")
    cell = next(c for c in engine.state["cells"] if c["id"] == "imf.ES.forecast.2027")
    assert cell["state"] == "CONFIRMED" and cell["proposal"]["raw"] == "2,4"
    assert [r["raw"] for r in cell["rejected"]] == ["3,3"]
    assert len(cell["read"]) == 2  # each part read once for the cell
    events = [json.loads(l) for l in (tmp_path / "run" / "events.jsonl").read_text().splitlines()]
    from waypost.swarm.cells import fold
    assert next(c for c in fold(events) if c["id"] == cell["id"])["state"] == "CONFIRMED"
