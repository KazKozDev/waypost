"""Swarm roles: a role asks the router for a kind of model, not for a model,
and the router learns per role from the checkers' verdicts."""
import json

import pytest
from pydantic import ValidationError

from waypost.schemas import ChatMessage, ChatRequest
from waypost.swarm import SwarmConfig, SwarmEngine
from waypost.swarm.roles import ROLES, agent_hints, checker_hints

from test_server import client  # noqa: F401 - the app with a fake upstream
from test_stigmergy import Script, final


def test_roles_map_to_requirements_not_models():
    assert agent_hints("build", 1) == {"tier_hint": "M", "task_class": "code", "work_role": "build"}
    assert agent_hints("build", 2)["tier_hint"] == "L"
    assert "thinking_mode" not in agent_hints("analyze", 1)
    assert agent_hints("analyze", 2)["thinking_mode"] is True
    assert agent_hints("decide", 1) == {"tier_hint": "L", "task_class": "reasoning",
                                        "work_role": "decide", "thinking_mode": True}
    # "auto" keeps the classifier's guess, as before roles.
    assert agent_hints("auto", 1) == {"tier_hint": "M"}
    assert checker_hints("build") == {"tier_hint": "M", "work_role": "verify", "task_class": "code"}
    assert checker_hints("auto") == {"tier_hint": "M", "work_role": "verify"}


def test_role_fields_never_reach_a_provider():
    req = ChatRequest(messages=[ChatMessage(role="user", content="x")],
                      task_class="code", work_role="build")
    body = req.provider_payload("m")
    assert "task_class" not in body and "work_role" not in body
    with pytest.raises(ValidationError):
        ChatRequest(messages=[ChatMessage(role="user", content="x")], work_role="Build me!")
    with pytest.raises(ValidationError):
        ChatRequest(messages=[ChatMessage(role="user", content="x")], task_class="poetry")


def test_the_callers_class_beats_the_classifier_and_the_role_keys_learning():
    from waypost.classify import classify
    text = json.dumps({"your_task": {"goal": "write a function that sorts a list"}})
    plain = classify(ChatRequest(messages=[ChatMessage(role="user", content=text)]))
    assert plain.learn_class == plain.task_class
    hinted = classify(ChatRequest(messages=[ChatMessage(role="user", content=text)],
                                  task_class="reasoning", work_role="verify"))
    assert hinted.task_class == "reasoning" and hinted.learn_class == "reasoning@verify"


def test_the_router_ranks_by_what_it_learned_for_the_role(tmp_path):
    from waypost.bandit import Bandit
    from waypost.breaker import CircuitBreaker
    from waypost.classify import classify
    from waypost.ledger import Ledger
    from waypost.registry import Offering, Registry
    from waypost.router import Router
    from waypost.schemas import Capability, Tier
    a = Offering(provider="a", model_id="gemma-27b", base_url="http://a/v1", tier=Tier.M,
                 caps={Capability.JSON}, quality_score=0.8, limit_rpd=100)
    b = Offering(provider="b", model_id="llama-70b", base_url="http://b/v1", tier=Tier.M,
                 caps={Capability.JSON}, quality_score=0.8, limit_rpd=100)
    ledger = Ledger(str(tmp_path / "r.db"))
    for o in (a, b):
        ledger.register(o)
    bandit = Bandit()
    for _ in range(20):
        # a builds well and checks badly; b the other way round.
        bandit.update("code@build", a.key, 1.0)
        bandit.update("code@verify", a.key, 0.0)
        bandit.update("code@build", b.key, 0.0)
        bandit.update("code@verify", b.key, 1.0)
    router = Router(Registry([a, b]), ledger, CircuitBreaker(), bandit=bandit, stochastic=False)

    def first(role):
        req = ChatRequest(messages=[ChatMessage(role="user", content="fix this code")],
                          task_class="code", work_role=role, tier_hint="M")
        return router.plan(req, classify(req))[0].offering.key

    assert first("build") == a.key
    assert first("verify") == b.key


def test_agents_and_checkers_ask_by_role_and_verdicts_go_back_to_the_router(tmp_path):
    class Reporting(Script):
        def report_verdict(self, offering, task_class, role, good):
            self.verdicts = getattr(self, "verdicts", [])
            self.verdicts.append((offering, task_class, role, good))

    spec = {"kind": "split", "subtasks": [
        {"id": "a", "goal": "Write the intro", "kind": "write"},
        {"id": "b", "goal": "Pick the database", "kind": "decide"}]}
    backend = Reporting({
        "t:goal:1": [spec],
        "t:goal.a:1": [final("Intro")], "v:goal.a:1": [final("VERIFIED")],
        "t:goal.b:1": [final("SQLite")], "v:goal.b:1": [final("PROBLEMS: no reason given")],
        "t:goal.b:2": [final("SQLite: one file, no server")], "v:goal.b:2": [final("VERIFIED")],
        "t:goal:2": [final("Intro; SQLite")], "v:goal:2": [final("VERIFIED")]})
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm"), backend.factory).run("Task")
    assert state["status"] == "completed"

    assert backend.hints["t:goal.a:1"] == {"task_class": "chat", "work_role": "write"}
    assert backend.tiers["t:goal.a:1"] == "M"
    assert backend.hints["t:goal.b:1"]["thinking_mode"] is True and backend.tiers["t:goal.b:1"] == "L"
    assert backend.hints["v:goal.b:1"] == {"task_class": "reasoning", "work_role": "verify"}
    assert "task_class" not in backend.hints["t:goal:1"]  # the root is "auto"
    # Its first attempt split, so the second does not know its role yet;
    # the verdict on it does.
    assert "work_role" not in backend.hints["t:goal:2"]
    root = state["tasks"]["goal"]["work_kind"]

    # a and b run side by side: their order is not fixed, b's own order is.
    assert sorted(backend.verdicts) == sorted([
        ("prov/llama-model", "chat", "write", True),
        ("prov/llama-model", "reasoning", "decide", False),
        ("prov/llama-model", "reasoning", "decide", True),
        ("prov/llama-model", ROLES[root].task_class, root, True)])
    decide = [v[3] for v in backend.verdicts if v[2] == "decide"]
    assert decide == [False, True]

    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    claimed = next(e for e in events if e["event"] == "task_claimed" and e["task"] == "goal.b")
    assert claimed["needs"]["work_role"] == "decide"


def test_feedback_by_offering_and_role(client):
    server = client
    key = server.app.state.registry.all()[0].key
    r = server.post("/v1/feedback", json={"offering": key, "task_class": "code",
                                          "work_role": "build", "rating": "bad"})
    assert r.status_code == 200 and r.json()["learn_class"] == "code@build"
    bandit = server.app.state.bandit
    assert bandit.quality("code@build", key) < 0.5
    assert bandit.quality("code", key, prior=0.5) == 0.5
    assert server.post("/v1/feedback", json={"offering": "nope/none", "task_class": "code",
                                             "rating": "good"}).status_code == 400
    assert server.post("/v1/feedback", json={"offering": key, "task_class": "poetry",
                                             "rating": "good"}).status_code == 400


def test_a_retry_of_an_auto_task_plays_the_role_its_first_attempt_did(tmp_path):
    backend = Script({
        "t:goal:1": [{"kind": "final", "answer": "Draft", "work_kind": "write"}],
        "v:goal:1": [final("PROBLEMS: too short")],
        "t:goal:2": [final("Longer draft")], "v:goal:2": [final("VERIFIED")]})
    state = SwarmEngine(tmp_path, SwarmConfig(engine="swarm"), backend.factory).run("Task")
    assert state["status"] == "completed"
    assert "work_role" not in backend.hints["t:goal:1"]
    assert backend.hints["t:goal:2"] == {"task_class": "chat", "work_role": "write"}
    assert backend.tiers["t:goal:2"] == "L"
