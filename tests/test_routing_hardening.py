"""Regressions for the routing hardening pass.

Each test here pins one defect that made the router lose a live provider,
hold a client for minutes, or learn the wrong thing from a refusal.
"""
import asyncio
import os
import tempfile
import time

import httpx
import pytest

from waypost.bandit import Bandit
from waypost.breaker import CircuitBreaker
from waypost.classify import classify_l0
from waypost.executor import Executor
from waypost.latency import LatencyTracker
from waypost.ledger import Ledger
from waypost.providers.openai_compat import OpenAICompatAdapter
from waypost.ratelimit import RateGovernor
from waypost.registry import Offering, Registry
from waypost.router import Router, _diversify, Candidate
from waypost.schemas import Capability, ChatMessage, ChatRequest, RouterMeta, Tier
from waypost.telemetry import Telemetry

CAPS = {Capability.STREAM, Capability.JSON}


def ok_body(name="x", content="ok"):
    return {
        "id": "chatcmpl-1",
        "model": name,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16},
    }


@pytest.fixture
def db():
    with tempfile.TemporaryDirectory() as d:
        yield os.path.join(d, "t.db")


def cloud(name, port, **kw):
    kw.setdefault("caps", CAPS)
    kw.setdefault("quality_score", 0.9)
    kw.setdefault("limit_rpd", 100)
    return Offering(
        provider=name, model_id="m", base_url=f"http://{name}:{port}/v1", **kw
    )


def build(handler, offerings, db, **kw):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    registry = Registry(offerings)
    ledger = Ledger(db)
    for o in registry.all():
        ledger.register(o)
    breaker = CircuitBreaker(threshold=3)
    telemetry = Telemetry(db)
    latency = LatencyTracker()
    inflight: dict[str, int] = {}
    governor = RateGovernor(ledger)
    router = Router(
        registry, ledger, breaker, latency=latency, inflight=inflight, **{}
    )
    executor = Executor(
        OpenAICompatAdapter(client),
        ledger,
        breaker,
        telemetry,
        retries_per_provider=2,
        timeout_s=30.0,
        latency=latency,
        rate_governor=governor,
        inflight=inflight,
        **kw,
    )
    return router, executor, ledger, breaker, latency, governor


async def run(router, executor, text="привет", **kw):
    req = ChatRequest(messages=[ChatMessage(role="user", content=text)], **kw)
    profile = classify_l0(req)
    meta = RouterMeta()
    plan = router.plan(req, profile)
    return await executor.execute(req, profile, plan, meta), meta


# ------------------------------------------------------- circuit breaker


def test_planning_does_not_consume_the_half_open_token():
    """can_admit() is called for every candidate of every request while the
    router is only planning. It must not take the single probe token — the
    candidate is often never called, and then nothing gives it back."""
    b = CircuitBreaker(threshold=2, base_cooldown_s=0.05)
    b.on_failure("p")
    b.on_failure("p")
    assert b.state("p") == "open"
    time.sleep(0.06)
    assert b.state("p") == "half_open"

    for _ in range(50):  # the router, planning, over and over
        assert b.can_admit("p") is True

    token = b.acquire_probe("p")  # the executor, actually calling
    assert token is not None and not CircuitBreaker.probe_lost_race(token)
    assert b.can_admit("p") is False  # the token is out
    b.release_probe(token)
    assert b.can_admit("p") is True  # ...and comes back


def test_lost_probe_is_reclaimed_by_ttl():
    b = CircuitBreaker(threshold=1, base_cooldown_s=0.05, probe_ttl_s=0.1)
    b.on_failure("p")
    time.sleep(0.06)
    token = b.acquire_probe("p")
    assert token is not None
    assert b.can_admit("p") is False
    time.sleep(0.11)  # the probing task died without a verdict
    assert b.can_admit("p") is True


def test_half_open_failure_reopens_with_doubled_cooldown():
    b = CircuitBreaker(threshold=1, base_cooldown_s=0.05)
    b.on_failure("p")
    time.sleep(0.06)
    token = b.acquire_probe("p")
    assert token is not None
    b.on_failure("p")
    assert b.state("p") == "open"
    assert b._get("p").cooldown_s == pytest.approx(0.1)


@pytest.mark.asyncio
async def test_429_does_not_open_the_breaker(db):
    """Being rate limited is not being unhealthy. Counting 429s as failures
    used to open a live provider after four refusals."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == 1:
            return httpx.Response(429, json={"error": "rate limit"},
                                  headers={"retry-after": "1"})
        return httpx.Response(200, json=ok_body("b"))

    a, b = cloud("a", 1, limit_rpm=30), cloud("b", 2, quality_score=0.5)
    router, executor, ledger, breaker, _, _ = build(handler, [a, b], db)
    for i in range(4):
        ledger.penalize(a, 0.0)  # unblock so it keeps being tried
        await run(router, executor, f"q{i}")
    assert breaker.state("a") == "closed"


@pytest.mark.asyncio
async def test_5xx_still_opens_the_breaker(db):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == 1:
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(200, json=ok_body("b"))

    a, b = cloud("a", 1), cloud("b", 2, quality_score=0.5)
    router, executor, _, breaker, _, _ = build(handler, [a, b], db)
    for i in range(3):
        await run(router, executor, f"q{i}")
    assert breaker.state("a") in ("open", "half_open")


# -------------------------------------------------------------- deadline


@pytest.mark.asyncio
async def test_request_honours_its_deadline(db):
    """Four candidates x two retries x a 120 s timeout is sixteen minutes of
    a client holding a socket. The ladder gets one budget for all of it."""

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(30.0)
        return httpx.Response(200, json=ok_body("slow"))

    offerings = [cloud(f"p{i}", i + 1) for i in range(4)]
    router, executor, *_ = build(
        handler, offerings, db, deadlines={"interactive": 1.5}, enable_hedging=False
    )
    t0 = time.monotonic()
    with pytest.raises(Exception):
        await run(router, executor)
    assert time.monotonic() - t0 < 4.0
    assert executor.snapshot()["deadline_exceeded"] >= 1


@pytest.mark.asyncio
async def test_deadline_leaves_room_for_the_local_fallback(db):
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == 1:
            await asyncio.sleep(10.0)
        return httpx.Response(200, json=ok_body("local"))

    slow = cloud("slow", 1)
    local = Offering(
        provider="local",
        model_id="q",
        base_url="http://local:9/v1",
        is_local=True,
        trains_on_data=False,
        caps=CAPS,
        quality_score=0.4,
    )
    router, executor, *_ = build(
        handler, [slow, local], db, deadlines={"interactive": 6.0},
        enable_hedging=False,
    )
    _, meta = await run(router, executor)
    assert meta.provider == "local"


@pytest.mark.asyncio
async def test_local_tail_runs_even_after_the_deadline(db):
    """The deadline bounds the cloud descent, not the answer: a cloud that
    eats the whole budget must not turn a working local model into a 502."""

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port != 9:
            await asyncio.sleep(30.0)
        await asyncio.sleep(2.0)  # the local model is slower than the budget left
        return httpx.Response(200, json=ok_body("local"))

    offerings = [cloud(f"p{i}", i + 1) for i in range(3)] + [
        Offering(
            provider="local",
            model_id="q",
            base_url="http://local:9/v1",
            is_local=True,
            trains_on_data=False,
            caps=CAPS,
            quality_score=0.4,
        )
    ]
    router, executor, *_ = build(
        handler, offerings, db, deadlines={"interactive": 1.5}, enable_hedging=False
    )
    _, meta = await run(router, executor)
    assert meta.provider == "local"
    assert executor.snapshot()["deadline_exceeded"] >= 1


# ---------------------------------------------------------------- bandit


def test_bandit_evidence_decays(db):
    old = Bandit(db, decay_per_hour=0.5)
    for _ in range(20):
        old.update("chat", "p/m", 1.0)
    fresh = old.quality("chat", "p/m")
    # Rewind the clock a day: the estimate must fall back toward the prior.
    key = ("chat", "p/m")
    old._ts[key] -= 24 * 3600
    aged = old.quality("chat", "p/m", prior=0.5)
    assert fresh > 0.9
    assert aged < fresh
    assert aged == pytest.approx(0.5, abs=0.05)


def test_bandit_confidence_is_bounded(db):
    b = Bandit(db, decay_per_hour=1.0, max_evidence=20.0)
    for _ in range(200):
        b.update("chat", "p/m", 1.0)
    assert b.evidence("chat", "p/m") <= 20.0


@pytest.mark.asyncio
async def test_reward_follows_the_verifier_not_the_status_code(db):
    """A 200 carrying malformed JSON is not a success. Rewarding it taught
    the bandit to prefer exactly the model that breaks the contract."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=ok_body("a", content="this is not json {{"))

    a = cloud("a", 1)
    bandit = Bandit(db)
    router, executor, *_ = build(handler, [a], db, bandit=bandit)
    req = ChatRequest(
        messages=[ChatMessage(role="user", content="дай json")],
        response_format={"type": "json_object"},
    )
    profile = classify_l0(req)
    await executor.execute(req, profile, router.plan(req, profile), RouterMeta())
    assert bandit.quality(profile.task_class, "a/m", prior=0.5) < 0.5


@pytest.mark.asyncio
async def test_refusals_do_not_teach_the_bandit_about_quality(db):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == 1:
            return httpx.Response(429, json={"error": "rate limit"},
                                  headers={"retry-after": "1"})
        return httpx.Response(200, json=ok_body("b"))

    a, b = cloud("a", 1), cloud("b", 2, quality_score=0.5)
    bandit = Bandit(db)
    router, executor, *_ = build(handler, [a, b], db, bandit=bandit)
    await run(router, executor)
    # 'a' was rate limited, never judged: no evidence recorded for it.
    assert bandit.evidence("chat", "a/m") == 0.0


# ------------------------------------------------------- quota pressure


def test_pressure_tracks_the_remaining_quota(db):
    """burn_ratio returned 1/limit — a constant. A provider with one
    request left scored exactly like a full one, and the pool cascaded."""
    ledger = Ledger(db)
    o = cloud("a", 1, limit_rpm=10, limit_rpd=None)
    ledger.register(o)
    assert ledger.pressure(o) == pytest.approx(0.0)
    for _ in range(9):
        ledger.reserve(o, 10)
    assert ledger.pressure(o) == pytest.approx(0.9)


def test_pressure_uses_the_best_key(db, monkeypatch):
    monkeypatch.setenv("PRESSURE_KEY", "k1")
    monkeypatch.setenv("PRESSURE_KEY_2", "k2")
    ledger = Ledger(db)
    o = cloud("a", 1, limit_rpm=10, api_key_env="PRESSURE_KEY")
    ledger.register(o)
    assert o.key_count == 2
    for _ in range(10):
        ledger.reserve(o, 10, key_index=0)
    # One key is spent, the other is untouched: the offering is not stuck.
    assert ledger.pressure(o) == pytest.approx(0.0)


def test_blocked_bucket_is_maximum_pressure(db):
    ledger = Ledger(db)
    o = cloud("a", 1, limit_rpm=10)
    ledger.register(o)
    ledger.penalize(o, 60.0)
    assert ledger.pressure(o) == 1.0


# ------------------------------------------------------- rate governor


def test_governor_learns_the_real_limit(db):
    ledger = Ledger(db)
    o = cloud("a", 1, limit_rpm=20)
    ledger.register(o)
    g = RateGovernor(ledger, burst_threshold=2)
    g.on_rate_limit(o, 0)
    assert g.factor(o) == 1.0  # one refusal is noise
    g.on_rate_limit(o, 0)
    assert g.factor(o) == pytest.approx(0.75)
    assert ledger._buckets["a/m#0"]["rpm"].limit == 15


def test_governor_recovers_after_calm(db):
    ledger = Ledger(db)
    o = cloud("a", 1, limit_rpm=20)
    ledger.register(o)
    g = RateGovernor(ledger, burst_threshold=2, calm_s=0.01)
    g.on_rate_limit(o, 0)
    g.on_rate_limit(o, 0)
    time.sleep(0.02)
    g.on_success(o, 0)
    assert g.factor(o) > 0.75


# ------------------------------------------------------------- latency


def test_latency_ema_is_asymmetric():
    """Degradation is believed at once, recovery is earned. One lucky fast
    answer must not put a flapping provider back on top."""
    t = LatencyTracker(alpha_up=0.3, alpha_down=0.1)
    t.seed("p/m", 2000)
    up = t.observe("p/m", 20000)
    t2 = LatencyTracker(alpha_up=0.3, alpha_down=0.1)
    t2.seed("p/m", 20000)
    down = t2.observe("p/m", 2000)
    assert up - 2000 > 20000 - down  # rises faster than it falls


def test_drift_is_relative_to_the_offerings_own_baseline():
    t = LatencyTracker(drift_ratio=2.5, min_samples=3)
    t.seed("fast/m", 500)
    for _ in range(5):
        t.observe("fast/m", 520)
    assert t.drifted("fast/m") is False
    for _ in range(5):
        t.observe("fast/m", 9000)
    assert t.drifted("fast/m") is True


def test_scoring_uses_measured_latency_not_the_manifest(db):
    """The whole point: a provider degrading while still returning 200 OK
    has to lose its place in the plan."""
    ledger = Ledger(db)
    fast = cloud("fast", 1, ttft_p50_ms=800.0, quality_score=0.8)
    slow = cloud("slow", 2, ttft_p50_ms=800.0, quality_score=0.8)
    for o in (fast, slow):
        ledger.register(o)
    latency = LatencyTracker()
    router = Router(
        Registry([fast, slow]),
        ledger,
        CircuitBreaker(),
        latency=latency,
        stochastic=False,
    )
    req = ChatRequest(messages=[ChatMessage(role="user", content="привет")])
    profile = classify_l0(req)
    for _ in range(10):
        latency.observe("slow/m", 24000)
        latency.observe("fast/m", 900)
    plan = router.plan(req, profile)
    assert plan[0].offering.key == "fast/m"


# ------------------------------------------------------------ diversify


def named(provider, model_id, score):
    o = Offering(
        provider=provider, model_id=model_id, base_url=f"http://{provider}/v1",
        caps=CAPS, quality_score=0.9, limit_rpd=100,
    )
    return Candidate(o, score, {})


def test_plan_does_not_stack_one_provider():
    """Four models behind one host is not a ladder: when the host refuses,
    every rung fails together."""
    made = [
        named("a", "qwen3-32b", 1.0),
        named("a", "llama-3.3-70b", 0.9),
        named("a", "gemma-27b", 0.8),
        named("b", "mistral-large", 0.7),
    ]
    out = _diversify(made, per_provider=2)
    assert [c.offering.provider for c in out[:3]] == ["a", "a", "b"]
    assert len(out) == 4  # nothing is lost, the excess moves to the tail


def test_plan_does_not_stack_one_model_either():
    """Three hosts serving the same weights look diverse and are not: if
    the failure is the model, every rung fails identically."""
    made = [
        named("groq", "llama-3.3-70b", 1.0),
        named("openrouter", "meta-llama/llama-3.3-70b-instruct:free", 0.9),
        named("nvidia", "nemotron-3-super-120b", 0.8),  # a Llama derivative
        named("cerebras", "qwen3-32b", 0.7),
    ]
    out = _diversify(made, per_provider=2, per_family=2)
    assert [c.offering.provider for c in out[:3]] == ["groq", "openrouter", "cerebras"]


def test_an_unrecognised_model_is_its_own_family():
    """Over-estimating diversity costs one redundant attempt; under-
    estimating it removes a real fallback."""
    made = [named("a", "weird-thing-9000", 1.0), named("b", "other-thing", 0.9)]
    out = _diversify(made, per_family=1)
    assert [c.offering.provider for c in out] == ["a", "b"]


# ------------------------------------------------------------- inflight


@pytest.mark.asyncio
async def test_inflight_is_tracked_and_released(db):
    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.05)
        return httpx.Response(200, json=ok_body("a"))

    a = cloud("a", 1, limit_rpd=1000, limit_rpm=1000)
    router, executor, _, _, _, _ = build(handler, [a], db)
    await asyncio.gather(*(run(router, executor, f"q{i}") for i in range(3)))
    assert executor.inflight == {}  # every entry released


# ------------------------------------------------- limits stated in headers


def test_a_lower_limit_a_provider_states_tightens_the_quota(db):
    # Mistral's manifest says 30 rpm / 500k tpm; its headers say 2 / 40k.
    o = cloud("mistral", 1, limit_rpm=30, limit_tpm=500_000)
    ledger = Ledger(db)
    ledger.register(o)
    g = RateGovernor(ledger)

    def handler(request):
        return httpx.Response(200, json=ok_body(), headers={
            "x-ratelimit-limit-req-minute": "2",
            "x-ratelimit-limit-tokens-minute": "40000",
            "x-ratelimit-remaining-req-minute": "1",
        })

    adapter = OpenAICompatAdapter(httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    adapter.on_limits = g.on_headers
    req = ChatRequest(messages=[ChatMessage(role="user", content="hi")])
    asyncio.run(adapter.complete(o, req, 10.0))
    buckets = ledger._buckets["mistral/m#0"]
    assert buckets["rpm"].limit == 2
    assert buckets["tpm"].limit == 40_000
    assert buckets["rpd"].limit == 100  # not stated, untouched


def test_a_higher_stated_limit_never_loosens_the_manifest(db):
    # Groq states the Developer plan; the manifest records the free one.
    o = cloud("groq", 1, limit_rpm=30, limit_rpd=1000, limit_tpm=8000)
    ledger = Ledger(db)
    ledger.register(o)
    g = RateGovernor(ledger)
    g.on_headers(o, None, {"x-ratelimit-limit-requests": "500000",
                           "x-ratelimit-limit-tokens": "250000"})
    buckets = ledger._buckets["groq/m#0"]
    assert (buckets["rpm"].limit, buckets["rpd"].limit, buckets["tpm"].limit) == (30, 1000, 8000)


def test_a_bare_requests_limit_is_read_only_where_its_window_is_known(db):
    groq = cloud("groq", 1, limit_rpm=30, limit_rpd=1000)
    other = cloud("other", 2, limit_rpm=30, limit_rpd=1000)
    ledger = Ledger(db)
    ledger.register(groq)
    ledger.register(other)
    g = RateGovernor(ledger)
    g.on_headers(groq, None, {"x-ratelimit-limit-requests": "500"})
    g.on_headers(other, None, {"x-ratelimit-limit-requests": "20"})
    assert ledger._buckets["groq/m#0"]["rpd"].limit == 500   # Groq: per day
    assert ledger._buckets["groq/m#0"]["rpm"].limit == 30
    assert ledger._buckets["other/m#0"]["rpm"].limit == 30   # unknown window
    assert ledger._buckets["other/m#0"]["rpd"].limit == 1000


def test_a_stated_limit_is_followed_back_up_only_to_the_manifest(db):
    o = cloud("mistral", 1, limit_rpm=30)
    ledger = Ledger(db)
    ledger.register(o)
    g = RateGovernor(ledger)
    g.on_headers(o, None, {"x-ratelimit-limit-req-minute": "2"})
    g.on_headers(o, None, {"x-ratelimit-limit-req-minute": "10"})
    assert ledger._buckets["mistral/m#0"]["rpm"].limit == 10
    g.on_headers(o, None, {"x-ratelimit-limit-req-minute": "90"})
    assert ledger._buckets["mistral/m#0"]["rpm"].limit == 30


def test_429_learning_works_from_the_stated_limit_not_the_manifest(db):
    o = cloud("mistral", 1, limit_rpm=40)
    ledger = Ledger(db)
    ledger.register(o)
    g = RateGovernor(ledger, burst_threshold=2, calm_s=0.0)
    g.on_headers(o, None, {"x-ratelimit-limit-req-minute": "8"})
    g.on_rate_limit(o, 0)
    g.on_rate_limit(o, 0)
    assert ledger._buckets["mistral/m#0"]["rpm"].limit == 6   # 8 × 0.75
    for _ in range(10):
        g._learned["mistral/m#0"].last_429 = 0.0
        g._learned["mistral/m#0"].last_grow = 0.0
        g.on_success(o, 0)
    assert ledger._buckets["mistral/m#0"]["rpm"].limit == 8   # never back to 40


def test_a_busy_one_slot_local_model_does_not_collect_a_queue(tmp_path):
    """Five swarm agents queued on the one local slot, 36 s a step, and ran
    out of time while free cloud models idled: a call that would wait for
    other generations goes elsewhere, the agent's own model included."""
    from waypost.router import queued_ahead
    local = Offering(provider="local", model_id="big-local", base_url="http://127.0.0.1:1/v1",
                     is_local=True, free=True, concurrency=1, quality_score=0.9,
                     caps={Capability.TOOLS, Capability.JSON, Capability.STREAM})
    cloud_model = Offering(provider="c", model_id="flash", base_url="http://c/v1", free=True,
                           quality_score=0.75, limit_rpd=1000, limit_rpm=100,
                           caps={Capability.TOOLS, Capability.JSON, Capability.STREAM})
    ledger = Ledger(str(tmp_path / "q.db"))
    for o in (local, cloud_model):
        ledger.register(o)
    inflight: dict[str, int] = {}
    router = Router(Registry([local, cloud_model]), ledger, CircuitBreaker(), inflight=inflight,
                    stochastic=False)
    req = ChatRequest(messages=[ChatMessage(role="user", content="find the source")],
                      latency_class="batch", prefer_model=local.key)
    first = lambda: router.plan(req, classify_l0(req))[0].offering.key  # noqa: E731
    assert first() == local.key  # free slot: the agent's own model leads
    inflight[local.key] = 1  # another agent's generation is running
    assert queued_ahead(local, inflight) == 1
    assert first() == cloud_model.key
    # A new agent with no model of its own is not sent into the queue either.
    fresh = req.model_copy(update={"prefer_model": None})
    assert router.plan(fresh, classify_l0(fresh))[0].offering.key == cloud_model.key
    # Still on the ladder: it remains the last rung when the cloud fails.
    assert local.key in [c.offering.key for c in router.plan(req, classify_l0(req))]
    assert queued_ahead(cloud_model, {cloud_model.key: 5}) == 0  # no hard limit, no queue


def test_moa_matches_question_and_filters_the_pool(db, monkeypatch):
    from fastapi.testclient import TestClient
    from waypost.server import app
    from waypost.policy import Policy

    pool = [
        Offering("one", "qwen-1", "http://one", quality_score=.9),
        Offering("two", "qwen-2", "http://two", quality_score=.89),
        Offering("three", "mistral", "http://three", quality_score=.85),
        Offering("four", "vendor/mistral:free", "http://four", quality_score=.8),
        Offering("five", "paid", "http://five", free=False),
        Offering("six", "tiny", "http://six", ctx_window=1),
    ]
    for offering in pool:
        offering.caps = CAPS
    ledger = Ledger(db)
    for offering in pool:
        ledger.register(offering)
    router = Router(Registry(pool), ledger, CircuitBreaker(), stochastic=False)
    monkeypatch.setattr(app.state, "router", router, raising=False)
    monkeypatch.setattr(app.state, "policy", Policy(), raising=False)
    client = TestClient(app)
    question = {"messages": [{"role": "user", "content": "Write a Python function to sort a list"}]}
    result = client.post("/v1/moa/plan?count=2", json=question)
    assert result.status_code == 200, result.text
    plan = result.json()
    assert plan["task"] == "code"
    assert plan["authors"] == ["one/qwen-1", "three/mistral"]
    assert plan["editor"] is None
    assert "reserves" not in plan
    assert len(client.post("/v1/moa/plan?count=6", json=question).json()["authors"]) == 3
    assert client.post("/v1/moa/plan", json={**question, "privacy": "strict"}).status_code == 503


def test_monthly_refusal_applies_to_same_account_only(db):
    from waypost.providers.openai_compat import classify_error

    one = Offering("cloud", "one", "http://cloud", limit_rpd=100)
    two = Offering("cloud", "two", "http://cloud", limit_rpd=100)
    other = Offering("other", "other", "http://other", limit_rpd=100)
    router, executor, ledger, *_ = build(None, [one, two, other], db)
    executor.registry = router.registry
    error = classify_error(429, "you have reached your monthly usage limit")
    assert error.retry_after_s >= 3600
    executor._refused(one, error, 0)
    assert not ledger.can_afford(two, 1)
    assert ledger.can_afford(other, 1)


def test_moa_layer_replans_after_provider_400_and_avoids_busy_peers(db, monkeypatch):
    from fastapi.testclient import TestClient
    from waypost.server import app
    from waypost.policy import Policy
    import json

    calls = []
    pool = [Offering(name, name, f"http://{name}/v1", caps=CAPS, quality_score=score)
            for name, score in (("first", .99), ("peer", .95), ("stale", .9), ("fresh", .85))]

    async def upstream(request):
        name = request.url.host
        calls.append(name)
        if name == "first":
            await asyncio.sleep(.01)
            # This candidate disappeared after the first plan was made.
            ledger.penalize(pool[2], 3600)
            return httpx.Response(400, json={"error": {"message": "provider rejected input"}})
        if name == "peer":
            await asyncio.sleep(.03)
        return httpx.Response(200, content=b'data: {"choices":[{"delta":{"content":"draft"}}]}\n\ndata: [DONE]\n\n')

    router, executor, ledger, *_ = build(upstream, pool, db)
    router.stochastic = False
    for name, value in (("router", router), ("executor", executor), ("policy", Policy())):
        monkeypatch.setattr(app.state, name, value, raising=False)
    question = {"messages": [{"role": "user", "content": "Improve these three drafts"}]}
    client = TestClient(app)
    response = client.post("/v1/moa/layer?count=2", json=question)
    assert response.status_code == 200
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
    # The adapter retries a 400 once without the optional stream_options.
    assert calls == ["first", "peer", "first", "fresh"]
    assert {e["model"] for e in events if e.get("text")} == {"peer/peer", "fresh/fresh"}
    assert [(e["slot"], e["model"]) for e in events if e.get("failed")] == [(0, "first/first")]
    assert "provider rejected input" not in response.text
    assert client.post("/v1/moa/layer?count=2", json={**question, "privacy": "strict"}).status_code == 503
    assert len(calls) == 4


@pytest.mark.asyncio
async def test_moa_cancel_closes_inflight_drafts():
    from waypost.moa import run_layer

    started = asyncio.Event()
    active = set()

    class WaitingExecutor:
        async def draft(self, req, profile, candidate, meta):
            active.add(candidate.offering.key)
            try:
                if len(active) == 2:
                    started.set()
                await asyncio.Event().wait()
            finally:
                active.remove(candidate.offering.key)

    req = ChatRequest(messages=[ChatMessage(role="user", content="hello")])
    candidates = [Candidate(Offering(name, name, "http://mock"), 1, {}) for name in ("a", "b")]
    layer = run_layer(req, classify_l0(req), WaitingExecutor(), candidates, lambda: candidates)
    await anext(layer)
    await anext(layer)
    await asyncio.wait_for(started.wait(), 1)
    await layer.aclose()
    assert not active


@pytest.mark.parametrize("bad", ["reasoning", "inline", "empty", "interrupted", "400", "length"])
def test_moa_aggregator_replaces_unusable_stream(db, monkeypatch, bad):
    import json
    from fastapi.testclient import TestClient
    from waypost.server import app
    from waypost.policy import Policy

    calls = []
    pool = [Offering("gpu", "first", "http://gpu/v1", caps=CAPS, tier=Tier.L, ctx_window=65536, quality_score=.99),
            Offering("alt", "second", "http://alt/v1", caps=CAPS, tier=Tier.L, ctx_window=65536,
                     max_output=8192, quality_score=.8)]
    pool[0].max_output_declared = False
    pool.append(Offering("fast", "medium", "http://fast/v1", tier=Tier.M, caps=CAPS, quality_score=1.0))

    async def upstream(request):
        calls.append(json.loads(request.content))
        first = request.url.host == "gpu"
        if first and bad == "400":
            return httpx.Response(400, json={"error": "provider rejected input"})
        delta = {"content": "only final answer"}
        if first:
            delta = {"reasoning_content": "hidden"} if bad == "reasoning" else {
                "content": {"inline": "<think>hidden</think> ", "empty": "  "}.get(bad, "partial")}
        finish = "length" if first and bad in ("length", "reasoning") else "stop"
        chunk = {"choices": [{"delta": delta, "finish_reason": finish}],
                 "usage": {"completion_tokens": 4096, "completion_tokens_details":
                           {"reasoning_tokens": 4094 if first else 0}}}
        data = "data: " + json.dumps(chunk) + "\n\n"
        if first and bad == "interrupted":
            data += 'data: {"error":"upstream interrupted"}\n\n'
        return httpx.Response(200, content=data + "data: [DONE]\n\n")

    router, executor, *_ = build(upstream, pool, db)
    router.stochastic = False
    for name, value in (("router", router), ("executor", executor), ("policy", Policy())):
        monkeypatch.setattr(app.state, name, value, raising=False)
    question = {"messages": [{"role": "user", "content": "Combine drafts A, B, C"}]}
    response = TestClient(app).post("/v1/moa/aggregate", json=question)
    assert response.status_code == 200
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
    assert calls[0]["model"] == "first"
    assert all(c["model"] != "medium" for c in calls)
    assert calls[0]["max_tokens"] == 16384
    assert calls[-1]["max_tokens"] == 8192
    assert all(call["messages"] == question["messages"] for call in calls)
    assert [e["model"] for e in events if e.get("failed")] == ["gpu/first"]
    assert events[-1]["router"]["provider"] == "alt"
    assert "only final answer" in response.text and "hidden" not in response.text
    assert response.text.count("[DONE]") == 1


def test_moa_aggregator_exhaustion_does_not_publish_reasoning(db, monkeypatch):
    import json
    from fastapi.testclient import TestClient
    from waypost.server import app
    from waypost.policy import Policy

    calls = []
    pool = [Offering("gpu", "only", "http://gpu/v1", caps=CAPS, tier=Tier.L, ctx_window=8192,
                     max_output=16384, quality_score=.9),
            Offering("fast", "small", "http://fast/v1", caps=CAPS, tier=Tier.S)]

    async def upstream(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, content=b'data: {"choices":[{"delta":{"reasoning_content":"hidden"}}]}\n\ndata: [DONE]\n\n')

    router, executor, *_ = build(upstream, pool, db)
    for name, value in (("router", router), ("executor", executor), ("policy", Policy())):
        monkeypatch.setattr(app.state, name, value, raising=False)
    client = TestClient(app)
    question = {"messages": [{"role": "user", "content": "Merge three drafts into a single response."}]}
    response = client.post("/v1/moa/aggregate", json=question)
    assert 0 < calls[0]["max_tokens"] < 8192
    assert len(calls) == 1
    assert "No visible answer" in response.text
    assert "hidden" not in response.text and "waypost.route" not in response.text
    assert response.text.endswith("data: [DONE]\n\n")
    assert client.post("/v1/moa/aggregate", json={**question, "max_tokens": -1}).status_code == 422
    assert len(calls) == 1


def test_moa_editor_requires_l_even_for_pinned_model_and_simple_tasks(db, monkeypatch):
    from fastapi.testclient import TestClient
    from waypost.server import app
    from waypost.policy import Policy

    calls = []
    pool = [Offering(name, name, f"http://{name}/v1", tier=tier, caps=CAPS, quality_score=quality)
            for name, tier, quality in (("small", Tier.S, .99), ("medium", Tier.M, .98), ("large", Tier.L, .8))]

    async def upstream(request):
        calls.append(request.url.host)
        return httpx.Response(200, content=b'data: {"choices":[{"delta":{"content":"answer"}}]}\n\ndata: [DONE]\n\n')

    router, executor, ledger, *_ = build(upstream, pool, db)
    router.stochastic = False
    for name, value in (("router", router), ("executor", executor), ("policy", Policy())):
        monkeypatch.setattr(app.state, name, value, raising=False)
    client = TestClient(app)
    question = {"messages": [{"role": "user", "content": "Hi"}], "model": "medium/medium", "tier_hint": "S"}
    preview = client.post("/v1/moa/plan?count=2", json=question).json()
    assert preview["editor"] == "large/large"
    assert "large/large" not in preview["authors"]
    assert client.post("/v1/moa/aggregate", json=question).status_code == 200
    assert calls == ["large"]
    ledger.penalize(pool[2], 3600)
    response = client.post("/v1/moa/aggregate", json=question)
    assert response.status_code == 503
    assert "Tier L" in response.json()["detail"]
    assert calls == ["large"]
