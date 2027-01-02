import os
import tempfile

import pytest

from waypost.breaker import CircuitBreaker
from waypost.cache import ExactCache, cacheable, canonical_key
from waypost.classify import classify_l0, estimate_tokens
from waypost.ledger import Ledger
from waypost.providers.openai_compat import Verdict, classify_error
from waypost.registry import Offering, Registry
from waypost.router import Router
from waypost.schemas import Capability, ChatMessage, ChatRequest, Tier


def req(text="привет", **kw):
    return ChatRequest(messages=[ChatMessage(role="user", content=text)], **kw)


def offering(name="p", model="m", **kw):
    kw.setdefault("caps", {Capability.STREAM, Capability.JSON})
    o = Offering(provider=name, model_id=model, base_url="http://x/v1", **kw)
    return o


@pytest.fixture
def db():
    with tempfile.TemporaryDirectory() as d:
        yield os.path.join(d, "t.db")


# ------------------------------------------------------------- classifier


def test_short_extraction_is_tier_s():
    p = classify_l0(req("извлеки email из строки: a@b.com"))
    assert p.tier is Tier.S


def test_code_request_escalates():
    p = classify_l0(req("```python\ndef f(x):\n  return x\n```\nпочему падает?"))
    assert p.tier in (Tier.M, Tier.L)
    assert p.task_class == "code"


def test_tools_become_required_capability():
    p = classify_l0(req("посчитай", tools=[{"type": "function"}]))
    assert Capability.TOOLS in p.required_caps


def test_cyrillic_costs_more_tokens():
    assert estimate_tokens("привет мир" * 20) > estimate_tokens("hello world" * 20)


# ----------------------------------------------------------------- ledger


def test_rpd_exhaustion_blocks_offering(db):
    led = Ledger(db)
    o = offering()
    o.limit_rpd = 2
    led.register(o)
    assert led.can_afford(o, 100)
    led.reserve(o, 100)
    led.reserve(o, 100)
    assert not led.can_afford(o, 100)


def test_local_offering_is_unlimited(db):
    led = Ledger(db)
    o = offering(name="local", is_local=True)
    led.register(o)
    for _ in range(1000):
        led.reserve(o, 10_000)
    assert led.can_afford(o, 10_000)


def test_quota_survives_restart(db):
    o = offering()
    o.limit_rpd = 3
    led = Ledger(db)
    led.register(o)
    led.reserve(o, 10)
    led.reserve(o, 10)

    revived = Ledger(db)  # like after a process restart
    revived.register(o)
    assert revived.can_afford(o, 10)
    revived.reserve(o, 10)
    assert not revived.can_afford(o, 10)


def test_429_blocks_even_with_remaining_quota(db):
    led = Ledger(db)
    o = offering()
    o.limit_rpm = 100
    led.register(o)
    led.penalize(o, retry_after_s=30)
    assert not led.can_afford(o, 10)


def test_block_holds_for_an_offering_without_limits(db):
    """A retired model (404 -> 24 h block) with no declared limits used to
    have no bucket to hold the block, so it was retried on every request."""
    led = Ledger(db)
    o = offering(limit_rpm=None, limit_rpd=None, limit_tpm=None)
    led.register(o)
    assert led.can_afford(o, 10)
    led.penalize(o, retry_after_s=86400)
    assert not led.can_afford(o, 10)
    assert led.pressure(o) == 1.0
    assert led.snapshot()["p/m"] == {}
    revived = Ledger(db)
    revived.register(o)
    assert not revived.can_afford(o, 10)


# ---------------------------------------------------------------- breaker


def test_breaker_opens_then_half_opens():
    b = CircuitBreaker(threshold=2, base_cooldown_s=0.05)
    assert b.allows("p")
    b.on_failure("p")
    b.on_failure("p")
    assert b.state("p") == "open"
    assert not b.allows("p")

    import time

    time.sleep(0.06)
    assert b.state("p") == "half_open"
    # allows()/can_admit() is a pure check now — the router calls it for
    # every candidate while it is only planning, and taking the single
    # probe token there stranded providers that were never called.
    assert b.allows("p")
    assert b.allows("p")
    # The token is taken by the executor, at the real call.
    token = b.acquire_probe("p")  # exactly one probe request
    assert token is not None
    assert not b.allows("p")
    b.on_success("p")
    assert b.state("p") == "closed"


# ------------------------------------------------------------------ cache


def test_canonical_key_is_order_stable():
    a = canonical_key(req("x", temperature=0.0))
    b = canonical_key(req("x", temperature=0.0))
    assert a == b
    assert a != canonical_key(req("y", temperature=0.0))


def test_session_id_does_not_affect_cache_key():
    a = canonical_key(req("x", temperature=0.0, session_id="s1"))
    b = canonical_key(req("x", temperature=0.0, session_id="s2"))
    assert a == b


def test_nonzero_temperature_is_not_cached():
    assert cacheable(req("x", temperature=0.0))
    assert not cacheable(req("x", temperature=0.7))
    assert not cacheable(req("x", temperature=0.0, stream=True))


def test_cache_roundtrip(db):
    c = ExactCache(db)
    c.put("k", {"ok": True})
    assert c.get("k") == {"ok": True}
    assert c.get("missing") is None
    assert c.hit_rate() == 0.5


# ----------------------------------------------------------------- router


def _router(offerings, db):
    reg = Registry(offerings)
    led = Ledger(db)
    for o in offerings:
        led.register(o)
    return Router(reg, led, CircuitBreaker()), led


def test_privacy_strict_excludes_training_providers(db):
    cloud = offering("cloud", "big", trains_on_data=True)
    local = offering("local", "small", is_local=True, trains_on_data=False)
    r, _ = _router([cloud, local], db)

    plan = r.plan(req("секрет", privacy="strict"), classify_l0(req("секрет")))
    assert [c.offering.provider for c in plan] == ["local"]


def test_missing_capability_filters_out(db):
    no_tools = offering("a", "m1", caps={Capability.STREAM})
    with_tools = offering("b", "m2", caps={Capability.STREAM, Capability.TOOLS})
    r, _ = _router([no_tools, with_tools], db)

    rq = req("посчитай", tools=[{"type": "function"}])
    plan = r.plan(rq, classify_l0(rq))
    assert all(c.offering.provider == "b" for c in plan)


def test_context_overflow_filters_out(db):
    small = offering("a", "m1", ctx_window=100)
    big = offering("b", "m2", ctx_window=200_000)
    r, _ = _router([small, big], db)

    rq = req("длинный текст " * 5000)
    plan = r.plan(rq, classify_l0(rq))
    assert [c.offering.provider for c in plan] == ["b"]


def test_local_always_present_in_plan(db):
    fast = offering("cloud", "m1", quality_score=0.9, ttft_p50_ms=100)
    local = offering("local", "m2", is_local=True, quality_score=0.3, ttft_p50_ms=900)
    r, _ = _router([fast, local], db)

    plan = r.plan(req(), classify_l0(req()))
    assert plan[0].offering.provider == "cloud"
    assert any(c.offering.is_local for c in plan)  # end of the ladder


def test_explicit_dead_local_model_falls_back_without_calling_it(db):
    dead_local = offering(
        "mlx",
        "qwen",
        is_local=True,
        trains_on_data=False,
        runtime_available=False,
        quality_score=0.9,
    )
    cloud = offering("cloud", "safe", quality_score=0.5)
    r, _ = _router([dead_local, cloud], db)

    rq = req(model="mlx/qwen")
    plan = r.plan(rq, classify_l0(rq))

    assert [c.offering.key for c in plan] == ["cloud/safe"]


def test_exhausted_quota_removes_candidate(db):
    a = offering("a", "m1", quality_score=0.9)
    a.limit_rpd = 1
    b = offering("b", "m2", quality_score=0.5)
    r, led = _router([a, b], db)

    assert r.plan(req(), classify_l0(req()))[0].offering.provider == "a"
    led.reserve(a, 100)
    assert r.plan(req(), classify_l0(req()))[0].offering.provider == "b"


def test_batch_class_prefers_quota_thrift(db):
    """The background must not burn the quota needed by interactive traffic."""
    scarce = offering("scarce", "m1", quality_score=0.7, ttft_p50_ms=100)
    scarce.limit_rpd = 10
    roomy = offering("roomy", "m2", quality_score=0.7, ttft_p50_ms=4000)
    roomy.limit_rpd = 10_000
    r, _ = _router([scarce, roomy], db)

    interactive = r.plan(req(latency_class="interactive"), classify_l0(req()))
    batch = r.plan(req(latency_class="batch"), classify_l0(req()))
    assert interactive[0].offering.provider == "scarce"
    assert batch[0].offering.provider == "roomy"


def test_free_only_excludes_paid_models(db):
    paid = offering("paid", "big", quality_score=0.95, free=False)
    free = offering("free", "small", quality_score=0.5, free=True)
    r, _ = _router([paid, free], db)
    r.free_only = True
    plan = r.plan(req(), classify_l0(req()))
    assert all(c.offering.free for c in plan)
    assert not any(c.offering.provider == "paid" for c in plan)

    r.free_only = False
    hard = req(tier_hint="L")  # an easy task would keep paid behind free
    plan2 = r.plan(hard, classify_l0(hard))
    assert plan2[0].offering.provider == "paid"  # the paid one wins on score


def test_explicit_paid_model_refused_under_free_only(db):
    """An explicitly requested paid model does not bypass free_only: a rule
    must not be outweighed by an explicit name."""
    paid = offering("paid", "big", quality_score=0.95, free=False)
    free = offering("free", "small", quality_score=0.5, free=True)
    r, _ = _router([paid, free], db)
    r.free_only = True
    plan = r.plan(req("сделай", model="big"), classify_l0(req("сделай")))
    assert plan, "a plan of free ones must remain"
    assert all(c.offering.free for c in plan)
    assert not any(c.offering.provider == "paid" for c in plan)


@pytest.mark.parametrize("model", ["big", "trainer/big", "trainer"])
def test_named_model_that_trains_on_data_is_refused_under_strict(db, model):
    """Naming a model does not outweigh privacy: strict."""
    trainer = offering("trainer", "big", quality_score=0.95, trains_on_data=True)
    private = offering("private", "small", quality_score=0.5, trains_on_data=False)
    r, _ = _router([trainer, private], db)
    rq = req(model=model, privacy="strict")

    plan = r.plan(rq, classify_l0(rq))

    assert [c.offering.key for c in plan] == ["private/small"]


def test_named_model_under_strict_has_no_plan_without_a_private_provider(db):
    trainer = offering("trainer", "big", trains_on_data=True)
    r, _ = _router([trainer], db)
    rq = req(model="trainer/big", privacy="strict")

    assert r.plan(rq, classify_l0(rq)) == []


def test_named_cloud_model_is_refused_under_privacy_only(db):
    """privacy_only means on-device, even for a cloud that does not train."""
    cloud = offering("cloud", "big", quality_score=0.95, trains_on_data=False)
    local = offering("local", "small", is_local=True, trains_on_data=False)
    r, _ = _router([cloud, local], db)
    rq = req(model="cloud/big", profile="privacy_only", privacy="strict")

    plan = r.plan(rq, classify_l0(rq))

    assert [c.offering.key for c in plan] == ["local/small"]


def test_named_model_is_kept_when_privacy_allows_it(db):
    private = offering("private", "small", quality_score=0.1, trains_on_data=False)
    other = offering("other", "big", quality_score=0.95, trains_on_data=False)
    r, _ = _router([private, other], db)
    rq = req(model="private/small", privacy="strict")

    assert r.plan(rq, classify_l0(rq))[0].offering.key == "private/small"


def test_paid_provider_allowance_lets_only_that_provider_through(db):
    """Groq key moved to the pay-per-token Developer plan on purpose:
    ROUTER_PAID_PROVIDERS=groq lets Groq's paid models in, and only those."""
    groq = offering("groq", "big", quality_score=0.95, free=False)
    other = offering("paid", "huge", quality_score=0.99, free=False)
    free = offering("free", "small", quality_score=0.5, free=True)
    r, _ = _router([groq, other, free], db)
    r.free_only = True
    r.paid_providers = frozenset({"groq"})
    hard = req(tier_hint="L")  # an easy task would keep paid behind free
    plan = r.plan(hard, classify_l0(hard))
    assert plan[0].offering.provider == "groq"
    assert not any(c.offering.provider == "paid" for c in plan)
    explicit = r.plan(req("сделай", model="huge"), classify_l0(req("сделай")))
    assert not any(c.offering.provider == "paid" for c in explicit)


def test_paid_allowance_by_model_pattern():
    """The Meta coupon covers contributor models only: the rest of Meta's
    catalog stays out even though it is the same provider and key."""
    allow = frozenset({"meta/*-contributor"})
    covered = offering("meta", "muse-spark-1.3-contributor", free=False)
    full_price = offering("meta", "muse-spark-1.3", free=False)
    assert covered.may_spend(True, allow)
    assert not full_price.may_spend(True, allow)
    assert full_price.may_spend(False, allow)


def test_task_specific_quality_routes_by_task(db):
    """A code task must prefer a code model, a chat task a chat model,
    even if the overall quality_score is the same."""
    code_model = offering(
        "a", "code", quality_score=0.7, quality={"code": 0.9, "chat": 0.5}
    )
    chat_model = offering(
        "b", "chat", quality_score=0.7, quality={"code": 0.5, "chat": 0.9}
    )
    r, _ = _router([code_model, chat_model], db)

    code_req = req("```python\ndef f():\n  return 1\n```\nпочему падает?")
    code_plan = r.plan(code_req, classify_l0(code_req))
    assert code_plan[0].offering.provider == "a"  # code model

    chat_req = req("привет, как дела?")
    chat_plan = r.plan(chat_req, classify_l0(chat_req))
    assert chat_plan[0].offering.provider == "b"  # chat model


# ------------------------------------------------------- error normalizer


@pytest.mark.parametrize(
    "status,body,expected",
    [
        (429, "rate limit exceeded", Verdict.SWITCH),
        (200, "", Verdict.OK),
        (503, "upstream unavailable", Verdict.RETRY),
        (400, "invalid schema", Verdict.FATAL),
        (401, "bad key", Verdict.SWITCH),
        (402, "quota exhausted", Verdict.SWITCH),
        (400, "Model not found: grok-2", Verdict.SWITCH),
        (400, "unknown model", Verdict.SWITCH),
    ],
)
def test_error_classification(status, body, expected):
    assert classify_error(status, body).verdict is expected


def test_router_picks_local_small_model_for_tier_s(db):
    """For simple tasks (Tier S), router chooses the small model ('малютка') over heavy L-tier model."""
    local_small = offering(
        "ollama",
        "qwen3:4b-instruct",
        tier=Tier.S,
        is_local=True,
        trains_on_data=False,
        ttft_p50_ms=150.0,
        quality_score=0.5,
    )
    local_heavy = offering(
        "ollama",
        "qwen3.6:27b",
        tier=Tier.L,
        is_local=True,
        trains_on_data=False,
        ttft_p50_ms=1000.0,
        quality_score=0.8,
    )
    r, _ = _router([local_small, local_heavy], db)

    simple_req = req("извлеки число: 42")
    profile = classify_l0(simple_req)
    assert profile.tier is Tier.S

    plan = r.plan(simple_req, profile)
    assert plan[0].offering.model_id == "qwen3:4b-instruct"


def test_router_targets_local_provider_and_switches(db):
    """User can target 'ollama' or 'local' directly, and router selects best model and provides fallback."""
    ollama_s = offering("ollama", "llama3.2:3b", tier=Tier.S, is_local=True)
    ollama_l = offering("ollama", "qwen3.6:27b", tier=Tier.L, is_local=True)
    lmstudio_s = offering("lmstudio", "smollm:135m", tier=Tier.S, is_local=True)

    r, _ = _router([ollama_s, ollama_l, lmstudio_s], db)

    # Targeting provider 'ollama'
    targeted_req = req("привет", model="ollama")
    profile = classify_l0(targeted_req)
    plan = r.plan(targeted_req, profile)

    assert plan[0].offering.provider == "ollama"
    # Fallback to other local provider is present
    providers_in_plan = [c.offering.provider for c in plan]
    assert "ollama" in providers_in_plan
    assert "lmstudio" in providers_in_plan


def test_router_places_local_model_as_fallback_ladder(db):
    """The ladder is score-ordered and still ends with a usable local model."""
    cloud_m = offering("groq", "compound", tier=Tier.M, is_local=False, quality_score=0.8)
    cloud_l = offering("nvidia", "nemotron", tier=Tier.L, is_local=False, quality_score=0.9)
    local_qwen = offering("mlx", "mlx-community/Qwen3.6-27B-4bit", tier=Tier.L, is_local=True, quality_score=0.85)

    r, _ = _router([cloud_m, cloud_l, local_qwen], db)

    # Standard auto routing
    auto_req = req("напиши эссе про квантовую физику")
    profile = classify_l0(auto_req)
    plan = r.plan(auto_req, profile, limit=3)

    assert len(plan) == 3
    scores = [c.score for c in plan]
    assert scores == sorted(scores, reverse=True)
    # The local model rides along in score order, not parked at the end
    assert any(c.offering.provider == "mlx" for c in plan)


def test_weak_local_is_kept_as_last_fallback_rung(db):
    """A local model that scores worst is still kept as the final rung."""
    cloud_m = offering("groq", "compound", tier=Tier.M, is_local=False, quality_score=0.8)
    cloud_l = offering("nvidia", "nemotron", tier=Tier.L, is_local=False, quality_score=0.9)
    weak_local = offering("mlx", "tiny", tier=Tier.S, is_local=True, quality_score=0.1)

    r, _ = _router([cloud_m, cloud_l, weak_local], db)

    auto_req = req("напиши эссе про квантовую физику")
    plan = r.plan(auto_req, classify_l0(auto_req), limit=2)

    assert len(plan) == 2
    assert plan[-1].offering.is_local
    assert plan[-1].offering.provider == "mlx"


def test_doomed_cheap_first_rung_is_skipped(db):
    """Score says cheap first, but its own track record says fail: start higher."""
    cheap = offering(
        "cheap", "small", tier=Tier.S, quality_score=0.95, ttft_p50_ms=50
    )
    strong = offering(
        "good", "big", tier=Tier.M, quality_score=0.7, ttft_p50_ms=2000
    )
    local = offering("local", "qwen", tier=Tier.L, is_local=True, quality_score=0.3)
    r, _ = _router([cheap, strong, local], db)

    rq = req("привет")
    p = classify_l0(rq)
    assert p.tier is Tier.S
    plan = r.plan(rq, p, limit=3)
    assert plan[0].offering.provider == "cheap"

    # High-trust failure record for this exact offering → skipped.
    r._neighbor_cache = {plan[0].offering.key: (0.1, 0.9)}
    skipped = r._skip_doomed_first_rungs(plan)
    assert [c.offering.provider for c in skipped] == ["good", "local"]

    # Thin evidence → the saving of the cascade is kept, nothing skipped.
    r._neighbor_cache = {plan[0].offering.key: (0.1, 0.2)}
    assert r._skip_doomed_first_rungs(plan) == plan

    # The last rung is never skipped: a weak answer beats no answer.
    assert r._skip_doomed_first_rungs(plan[-1:]) == plan[-1:]


def test_similar_failures_skip_the_cheap_attempt_end_to_end(db):
    """Neighbourhood evidence for the specific candidate moves it out of
    the first position without raising the floor for everyone."""
    from waypost.ledger import Ledger
    from waypost.neighbors import NeighborIndex
    from waypost.registry import Registry

    cheap = offering(
        "cheap", "small", tier=Tier.S, quality_score=0.95, ttft_p50_ms=50
    )
    strong = offering(
        "good", "big", tier=Tier.M, quality_score=0.7, ttft_p50_ms=2000
    )
    local = offering("local", "qwen", tier=Tier.L, is_local=True, quality_score=0.3)
    reg = Registry([cheap, strong, local])
    led = Ledger(db)
    for o in (cheap, strong, local):
        led.register(o)

    idx = NeighborIndex()
    vec = [1.0] * 8
    for reward in (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0):
        idx.add(vec, cheap.key, reward)
    for _ in range(8):
        idx.add(vec, strong.key, 1.0)

    from waypost.router import Router

    r = Router(reg, led, CircuitBreaker(), neighbors=idx)
    rq = req("привет")
    p = classify_l0(rq)
    p.embedding = vec
    plan = r.plan(rq, p, limit=3)

    assert p.tier is Tier.S  # the floor was not raised for everyone
    assert plan[0].offering.provider == "good"
    assert any(c.offering.provider == "local" for c in plan)


def test_best_scoring_local_leads_the_ladder(db):
    """A local model that scores best is tried first, not parked at the end."""
    cloud = offering(
        "groq", "big", tier=Tier.S, is_local=False,
        quality_score=0.5, ttft_p50_ms=4000,
    )
    local = offering(
        "ollama", "small", tier=Tier.S, is_local=True,
        quality_score=0.95, ttft_p50_ms=100,
    )

    r, _ = _router([cloud, local], db)

    plan = r.plan(req("привет"), classify_l0(req("привет")), limit=2)

    assert plan[0].offering.provider == "ollama"
    assert plan[0].score >= plan[1].score


def test_ollama_cloud_marker_is_not_sent_upstream():
    """ollama.com 404s on 'cloud/gpt-oss:20b'; it knows 'gpt-oss:20b'."""
    from waypost.prefix import build_payload
    from waypost.schemas import ChatRequest

    o = offering(name="ollama", model="cloud/gpt-oss:20b")
    req = ChatRequest(model="auto", messages=[{"role": "user", "content": "hi"}])
    assert o.key == "ollama/cloud/gpt-oss:20b"
    assert build_payload(req, o)["model"] == "gpt-oss:20b"
    assert offering(name="openrouter", model="cloud/x").wire_model_id == "cloud/x"


def test_402_switches_instead_of_stopping_the_ladder():
    from waypost.providers.openai_compat import Verdict, classify_error

    body = '{"error":{"message":"this model is not included in your free usage"}}'
    err = classify_error(402, body)
    assert err.verdict is Verdict.SWITCH
    assert err.retry_after_s >= 3600


def test_local_ollama_does_not_think_unless_asked():
    """qwen3.x on local Ollama thinks by default: 18 s instead of 0.9 s, and
    on long tasks a truncated reply after 15 minutes."""
    from waypost.prefix import build_payload
    from waypost.schemas import ChatRequest

    msgs = [{"role": "user", "content": "hi"}]
    local = offering(name="local", model="qwen3.8:27b-mlx", is_local=True)
    cloud = offering(name="ollama", model="cloud/gpt-oss:120b")
    assert build_payload(ChatRequest(messages=msgs), local)["reasoning_effort"] == "none"
    assert "reasoning_effort" not in build_payload(
        ChatRequest(messages=msgs, thinking_mode=True), local)
    assert "reasoning_effort" not in build_payload(ChatRequest(messages=msgs), cloud)


def test_payment_required_mentioning_quota_is_a_long_block():
    from waypost.providers.openai_compat import Verdict, classify_error
    body = ('{"message":"Payment required to access this resource. Visit your billing tab.",'
            '"type":"payment_required_error","param":"quota","code":"payment_required"}')
    err = classify_error(402, body)
    assert err.verdict is Verdict.SWITCH and err.retry_after_s >= 3600


def test_offering_reasoning_effort_is_sent_unless_thinking_is_asked():
    """Meta Muse reasons before every reply: the manifest's minimal effort
    cut a one-word answer from 233 reasoning tokens to 41."""
    from waypost.prefix import build_payload

    o = offering("meta", "muse", reasoning_effort="minimal")
    plain = ChatRequest(messages=[{"role": "user", "content": "hi"}])
    assert build_payload(plain, o)["reasoning_effort"] == "minimal"
    thinking = ChatRequest(messages=[{"role": "user", "content": "hi"}], thinking_mode=True)
    assert "reasoning_effort" not in build_payload(thinking, o)
    assert "reasoning_effort" not in build_payload(plain, offering("groq", "x"))


def test_manifest_reasoning_effort_reaches_meta_models():
    from waypost.config import Settings

    reg = Registry.from_manifest(Settings().manifest_path)
    assert reg.get("meta/muse-spark-1.3-contributor").reasoning_effort == "minimal"


def test_paid_offering_cost_from_manifest_price_and_billing_label():
    o = offering("meta", "muse", free=False, price_in=0.10e-6, price_out=0.20e-6,
                 billing_note="coupon")
    assert o.billing() == "coupon"
    assert o.estimate_cost(1_000_000, 500_000) == pytest.approx(0.20)
    assert offering("groq", "x", free=False).estimate_cost(10, 10) is None
    assert offering("free", "x", free=True).estimate_cost(10, 10) == 0.0
    o.set_prices({"prompt": 0.000000075, "completion": 0.0000003})
    assert o.price_out == pytest.approx(3e-7)


def test_manifest_price_is_per_million_tokens():
    from waypost.config import Settings

    o = Registry.from_manifest(Settings().manifest_path).get("meta/muse-spark-1.3-contributor")
    assert o.price_in == pytest.approx(0.10e-6) and o.billing() == "coupon"


def test_list_prices_survive_a_registry_rebuild():
    """Groq's prices come from /models; a hot reload rebuilt from the
    manifest must not leave its answers unpriced until the next discovery."""
    live = Registry([offering("groq", "m", free=False)])
    live.get("groq/m").set_prices({"prompt": 1e-7, "completion": 3e-7})
    fresh = live.carry_over([offering("groq", "m", free=False)])
    assert fresh[0].price_out == pytest.approx(3e-7)
    pinned = live.carry_over([offering("groq", "m", free=False, price_in=5e-7, price_out=9e-7)])
    assert pinned[0].price_in == pytest.approx(5e-7)


def _spend_router(db):
    coupon = offering("meta", "muse-contributor", tier=Tier.L, quality_score=0.95,
                      free=False, billing_note="coupon")
    free = offering("gemini", "flash", tier=Tier.M, quality_score=0.6, free=True)
    r, _ = _router([coupon, free], db)
    r.free_only = False
    return r


def test_easy_task_does_not_spend_the_coupon_first(db):
    """Live: Auto sent "name three primary colors" to the Meta coupon model,
    which outscored every free one. A paid model is a fallback for easy
    work, not the lead."""
    r = _spend_router(db)
    plan = r.plan(req("назови три основных цвета"), classify_l0(req("назови три основных цвета")))
    assert [c.offering.provider for c in plan] == ["gemini", "meta"]


@pytest.mark.parametrize("kw", [{"tier_hint": "L"}, {"thinking_mode": True}])
def test_hard_task_may_lead_with_the_paid_model(db, kw):
    r = _spend_router(db)
    q = req("спроектируй миграцию схемы", **kw)
    plan = r.plan(q, classify_l0(q))
    assert plan[0].offering.provider == "meta"


def test_ollama_cloud_names_are_recognised_by_their_suffix():
    """Ollama names cloud models glm-5.3:cloud / gpt-oss:120b-cloud; read as
    local they would get the local tail's treatment."""
    from waypost.registry import is_cloud_ollama_model

    assert is_cloud_ollama_model("glm-5.3:cloud")
    assert is_cloud_ollama_model("gpt-oss:120b-cloud")
    assert is_cloud_ollama_model("cloud/kimi-k3")
    assert not is_cloud_ollama_model("qwen3.6:35b-mlx")


def test_ollama_cloud_subscription_is_paid_at_zero_per_token():
    from waypost.config import Settings

    reg = Registry.from_manifest(Settings().manifest_path)
    assert reg.get("ollama-cloud/deepseek-v4.1-flash:1017-cloud").spend_first
    o = reg.get("ollama-cloud/glm-5.3:cloud")
    assert not o.spend_first
    assert not o.is_local and o.usable
    assert o.billing() == "subscription" and o.estimate_cost(1000, 1000) == 0.0
    assert not o.may_spend(True) and o.may_spend(True, frozenset({"ollama-cloud"}))


def test_spend_first_model_leads_easy_tasks_ahead_of_free_ones(db):
    """The subscription's light model leads an easy task even when a free
    one scores higher: flat-rate capacity left idle is lost, free quotas
    are the reserve. The heavy subscription model still waits."""
    flash = offering("ollama-cloud", "flash", tier=Tier.M, quality_score=0.6,
                     free=False, spend_first=True)
    heavy = offering("ollama-cloud", "pro", tier=Tier.L, quality_score=0.95, free=False)
    free = offering("gemini", "flash", tier=Tier.M, quality_score=0.9, free=True)
    r, _ = _router([flash, heavy, free], db)
    r.free_only = False
    r.stochastic = False
    q = req("назови три основных цвета")
    assert [c.offering.key for c in r.plan(q, classify_l0(q))] == [
        "ollama-cloud/flash", "gemini/flash", "ollama-cloud/pro"]


def test_spend_first_does_not_lead_code_or_an_escalation(db):
    """Code goes to whoever scores best for it; an escalation must not put
    first again the model whose answer just failed its check."""
    flash = offering("ollama-cloud", "flash", tier=Tier.M, quality_score=0.6,
                     free=False, spend_first=True)
    free = offering("gemini", "flash", tier=Tier.M, quality_score=0.9, free=True)
    r, _ = _router([flash, free], db)
    r.free_only = False
    r.stochastic = False
    code = req("напиши функцию на python, которая разворачивает связный список")
    p = classify_l0(code)
    assert p.task_class == "code"
    assert r.plan(code, p)[0].offering.key == "gemini/flash"
    easy = req("назови три основных цвета")
    assert r.plan_escalated(easy, classify_l0(easy), Tier.M)[0].offering.key == "gemini/flash"


def test_spend_first_still_leads_when_the_predictor_raises_the_tier(db):
    """A pre-emptive raise S→M is not an escalation: nothing has failed
    yet, and the flat-rate model is an M — it still leads."""
    flash = offering("ollama-cloud", "flash", tier=Tier.M, quality_score=0.6,
                     free=False, spend_first=True)
    free = offering("gemini", "flash", tier=Tier.M, quality_score=0.9, free=True)
    r, _ = _router([flash, free], db)
    r.free_only = False
    r.stochastic = False
    r.predicted_tier = lambda p, floor=None: Tier.M
    q = req("назови три основных цвета")
    p = classify_l0(q)
    assert p.tier is Tier.S
    assert r.plan(q, p)[0].offering.key == "ollama-cloud/flash"


def test_the_guards_marker_does_not_reach_the_provider():
    """Mistral answered 422 to `name` on a user message, and a search ended there."""
    from waypost.prefix import build_payload
    from waypost.registry import Offering
    from waypost.schemas import ChatMessage

    o = Offering(provider="p", model_id="m", base_url="http://x/v1")
    req = ChatRequest(messages=[ChatMessage(role="user", name="web_results", content="a"),
                                ChatMessage(role="user", name="Anna", content="b")])
    sent = build_payload(req, o)["messages"]
    assert "name" not in sent[0] and sent[1]["name"] == "Anna"
    assert req.messages[0].name == "web_results"  # the guard still sees it
