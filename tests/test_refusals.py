"""A refusal keeps the refused model out of the ladder as long as it holds."""
import json
import time
from types import SimpleNamespace

import httpx

from waypost.executor import Executor
from waypost.ledger import Ledger
from waypost.providers.openai_compat import ProviderError, Verdict, classify_error
from waypost.registry import Offering, Registry

def openrouter_daily():
    # Calculate at use time: a full suite can run long after collection.
    return json.dumps({"error": {
        "message": "Rate limit exceeded: free-models-per-day-high-balance. ", "code": 429,
        "metadata": {"headers": {"X-RateLimit-Limit": "1000", "X-RateLimit-Remaining": "0",
                                 "X-RateLimit-Reset": str(int((time.time() + 5 * 3600) * 1000))}}}})


def test_a_daily_quota_waits_until_its_reset_not_a_minute():
    exc = classify_error(429, openrouter_daily(), httpx.Headers())
    assert exc.verdict is Verdict.SWITCH and exc.scope == "free_tier"
    assert 5 * 3600 - 60 < exc.retry_after_s <= 5 * 3600


def test_a_daily_quota_without_a_reset_waits_an_hour():
    exc = classify_error(429, '{"error": "daily limit reached"}', httpx.Headers())
    assert exc.retry_after_s >= 3600 and exc.scope == ""


def test_a_per_minute_429_keeps_retry_after():
    exc = classify_error(429, '{"error": "rate limit"}', httpx.Headers({"retry-after": "7"}))
    assert exc.retry_after_s == 7


def test_a_zero_limit_is_a_model_outside_the_plan():
    exc = classify_error(429, '{"message":"Rate limit exceeded"}',
                         httpx.Headers({"x-ratelimit-limit-req-minute": "0"}))
    assert exc.retry_after_s == 86400


def _offering(provider, model):
    return Offering(provider=provider, model_id=model, base_url="http://x/v1", limit_rpd=100)


def _stack(tmp_path, *offerings):
    registry = Registry(list(offerings))
    ledger = Ledger(tmp_path / "q.db")
    for o in registry.all():
        ledger.register(o)
    return registry, ledger, SimpleNamespace(ledger=ledger, registry=registry)


def test_the_free_tier_quota_blocks_every_free_model_of_that_provider(tmp_path):
    a, b = _offering("openrouter", "x/a:free"), _offering("openrouter", "y/b:free")
    paid, other = _offering("openrouter", "z/paid"), _offering("groq", "w:free")
    registry, ledger, ex = _stack(tmp_path, a, b, paid, other)
    Executor._refused(ex, a, classify_error(429, openrouter_daily(), httpx.Headers()), 0)
    assert not ledger.can_afford(a, 10) and not ledger.can_afford(b, 10)
    assert ledger.can_afford(paid, 10) and ledger.can_afford(other, 10)


def test_a_410_takes_the_model_out_of_the_pool_at_once(tmp_path):
    gone, alive = _offering("ollama", "old"), _offering("ollama", "new")
    registry, ledger, ex = _stack(tmp_path, gone, alive)
    Executor._refused(ex, gone, ProviderError(Verdict.SWITCH, 410, "model retired or not found", 86400.0), 0)
    assert gone.lifecycle == "quarantine" and gone not in registry.usable()
    assert alive in registry.usable()


def test_a_404_is_only_blocked_not_retired(tmp_path):
    o = _offering("ollama", "cold")
    registry, ledger, ex = _stack(tmp_path, o)
    Executor._refused(ex, o, ProviderError(Verdict.SWITCH, 404, "model retired or not found", 86400.0), 0)
    assert o.lifecycle == "active" and not ledger.can_afford(o, 10)
