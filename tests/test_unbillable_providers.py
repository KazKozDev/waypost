"""Providers that cannot charge anyone: called without an account, or
counting a free daily quota in price units. A price in the catalogue or a
cost in the answer does not make them paid."""
import httpx
import pytest

from waypost.discovery import discover_provider
from waypost.breaker import CircuitBreaker
from waypost.executor import Executor
from waypost.keys import key_names
from waypost.ledger import Ledger
from waypost.paused import page_id
from waypost.providers.openai_compat import OpenAICompatAdapter
from waypost.registry import Offering, Registry
from waypost.telemetry import Telemetry

LIST_PRICE = [{"id": "m", "pricing": {"prompt": "0.0000005", "completion": "0.000003"}}]


class Catalogue:
    async def list_models(self, provider, timeout=30.0):
        return LIST_PRICE


def _offering(**kw) -> Offering:
    return Offering(provider="host", model_id="m", base_url="http://x/v1", free=True,
                    discover=False, **kw)


UNBILLABLE = [{"keyless": True}, {"api_key_env": "K", "never_bills": True}]


@pytest.mark.asyncio
@pytest.mark.parametrize("kw", UNBILLABLE)
async def test_a_list_price_does_not_demote_an_unbillable_model(kw):
    o = _offering(**kw)
    result = await discover_provider(Catalogue(), Registry([o]), o)
    assert result["demoted"] == []
    assert o.free


@pytest.mark.asyncio
@pytest.mark.parametrize("kw", [{}, {"api_key_env": "K"}, {"api_key_env": "K", "keyless": True}])
async def test_a_list_price_still_demotes_any_other_model(kw):
    o = _offering(**kw)
    await discover_provider(Catalogue(), Registry([o]), o)
    assert not o.free


def test_the_manifest_lists_keyless_free_models_as_usable():
    offerings = Registry.from_manifest("config/providers.yaml").all()
    for name in ("ovhcloud", "kilo"):
        models = [o for o in offerings if o.provider == name]
        assert models and all(o.usable and o.free and o.trains_on_data for o in models)


@pytest.mark.parametrize("kw, free", [(UNBILLABLE[0], True), (UNBILLABLE[1], True), ({"api_key_env": "K"}, False)])
def test_a_cost_in_the_answer_demotes_only_who_can_bill(kw, free, tmp_path):
    executor = Executor(
        OpenAICompatAdapter(httpx.AsyncClient()), Ledger(tmp_path / "l.db"),
        CircuitBreaker(), Telemetry(tmp_path / "l.db"),
    )
    o = _offering(**kw)
    body = {"usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 1.5e-05}}
    executor._check_billed(o, body)
    assert o.free is free
    assert executor._usage_details(o, body)[3] == (0.0 if free else 1.5e-05)


NEW = {"requesty": "REQUESTY_API_KEY", "cohere": "COHERE_API_KEY",
       "amd": "AMD_TOKEN_FACTORY_API_KEY", "freeinference": "FREEINFERENCE_API_KEY"}


@pytest.mark.parametrize("name, env", NEW.items())
def test_a_new_provider_joins_the_pool_only_with_its_key(name, env, monkeypatch):
    monkeypatch.setattr("waypost.keychain.get", lambda *a, **k: None)
    monkeypatch.delenv(env, raising=False)
    models = [o for o in Registry.from_manifest("config/providers.yaml").all() if o.provider == name]
    assert models and not any(o.usable for o in models)
    monkeypatch.setenv(env, "k")
    assert all(o.usable and o.free and o.trains_on_data for o in models)
    assert env in key_names() and page_id(name) == name
