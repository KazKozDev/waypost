"""Providers called without a key or an account: nobody can be billed, so a
list price in their catalogue does not make them paid."""
import pytest

from waypost.discovery import discover_provider
from waypost.registry import Offering, Registry

LIST_PRICE = [{"id": "m", "pricing": {"prompt": "0.0000005", "completion": "0.000003"}}]


class Catalogue:
    async def list_models(self, provider, timeout=30.0):
        return LIST_PRICE


def _offering(**kw) -> Offering:
    return Offering(provider="host", model_id="m", base_url="http://x/v1", free=True,
                    discover=False, **kw)


@pytest.mark.asyncio
async def test_a_list_price_does_not_demote_a_keyless_free_model():
    o = _offering(keyless=True)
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
