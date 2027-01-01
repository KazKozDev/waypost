"""ROUTER_ENABLE_LOCAL_MODELS=false: nothing on this machine is asked to run
a model, however it came to be known."""
import asyncio

import httpx
import pytest

from waypost.discovery import run_discovery
from waypost.providers.openai_compat import OpenAICompatAdapter
from waypost.registry import Offering, Registry
from waypost.swarm.llm import SwarmsBackend
from waypost.swarm.models import SwarmConfig


def _discover(registry: Registry) -> list[str]:
    asked = []

    def engine(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        return httpx.Response(200, json={"data": [{"id": "qwen-local"}]})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(engine)) as http:
            await run_discovery(OpenAICompatAdapter(http), registry)

    asyncio.run(go())
    return asked


def _configured() -> Offering:
    return Offering(provider="local", model_id="m", base_url="http://127.0.0.1:11434/v1",
                    is_local=True, runtime_available=True)


@pytest.mark.parametrize("value", ["false", "0", "no", "off", " False "])
def test_local_engines_are_neither_polled_nor_used(monkeypatch, value):
    monkeypatch.setenv("ROUTER_ENABLE_LOCAL_MODELS", value)
    empty = Registry([])
    assert _discover(empty) == []
    assert empty.all() == []

    registry = Registry([_configured()])
    assert _discover(registry) == []
    assert registry.usable() == []


def test_local_engines_work_by_default():
    registry = Registry([])
    assert _discover(registry)
    assert any(o.is_local for o in registry.usable())
    assert _configured().usable


def test_swarm_does_not_ask_a_local_decision_model(monkeypatch):
    backend = SwarmsBackend.__new__(SwarmsBackend)
    backend.config = SwarmConfig(decision_model="clef")
    assert backend.decider()
    monkeypatch.setenv("ROUTER_ENABLE_LOCAL_MODELS", "false")
    assert backend.decider() is None
    backend.config = SwarmConfig(decision_model="clef:cloud")
    assert backend.decider()
