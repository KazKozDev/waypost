"""Isolate the suite from whatever is in the developer's working copy.

Settings read `.env`, and `load_env()` copies it into the environment. So
a test asserting a feature's behaviour was really asserting that the
person running it had not switched that feature off — which is how
test_pii_forces_strict_without_explicit_flag came to fail on one machine
and pass in CI for weeks. The failure was real and the code was fine: a
local `.env` carried ROUTER_ENABLE_PII=false.

Pointing the env file at a path that does not exist makes every test
start from the declared defaults, and anything a test needs beyond them
it sets itself, visibly.
"""
import os

import pytest

os.environ["ROUTER_ENV_FILE"] = "/nonexistent/waypost-tests.env"


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch):
    """Strip ROUTER_* out of the environment for the duration of a test.

    Both halves matter: the env file is ignored above, and the variables
    it may already have exported into this process are removed here.
    """
    for name in list(os.environ):
        if name.startswith("ROUTER_") and name != "ROUTER_ENV_FILE":
            monkeypatch.delenv(name, raising=False)
    yield


@pytest.fixture(autouse=True)
def _isolated_swarm_memory(monkeypatch, tmp_path):
    """Swarm memory lives next to the run directories. Every test's
    tmp_path shares one parent, so without this the lessons of one test
    would steer the plans and model choices of the next."""
    from waypost.swarm.engine import SwarmEngine

    path = tmp_path / "swarm-memory.jsonl"
    monkeypatch.setattr(SwarmEngine, "_memory_path", lambda self: path)


@pytest.fixture(autouse=True)
def _no_swarm_retry_pause(monkeypatch):
    """Retrying a failed model call pauses in production; tests need the
    retries, not the waiting."""
    from waypost.swarm.engine import SwarmEngine

    monkeypatch.setattr(SwarmEngine, "RETRY_BACKOFF_S", 0.0)


@pytest.fixture(autouse=True)
def _no_swarm_outage_pause(monkeypatch):
    from waypost.swarm.engine import SwarmEngine

    monkeypatch.setattr(SwarmEngine, "OUTAGE_BACKOFF_S", 0.0)
    monkeypatch.setattr(SwarmEngine, "MODEL_OUTAGE_BACKOFF_S", 0.0)


@pytest.fixture(autouse=True)
def _swarm_engine_default(monkeypatch, request):
    """The suite written for v1 exercises the fixed phases; v2 tests ask for
    the coordinator explicitly (engine="coordinator")."""
    monkeypatch.setenv("WAYPOST_SWARM_ENGINE", "pipeline")


@pytest.fixture(autouse=True)
def _isolated_paused_providers(tmp_path):
    """Providers paused on the developer's Providers page must not make
    their models vanish from the suite's pools."""
    from waypost import paused

    paused.configure(tmp_path / "paused_providers.json")
    yield
    paused.configure(tmp_path / "paused_providers.json")
