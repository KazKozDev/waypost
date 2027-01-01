"""Pausing a provider from the Providers page."""

from waypost import paused
from waypost.registry import Offering

from test_server import client  # noqa: F401  (fixture)


def _offering(provider: str) -> Offering:
    return Offering(provider=provider, model_id="m", base_url="http://x/v1")


def test_paused_offering_is_not_usable_and_resumes():
    o = _offering("groq")
    assert o.usable
    paused.set_paused("groq", True)
    assert not o.usable
    paused.set_paused("groq", False)
    assert o.usable


def test_aliases_follow_the_providers_page_id():
    paused.set_paused("gemini", True)
    assert not _offering("google").usable
    assert _offering("groq").usable


def test_ollama_cloud_row_pauses_cloud_models_not_local_ones():
    # The "Ollama Cloud" row has id "ollama", but an offering named
    # "ollama" is the daemon on this machine; the cloud models are
    # "ollama-cloud". Pausing the row once paused the wrong ones.
    paused.set_paused("ollama", True)
    assert not _offering("ollama-cloud").usable
    assert _offering("ollama").usable


def test_pause_survives_a_restart(tmp_path):
    path = tmp_path / "p.json"
    paused.configure(path)
    paused.set_paused("groq", True)
    paused.configure(path)  # forget the cache, as a new process would
    assert paused.is_paused("GROQ")


def test_pause_endpoint(client):  # noqa: F811
    r = client.post("/v1/providers/pause", json={"provider": "groq", "paused": True})
    assert r.status_code == 200
    assert r.json()["paused"] is True
    data = client.get("/v1/providers/keys").json()
    assert next(p for p in data["providers"] if p["id"] == "groq")["paused"] is True
    assert "Resume" in client.get("/providers").text

    r = client.post("/v1/providers/pause", json={"provider": "groq", "paused": False})
    assert r.json()["paused"] is False

    assert client.post("/v1/providers/pause", json={"provider": "nope", "paused": True}).status_code == 400
    assert client.post("/v1/providers/pause", json={"provider": "groq", "paused": "yes"}).status_code == 400
