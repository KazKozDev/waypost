"""Remote clients need ROUTER_API_TOKEN; loopback never does."""
import asyncio

import httpx
import pytest

import waypost.server as srv


async def _ok(scope, receive, send):
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"ok"})


def _get(client_ip, headers=None):
    transport = httpx.ASGITransport(
        app=srv.RemoteTokenMiddleware(_ok), client=(client_ip, 5000))

    async def go():
        async with httpx.AsyncClient(transport=transport,
                                     base_url="http://w") as c:
            return await c.get("/v1/models", headers=headers or {})
    return asyncio.run(go())


@pytest.fixture
def settings(monkeypatch):
    s = srv.Settings(_env_file=None)
    monkeypatch.setattr(srv, "settings", s)
    return s


def test_loopback_needs_nothing(settings):
    settings.host, settings.api_token = "0.0.0.0", "s3cret"
    assert _get("127.0.0.1").status_code == 200
    assert _get("::1").status_code == 200


def test_remote_needs_the_token(settings):
    settings.host, settings.api_token = "0.0.0.0", "s3cret"
    assert _get("192.168.1.50").status_code == 401
    assert _get("192.168.1.50", {"Authorization": "Bearer nope"}).status_code == 401
    assert _get("192.168.1.50", {"Authorization": "Bearer s3cret"}).status_code == 200


def test_open_bind_without_token_refuses_remote(settings):
    settings.host, settings.api_token = "0.0.0.0", ""
    r = _get("192.168.1.50")
    assert r.status_code == 401
    assert "ROUTER_API_TOKEN" in r.json()["error"]
