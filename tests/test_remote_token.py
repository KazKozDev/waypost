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


# A page in the user's browser also arrives from loopback, so the address
# alone does not say who is asking. Its Origin does.


@pytest.mark.parametrize("origin", [
    "https://evil.example", "http://localhost.evil.example", "http://127.0.0.1.evil.example",
    "http://127.0.0.1@evil.example", "null", "http://192.168.1.9",
])
def test_foreign_pages_are_refused(settings, origin):
    for token in ("", "s3cret"):
        settings.api_token = token
        assert _get("127.0.0.1", {"Origin": origin}).status_code == 403


@pytest.mark.parametrize("origin", [
    "http://127.0.0.1:8080", "http://localhost:3000", "http://[::1]:8080",
])
def test_local_pages_are_served(settings, origin):
    assert _get("127.0.0.1", {"Origin": origin}).status_code == 200


def test_an_allowed_origin_or_a_token_is_enough(settings):
    settings.api_token = "s3cret"
    settings.allowed_origins = "https://waypost.tail.example, https://b.example"
    assert _get("127.0.0.1", {"Origin": "https://waypost.tail.example"}).status_code == 200
    assert _get("127.0.0.1", {"Origin": "https://c.example"}).status_code == 403
    assert _get("127.0.0.1", {"Origin": "https://c.example",
                              "Authorization": "Bearer s3cret"}).status_code == 200


@pytest.mark.parametrize("origin, allowed", [
    ("https://evil.example", False), ("http://localhost.evil.example", False),
    ("http://localhost:3000", True), ("http://127.0.0.1:8080", True),
])
def test_preflight_allows_only_local_pages(origin, allowed):
    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=srv.app),
                                     base_url="http://127.0.0.1:8080") as c:
            return await c.options("/v1/providers/keys", headers={
                "Origin": origin, "Access-Control-Request-Method": "POST"})
    headers = asyncio.run(go()).headers
    assert headers.get("access-control-allow-origin") == (origin if allowed else None)
