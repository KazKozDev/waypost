"""Web search over MCP: the client, the chat's search loop, the swarm's use.

The MCP server here is tests/fixtures/mock_search_mcp.py — a real stdio
server with canned answers, so the client is tested over the real protocol.
"""
import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

pytest.importorskip("mcp")

from waypost.guard import scan_text  # noqa: E402
from waypost.search import SearchClient, SearchResult  # noqa: E402

MOCK = Path(__file__).parent / "fixtures" / "mock_search_mcp.py"
MOCK_CMD = f"{sys.executable} {MOCK}"


# ------------------------------------------------------------------ client


def _with_client(coro_fn, **kw):
    async def main():
        c = SearchClient(MOCK_CMD, scan=scan_text, **kw)
        c.start()
        try:
            return await coro_fn(c)
        finally:
            await c.close()
    return asyncio.run(main())


def test_client_searches_and_reports_sources():
    async def run(c):
        r = await c.call("web_search", {"query": "python"})
        return r, c.status()
    r, status = _with_client(run)
    assert r.ok and r.count == 2
    assert r.sources == ["https://one.example/a", "https://two.example/b"]
    assert status["available"] and status["tools"] == ["web_search", "web_search_recent", "web_read"]


def test_client_cuts_long_results_and_flags_injections():
    async def run(c):
        return (await c.call("web_search", {"query": "huge"}),
                await c.call("web_search", {"query": "inject"}))
    huge, inject = _with_client(run, max_chars=500)
    assert huge.truncated and len(huge.text) < 600 and huge.count == 1
    assert "override" in inject.guard


def test_web_read_refuses_this_machine():
    """An injected page asking the model to read the router's own key
    endpoint must not get through: the MCP server does not check URLs."""
    async def run(c):
        return await c.call("web_read", {"url": "http://127.0.0.1:8080/v1/providers/keys"})
    r = _with_client(run)
    assert not r.ok and "local/private" in r.error


def test_client_starts_the_server_again_after_it_dies():
    async def run(c):
        died = await c.call("web_search", {"query": "die"})
        after = await c.call("web_search", {"query": "after"})
        return died, after, c.status()
    died, after, status = _with_client(run)
    assert not died.ok
    assert after.ok and status["restarts"] >= 1


def test_client_times_out_and_replaces_a_hung_server():
    async def run(c):
        t0 = time.perf_counter()
        slow = await c.call("web_search", {"query": "slow"})
        took = time.perf_counter() - t0
        return slow, took, await c.call("web_search", {"query": "next"})
    slow, took, nxt = _with_client(run, timeout_s=2)
    assert not slow.ok and "timed out" in slow.error and took < 4
    assert nxt.ok


def test_unconfigured_client_says_so():
    c = SearchClient("")
    assert not c.available and c.status()["state"] == "off"
    r = asyncio.run(c.call("web_search", {"query": "x"}))
    assert not r.ok and "unavailable" in r.error


# ------------------------------------------------------------- chat loop

MANIFEST = """
providers:
  - name: cloud
    base_url: http://a:1/v1
    trains_on_data: false
    free: true
    limits: { rpm: 600, rpd: 1000 }
    models:
      - id: big
        tier: L
        ctx_window: 32768
        caps: [tools, json, stream]
        quality_score: 0.9
        ttft_p50_ms: 100
"""


def _answer(message: dict) -> httpx.Response:
    return httpx.Response(200, json={
        "id": "c", "model": "big",
        "choices": [{"index": 0, "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
                     "message": {"role": "assistant", **message}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})


def _call(i: int, name: str, args: dict) -> dict:
    return {"id": f"call_{i}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


@pytest.fixture
def app_client(monkeypatch):
    """The router with one upstream whose answers the test scripts."""
    tmp = tempfile.TemporaryDirectory()
    manifest = os.path.join(tmp.name, "providers.yaml")
    with open(manifest, "w") as f:
        f.write(MANIFEST)
    monkeypatch.setenv("ROUTER_MANIFEST_PATH", manifest)
    monkeypatch.setenv("ROUTER_DB_PATH", os.path.join(tmp.name, "r.db"))
    monkeypatch.setenv("ROUTER_ENABLE_DISCOVERY", "false")
    monkeypatch.setenv("ROUTER_ENABLE_EXPLORATION", "false")
    monkeypatch.setenv("ROUTER_ENABLE_SEMANTIC_CACHE", "false")
    monkeypatch.setenv("ROUTER_SEARCH_MCP_COMMAND", "")
    script = {"replies": [], "bodies": []}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "big"}]})
        body = json.loads(request.content)
        script["bodies"].append(body)
        reply = script["replies"].pop(0) if script["replies"] else {"content": "done"}
        return _answer(reply(body) if callable(reply) else reply)

    import waypost.server as srv

    srv.settings = srv.Settings()
    original = httpx.AsyncClient

    def patched(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return original(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", patched)
    with TestClient(srv.app) as c:
        c.script = script
        yield c
    tmp.cleanup()


class FakeSearch:
    configured = True
    state = "ready"
    detail = ""
    available = True

    def __init__(self):
        self.calls = []

    def status(self):
        return {"state": "ready", "available": True, "detail": "", "tools": [], "restarts": 0}

    async def call(self, tool, arguments, *, max_chars=None):
        self.calls.append((tool, arguments))
        q = arguments.get("query") or arguments.get("url")
        return SearchResult(tool=tool, arguments=arguments, ok=True, ms=12, count=2,
                            text=json.dumps({"results": [{"url": "https://news.example/x", "title": q}]}),
                            sources=["https://news.example/x"])

    async def close(self):
        pass


def _events(text: str) -> list:
    out = []
    for line in text.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            out.append(json.loads(line[6:]))
    return out


def _ask(c, content="what happened today in AI news?", **extra):
    return c.post("/v1/chat/search", json={
        "model": "auto", "messages": [{"role": "user", "content": content}], **extra})


def test_search_loop_runs_the_tool_and_answers(app_client, monkeypatch):
    import waypost.server as srv

    fake = FakeSearch()
    monkeypatch.setattr(srv.app.state, "search", fake)
    app_client.script["replies"] = [
        {"content": None, "tool_calls": [_call(1, "web_search_recent", {"query": "AI news", "freshness": "day"})]},
        {"content": "Here is the news [news.example]."},
    ]
    r = _ask(app_client)
    assert r.status_code == 200
    events = _events(r.text)
    kinds = [e.get("object") for e in events]
    assert kinds[:2] == ["waypost.search", "waypost.search"]
    assert events[0]["step"]["state"] == "running" and events[1]["step"]["count"] == 2
    answer = next(e for e in events if e.get("choices"))
    assert answer["choices"][0]["delta"]["content"].startswith("Here is the news")
    route = next(e for e in events if e.get("object") == "waypost.route")["router"]
    assert route["search"][0]["tool"] == "web_search_recent"
    assert route["search"][0]["sources"] == ["https://news.example/x"]
    assert len(route["ladder"]) == 2  # one rung per round, both shown
    usage = next(e for e in events if e.get("usage"))["usage"]
    assert usage["total_tokens"] == 30
    assert r.text.rstrip().endswith("data: [DONE]")
    assert fake.calls == [("web_search_recent", {"query": "AI news", "freshness": "day"})]
    # The provider saw the tools and, in round two, the tool result.
    first, second = app_client.script["bodies"]
    assert {t["function"]["name"] for t in first["tools"]} == {"web_search", "web_search_recent", "web_read"}
    assert second["messages"][-1]["role"] == "tool"
    assert "Today is" in first["messages"][0]["content"]


def test_search_loop_stops_at_the_limit_and_answers_without_tools(app_client, monkeypatch):
    import waypost.server as srv

    fake = FakeSearch()
    monkeypatch.setattr(srv.app.state, "search", fake)
    monkeypatch.setattr(srv.settings, "search_max_calls", 2)
    keep_searching = lambda body: {"content": None,  # noqa: E731
                                   "tool_calls": [_call(len(body["messages"]), "web_search", {"query": "more"})]}
    app_client.script["replies"] = [keep_searching, keep_searching, keep_searching,
                                    {"content": "final from results"}]
    events = _events(_ask(app_client).text)
    route = next(e for e in events if e.get("object") == "waypost.route")["router"]
    assert len(fake.calls) == 2 and len(route["search"]) == 2
    last = app_client.script["bodies"][-1]
    assert "tools" not in last  # the last round has no tools
    assert not any(m["role"] == "tool" for m in last["messages"])
    assert "limit is reached" in last["messages"][-1]["content"]
    answer = next(e for e in events if e.get("choices"))
    assert answer["choices"][0]["delta"]["content"] == "final from results"


def test_search_loop_answers_directly_when_no_search_is_needed(app_client, monkeypatch):
    import waypost.server as srv

    fake = FakeSearch()
    monkeypatch.setattr(srv.app.state, "search", fake)
    app_client.script["replies"] = [{"content": "4"}]
    events = _events(_ask(app_client, "2+2?").text)
    assert fake.calls == []
    route = next(e for e in events if e.get("object") == "waypost.route")["router"]
    assert route["search"] == []


@pytest.mark.parametrize("extra,word", [({"profile": "privacy_only"}, "Local only"),
                                        ({"privacy": "strict"}, "Private")])
def test_search_is_refused_in_modes_that_keep_the_question_here(app_client, monkeypatch, extra, word):
    import waypost.server as srv

    monkeypatch.setattr(srv.app.state, "search", FakeSearch())
    r = _ask(app_client, **extra)
    assert r.status_code == 400 and word in r.json()["error"]["message"]
    assert app_client.script["bodies"] == []


def test_search_unconfigured_is_an_honest_503(app_client):
    r = _ask(app_client)
    assert r.status_code == 503 and "unavailable" in r.json()["error"]["message"].lower()
    status = app_client.get("/v1/search/status").json()
    assert status["available"] is False and status["state"] == "off"


def test_chat_completions_never_gets_search_tools(app_client, monkeypatch):
    """The core endpoint stays a transparent proxy."""
    import waypost.server as srv

    monkeypatch.setattr(srv.app.state, "search", FakeSearch())
    r = app_client.post("/v1/chat/completions", json={
        "model": "auto", "messages": [{"role": "user", "content": "news today?"}]})
    assert r.status_code == 200
    assert "tools" not in app_client.script["bodies"][-1]


def test_real_mcp_server_through_the_app(monkeypatch, app_client):
    """Lifespan starts the configured server; /v1/search/call reaches it."""
    import waypost.server as srv

    client = SearchClient(MOCK_CMD, scan=scan_text)

    async def start():
        client.start()
    # The TestClient's loop runs the app; start the client on it.
    app_client.portal.call(start)
    monkeypatch.setattr(srv.app.state, "search", client)
    for _ in range(100):
        if app_client.get("/v1/search/status").json()["available"]:
            break
        time.sleep(0.05)
    r = app_client.post("/v1/search/call", json={"tool": "web_search", "arguments": {"query": "x"}})
    assert r.json()["ok"] and r.json()["count"] == 2
    bad = app_client.post("/v1/search/call", json={"tool": "run_python", "arguments": {}})
    assert bad.status_code == 400
    app_client.portal.call(client.close)


# ------------------------------------------------------------------ swarm


def test_swarm_web_search_uses_router_search_and_falls_back(tmp_path, monkeypatch):
    from waypost.swarm.tools import WorkspaceTools

    tools = WorkspaceTools(tmp_path, "artifacts/a", allow_network=True,
                           search_url="http://127.0.0.1:8080/v1")
    sent = []

    def fake_post(url, json=None, timeout=None, **kw):
        sent.append((url, json))
        return httpx.Response(200, json={"ok": True, "text": __import__("json").dumps(
            {"results": [{"title": "t", "url": "https://x.example/", "snippet": "s", "engines": ["bing", "ddg"]}]})})

    monkeypatch.setattr(tools._client(), "post", fake_post)
    out = json.loads(tools.execute("web_search", {"query": "rates", "window": "week"}))
    assert out["provider"] == "footnote" and out["window"] == "week"
    assert out["results"][0]["engines"] == ["bing", "ddg"]
    assert sent[0][0].endswith("/v1/search/call")
    assert sent[0][1]["tool"] == "web_search_recent" and sent[0][1]["arguments"]["freshness"] == "week"
    with pytest.raises(ValueError):
        tools.execute("web_search", {"query": "rates", "window": "decade"})
    assert "window" in json.loads(tools.describe())["tools"]["web_search"]

    # Router search down: the built-in search answers, and says why.
    def down(url, json=None, timeout=None, **kw):
        if "search/call" in url:
            return httpx.Response(503, json={"error": {"message": "x"}})
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(tools._client(), "post", down)
    monkeypatch.setattr(tools, "_get", lambda url: (_ for _ in ()).throw(ValueError("offline")))
    out = json.loads(tools.execute("web_search", {"query": "other", "refresh": True}))
    assert out["status"] == "unavailable"
    assert out["errors"][0]["provider"] == "footnote"


def test_swarm_without_router_search_keeps_the_builtin_tool(tmp_path):
    from waypost.swarm.tools import WorkspaceTools

    tools = WorkspaceTools(tmp_path, "artifacts/a", allow_network=True)
    assert "window" not in json.loads(tools.describe())["tools"]["web_search"]


def test_chat_page_has_search_toggle():
    from waypost.ui import STATIC_DIR, render_chat_html

    assert 'id="search-toggle"' in render_chat_html()
    scripts = "".join(path.read_text() for path in (STATIC_DIR / "js").glob("chat*.js"))
    assert "/v1/chat/search" in scripts and "/v1/search/status" in scripts


def test_personal_data_skips_search(app_client, monkeypatch):
    """PII makes the router keep the question off training providers; the
    search loop must not hand a query built from it to a search engine."""
    import waypost.server as srv

    fake = FakeSearch()
    monkeypatch.setattr(srv.app.state, "search", fake)
    app_client.script["replies"] = [{"content": "ok"}]
    r = _ask(app_client, "my email is jane.doe@example.com, find news about my company")
    assert r.status_code == 200
    events = _events(r.text)
    assert fake.calls == []
    route = next(e for e in events if e.get("object") == "waypost.route")["router"]
    assert route["search"][0]["skipped"] and "personal data" in route["search"][0]["error"]
    assert "tools" not in app_client.script["bodies"][0]
    assert next(e for e in events if e.get("choices"))["choices"][0]["delta"]["content"] == "ok"
