"""Check the HTTP facade end-to-end: OpenAI compatibility, cache, /v1/stats."""
import os
import tempfile

import httpx
import pytest
from fastapi.testclient import TestClient

MANIFEST = """
providers:
  - name: cloud
    base_url: http://a:1/v1
    trains_on_data: true
    free: true
    limits: { rpm: 60, rpd: 100 }
    models:
      - id: big
        tier: L
        ctx_window: 32768
        caps: [tools, json, stream]
        quality_score: 0.9
        ttft_p50_ms: 100
  - name: local
    base_url: http://c:3/v1
    is_local: true
    trains_on_data: false
    free: true
    models:
      - id: qwen
        tier: L
        ctx_window: 32768
        caps: [json, stream]
        quality_score: 0.5
"""


@pytest.fixture
def client(monkeypatch):
    tmp = tempfile.TemporaryDirectory()
    manifest = os.path.join(tmp.name, "providers.yaml")
    with open(manifest, "w") as f:
        f.write(MANIFEST)
    monkeypatch.setenv("ROUTER_MANIFEST_PATH", manifest)
    monkeypatch.setenv("ROUTER_DB_PATH", os.path.join(tmp.name, "r.db"))
    monkeypatch.setenv("ROUTER_ENABLE_DISCOVERY", "false")
    monkeypatch.setenv("ROUTER_ENABLE_EXPLORATION", "false")

    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.url.host}:{request.url.port}")
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "qwen"}]})
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-x",
                "model": "big",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "42"},
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "total_tokens": 12,
                },
            },
        )

    import waypost.server as srv

    srv.settings = srv.Settings()

    original = httpx.AsyncClient

    def patched(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return original(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", patched)

    with TestClient(srv.app) as c:
        c.upstream_calls = calls
        yield c
    tmp.cleanup()


def test_models_endpoint_exposes_data_policy(client):
    data = client.get("/v1/models").json()["data"]
    assert len(data) == 1
    assert data[0]["id"] == "auto"
    assert data[0]["trains_on_data"] is False


def test_path_normalization_handles_whitespace_and_missing_v1(client):
    r = client.post(
        "/v1 /chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "сколько будет 6*7"}],
        },
    )
    assert r.status_code == 200

    r2 = client.post(
        "/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "сколько будет 6*7"}],
        },
    )
    assert r2.status_code == 200

    r3 = client.get("/v1 /models")
    assert r3.status_code == 200

    r4 = client.get("/models")
    assert r4.status_code == 200


def test_chat_completion_is_openai_shaped(client):
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "сколько будет 6*7"}],
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["choices"][0]["message"]["content"] == "42"
    assert body["usage"]["total_tokens"] == 12
    assert body["router"]["provider"] == "cloud"
    assert body["router"]["cache"] == "miss"


def test_responses_endpoint_is_openai_shaped(client):
    r = client.post(
        "/v1/responses",
        json={
            "model": "auto",
            "instructions": "Answer briefly.",
            "input": "сколько будет 6*7",
            "max_output_tokens": 32,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "response"
    assert body["status"] == "completed"
    assert body["output_text"] == "42"
    assert body["output"][0]["type"] == "message"
    assert body["output"][0]["content"][0]["type"] == "output_text"
    assert body["usage"] == {
        "input_tokens": 10,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 2,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 12,
    }
    assert body["router"]["provider"] == "cloud"


def test_responses_path_normalization_and_validation(client):
    ok = client.post("/responses", json={"model": "auto", "input": "hello"})
    assert ok.status_code == 200

    bad = client.post(
        "/v1/responses",
        json={"input": "hello", "tools": [{"type": "web_search"}]},
    )
    assert bad.status_code == 400
    assert bad.json()["error"]["type"] == "invalid_request_error"


def test_responses_function_items_translate_to_chat():
    from waypost.responses import responses_to_chat

    req = responses_to_chat(
        {
            "model": "auto",
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "weather?"}]},
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "weather",
                    "arguments": '{"city":"Paris"}',
                },
                {"type": "function_call_output", "call_id": "call_1", "output": "20C"},
            ],
            "tools": [
                {
                    "type": "function",
                    "name": "weather",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
            "tool_choice": {"type": "function", "name": "weather"},
        }
    )

    assert req.messages[0].content == [{"type": "text", "text": "weather?"}]
    assert req.messages[1].tool_calls[0]["id"] == "call_1"
    assert req.messages[2].role == "tool"
    assert req.messages[2].tool_call_id == "call_1"
    assert req.tools[0]["function"]["name"] == "weather"
    assert req.tool_choice == {"type": "function", "function": {"name": "weather"}}


def test_exact_cache_serves_second_identical_request(client):
    payload = {
        "model": "auto",
        "temperature": 0,
        "messages": [{"role": "user", "content": "стабильный вопрос"}],
    }
    first = client.post("/v1/chat/completions", json=payload).json()
    n_after_first = len(client.upstream_calls)
    second = client.post("/v1/chat/completions", json=payload).json()

    assert first["router"]["cache"] == "miss"
    assert second["router"]["cache"] == "exact"
    assert len(client.upstream_calls) == n_after_first  # upstream untouched


def test_nonzero_temperature_bypasses_cache(client):
    payload = {
        "model": "auto",
        "temperature": 0.7,
        "messages": [{"role": "user", "content": "творческий вопрос"}],
    }
    client.post("/v1/chat/completions", json=payload)
    n = len(client.upstream_calls)
    client.post("/v1/chat/completions", json=payload)
    assert len(client.upstream_calls) == n + 1


def test_privacy_strict_routes_local(client):
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "privacy": "strict",
            "messages": [{"role": "user", "content": "мой паспорт 1234"}],
        },
    ).json()
    assert r["router"]["provider"] == "local"


def test_stats_reports_quota_and_cache(client):
    client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "привет"}]},
    )
    stats = client.get("/v1/stats").json()
    assert "cloud/big" in stats["quota"]
    assert stats["quota"]["cloud/big"]["rpd"] < 100  # quota was charged
    assert stats["last_24h"][0]["attempts"] >= 1


def test_tools_support_and_message_ordering(client):
    from waypost.prefix import order_messages

    # Ensure chronological order is preserved for conversation with tools
    msgs = [
        {"role": "user", "content": "weather in Paris?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "20C"},
    ]
    ordered = order_messages(msgs)
    assert [m["role"] for m in ordered] == ["user", "assistant", "tool"]

    # System/developer messages move to front
    msgs_with_system = [
        {"role": "user", "content": "hi"},
        {"role": "system", "content": "you are helpful"},
    ]
    ordered_sys = order_messages(msgs_with_system)
    assert [m["role"] for m in ordered_sys] == ["system", "user"]

    # Request with tools endpoint check
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": msgs,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "get weather",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
        },
    )
    assert r.status_code == 200


def test_stream_failure_before_first_chunk_returns_json_error(client, monkeypatch):
    import waypost.server as srv
    from waypost.schemas import RouterError

    async def failed_stream(req, profile, plan, meta):
        if False:
            yield b""
        raise RouterError("upstream unavailable", 502, meta)

    monkeypatch.setattr(srv.app.state.executor, "stream", failed_stream)
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "stream": True,
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert r.status_code == 502
    assert r.headers["content-type"].startswith("application/json")
    assert r.json()["error"]["message"] == "upstream unavailable"


def test_stream_preflight_preserves_chunks_and_adds_done(client, monkeypatch):
    import waypost.server as srv

    async def successful_stream(req, profile, plan, meta):
        yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'

    monkeypatch.setattr(srv.app.state.executor, "stream", successful_stream)
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "stream": True,
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert r.status_code == 200
    assert r.text.count('"content":"hi"') == 1
    assert r.text.count("data: [DONE]") == 1


def _stream_with_tail_done(chunks):
    async def stream(req, profile, plan, meta):
        meta.model, meta.provider, meta.billing = "big", "cloud", "free"
        for c in chunks:
            yield c
    return stream


# The last tokens, the usage event and [DONE] arrive in one raw chunk; the
# mark is also split across two chunks in the second case.
_TAIL_CASES = [
    [b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}\n\ndata: [DONE]\n\n'],
    [b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DO', b'NE]\n\n'],
]


@pytest.mark.parametrize("chunks", _TAIL_CASES)
def test_stream_route_event_comes_before_done_when_asked(client, monkeypatch, chunks):
    import waypost.server as srv

    monkeypatch.setattr(srv.app.state.executor, "stream", _stream_with_tail_done(chunks))
    r = client.post(
        "/v1/chat/completions",
        headers={"X-Waypost-Meta": "1"},
        json={"model": "auto", "stream": True,
              "messages": [{"role": "user", "content": "hello"}]},
    )
    body = r.text
    assert body.count('"content":"hi"') == 1
    assert body.count("data: [DONE]") == 1
    assert body.index('"object": "waypost.route"') < body.index("data: [DONE]")
    assert body.rstrip().endswith("data: [DONE]")
    if b"usage" in chunks[0]:
        assert '"usage"' in body.split('"waypost.route"')[0]


@pytest.mark.parametrize("chunks", _TAIL_CASES)
def test_stream_without_meta_header_is_byte_for_byte_upstream(client, monkeypatch, chunks):
    """An OpenAI SDK client never sees the extra event."""
    import waypost.server as srv

    monkeypatch.setattr(srv.app.state.executor, "stream", _stream_with_tail_done(chunks))
    r = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "stream": True,
              "messages": [{"role": "user", "content": "hello"}]},
    )
    assert b"waypost.route" not in r.content
    if chunks is _TAIL_CASES[0]:
        assert r.content == b"".join(chunks)


def test_responses_stream_translates_text_events(client, monkeypatch):
    import waypost.server as srv

    async def successful_stream(req, profile, plan, meta):
        yield b'data: {"id":"chatcmpl-x","model":"big","choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n'
        yield b'data: {"id":"chatcmpl-x","model":"big","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}\n\n'
        yield b"data: [DONE]\n\n"

    monkeypatch.setattr(srv.app.state.executor, "stream", successful_stream)
    r = client.post(
        "/v1/responses",
        json={"model": "auto", "input": "hello", "stream": True},
    )

    assert r.status_code == 200
    assert "event: response.created" in r.text
    assert "event: response.output_text.delta" in r.text
    assert '"delta":"hi"' in r.text
    assert "event: response.completed" in r.text
    assert '"output_text":"hi"' in r.text
    assert '"total_tokens":4' in r.text


def test_responses_stream_translates_function_calls(client, monkeypatch):
    import waypost.server as srv

    async def tool_stream(req, profile, plan, meta):
        yield b'data: {"model":"big","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"weather","arguments":"{\\\"city\\\":"}}]}}]}\n\n'
        yield b'data: {"model":"big","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\\"Paris\\\"}"}}]},"finish_reason":"tool_calls"}]}\n\n'
        yield b"data: [DONE]\n\n"

    monkeypatch.setattr(srv.app.state.executor, "stream", tool_stream)
    r = client.post(
        "/v1/responses",
        json={
            "model": "auto",
            "input": "weather?",
            "stream": True,
            "tools": [
                {
                    "type": "function",
                    "name": "weather",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
        },
    )

    assert r.status_code == 200
    assert "event: response.function_call_arguments.delta" in r.text
    assert "event: response.function_call_arguments.done" in r.text
    assert '"call_id":"call_1"' in r.text
    assert '"arguments":"{\\\"city\\\":\\\"Paris\\\"}"' in r.text


def test_chat_html_endpoints(client):
    for path in ("/", "/chat", "/v1/chat"):
        r = client.get(path)
        assert r.status_code == 200
        assert "text/html" in r.headers["content-type"]
        assert "Waypost — Chat" in r.text
        # Diagnostics are available on the start screen.
        assert 'id="status-count"' in r.text and 'id="pool"' in r.text
        assert 'class="topbar"' in r.text
        assert 'id="mode-menu"' in r.text
    # One dark look, whatever the system setting is.
    css = client.get("/static/css/tokens.css").text
    assert "color-scheme: only dark" in css and "prefers-color-scheme" not in css


def test_models_and_stats_html_rendering(client):
    # Unified Models & Providers HTML
    r_models = client.get("/v1/models", headers={"Accept": "text/html"})
    assert r_models.status_code == 200
    assert "Models &amp; Providers" in r_models.text
    assert 'class="router-head"' in r_models.text

    # Local Providers HTML
    r_local = client.get("/v1/local", headers={"Accept": "text/html"})
    assert r_local.status_code == 200
    assert "Models &amp; Providers" in r_local.text or "Local Providers" in r_local.text
    assert 'class="router-head"' in r_local.text

    # Analytics & Stats HTML
    r_stats = client.get("/v1/stats", headers={"Accept": "text/html"})
    assert r_stats.status_code == 200
    assert (
        "Analytics &amp; Stats" in r_stats.text
    )
    assert 'class="router-head"' in r_stats.text

    # Pricing HTML
    r_pricing = client.get("/v1/pricing", headers={"Accept": "text/html"})
    assert r_pricing.status_code == 200
    assert 'class="router-head"' in r_pricing.text


def test_routing_profile_and_savings_in_server(client):
    # Test request with X-Waypost-Profile header: privacy_only forces routing to local model
    r = client.post(
        "/v1/chat/completions",
        headers={"X-Waypost-Profile": "privacy_only"},
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "секретный код"}],
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert "router" in data
    assert data["router"]["routing_profile"] == "privacy_only"
    assert data["model"] == "local/qwen"
    assert "saved_usd" in data["router"]

    # Test /v1/stats JSON contains savings
    r_stats = client.get("/v1/stats")
    assert r_stats.status_code == 200
    stats_data = r_stats.json()
    assert "savings" in stats_data
    assert "total_saved_usd" in stats_data["savings"]
    assert "total_tokens" in stats_data["savings"]

    # Test /v1/stats HTML contains Savings section
    r_stats_html = client.get("/v1/stats", headers={"Accept": "text/html"})
    assert r_stats_html.status_code == 200
    assert "Cost Savings vs Paid Commercial APIs" in r_stats_html.text


def test_providers_page_and_key_management(client, tmp_path, monkeypatch):
    # This test saves and deletes keys for real. Without redirecting the
    # store it edits the developer's own .env and macOS Keychain — and the
    # delete at the end wipes whatever real GROQ key was there.
    from waypost import keychain, keys

    monkeypatch.setattr(keys, "ENV_FILE", tmp_path / "env")
    monkeypatch.setattr(keychain, "put", lambda *a, **k: True)
    monkeypatch.setattr(keychain, "delete", lambda *a, **k: True)
    monkeypatch.setattr(keychain, "get", lambda *a, **k: None)

    # GET /providers HTML
    r_page = client.get("/providers")
    assert r_page.status_code == 200
    assert "Providers &amp; API Keys" in r_page.text
    assert "GROQ_API_KEY" in r_page.text
    assert "Providers" in r_page.text

    # GET /v1/providers/keys
    r_keys = client.get("/v1/providers/keys")
    assert r_keys.status_code == 200
    data = r_keys.json()
    assert "providers" in data
    assert "summary" in data
    assert any(p["env_var"] == "GROQ_API_KEY" for p in data["providers"])

    # POST /v1/providers/keys
    r_save = client.post(
        "/v1/providers/keys",
        json={
            "provider": "groq",
            "env_var": "GROQ_API_KEY",
            "api_key": "gsk_test123456789",
        },
    )
    assert r_save.status_code == 200
    save_data = r_save.json()
    assert save_data["status"] == "ok"
    assert "gsk_" in save_data["masked_key"]

    # An empty api_key must NOT delete: the UI clears the field after every
    # save, so treating empty as "remove" destroyed keys on a stray click.
    r_empty_save = client.post(
        "/v1/providers/keys",
        json={"provider": "groq", "env_var": "GROQ_API_KEY", "api_key": ""},
    )
    assert r_empty_save.status_code == 400
    assert "GROQ_API_KEY" in (keys.ENV_FILE).read_text()

    # DELETE /v1/providers/keys
    r_del = client.request(
        "DELETE",
        "/v1/providers/keys",
        json={"provider": "groq", "env_var": "GROQ_API_KEY"},
    )
    assert r_del.status_code == 200
    assert r_del.json()["status"] == "ok"

    # POST /v1/active-model
    r_act = client.post(
        "/v1/active-model",
        json={"model": "groq/llama-3.3-70b-versatile", "mode": "cloud"},
    )
    assert r_act.status_code == 200
    assert r_act.json()["status"] == "ok"

    # GET /health
    r_health = client.get("/health")
    assert r_health.status_code == 200
    health_data = r_health.json()
    assert health_data["status"] == "ok"
    assert "last_mode" in health_data
    assert health_data["last_mode"] == "cloud"
    assert health_data["last_model"] == "groq/llama-3.3-70b-versatile"
