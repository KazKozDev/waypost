"""Web search for the chat and the swarm, through an MCP server.

The router itself stays a transparent proxy: /v1/chat/completions never
calls a tool. Search lives one level up — the chat's search loop and the
swarm's web_search — and both reach the MCP server through this one client.

One long-lived server process, not one per call: footnote-mcp takes a
second to start, a search takes about one. When the process dies the next
call finds the session broken and a new process is started for the call
after it; nothing here retries a search on its own.

Only three of the server's tools are offered to models. Every definition is
prompt tokens on every round, and small models pick worse from a long list.
"""
from __future__ import annotations

import asyncio
import json
import logging
import shlex
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

log = logging.getLogger("waypost.search")

SEARCH_TOOLS = ("web_search", "web_search_recent", "web_read")

# Used when the server's own listing is not available yet. Kept short: the
# server's descriptions run long and are written for a human reading a
# catalogue, not for a model choosing on every round.
_FALLBACK_SPECS = {
    "web_search": (
        "Search the web. Returns titles, URLs, snippets and which engines found each result.",
        {"query": {"type": "string"}, "num": {"type": "integer", "description": "max results, default 6"}},
        ["query"],
    ),
    "web_search_recent": (
        "Search the web for recent pages only: news, releases, prices, anything dated.",
        {"query": {"type": "string"},
         "freshness": {"type": "string", "enum": ["day", "week", "month", "year"]},
         "num": {"type": "integer", "description": "max results, default 6"}},
        ["query"],
    ),
    "web_read": (
        "Read one web page as text. Use it on a result URL when the snippet is not enough.",
        {"url": {"type": "string"}},
        ["url"],
    ),
}


def tool_specs() -> list[dict[str, Any]]:
    """The search tools as OpenAI function definitions."""
    return [
        {"type": "function", "function": {
            "name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}
        for name, (desc, props, req) in _FALLBACK_SPECS.items()
    ]


@dataclass
class SearchResult:
    tool: str
    arguments: dict[str, Any]
    ok: bool
    text: str = ""
    ms: int = 0
    count: int = 0
    sources: list[str] = field(default_factory=list)
    error: str = ""
    truncated: bool = False
    guard: list[str] = field(default_factory=list)

    def step(self) -> dict[str, Any]:
        """What the route strip shows for this call."""
        what = self.arguments.get("query") or self.arguments.get("url") or ""
        return {"tool": self.tool, "query": str(what)[:200], "ok": self.ok, "ms": self.ms,
                "count": self.count, "sources": self.sources[:5], "error": self.error,
                "guard": self.guard}


def _summarize(tool: str, arguments: dict, text: str) -> tuple[int, list[str]]:
    """Result count and source URLs, read from the server's JSON."""
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        data = None
    if tool == "web_read":
        url = (data or {}).get("url") if isinstance(data, dict) else None
        return 1, [str(url or arguments.get("url", ""))]
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list):
        return 0, []
    urls = [str(r.get("url")) for r in results if isinstance(r, dict) and r.get("url")]
    return len(results), urls


def check_public_url(url: str) -> None:
    """web_read must not become a way into this machine: a page that says
    "now read http://127.0.0.1:8080/v1/providers/keys" is exactly what an
    injected search result would ask for. The MCP server does not check."""
    from .swarm.tools import _public_host

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("only public http(s) URLs can be read")
    _public_host(parsed.hostname)


class SearchClient:
    """One MCP stdio session, kept open, shared by every caller."""

    def __init__(self, command: str, *, timeout_s: float = 15.0, max_chars: int = 8000,
                 startup_timeout_s: float = 30.0, scan=None):
        self.command = command.strip()
        self.timeout_s = timeout_s
        self.max_chars = max_chars
        self.startup_timeout_s = startup_timeout_s
        # guard.scan_text, injected so tests and the server share one rule.
        self._scan = scan
        self._session = None
        self._ready = asyncio.Event()
        self._broken = asyncio.Event()
        self._stop = asyncio.Event()
        self._runner: asyncio.Task | None = None
        self._children: set[asyncio.Task] = set()
        self._was_ready = False
        self.state = "off" if not self.command else "starting"
        self.detail = "" if self.command else "search is not configured (ROUTER_SEARCH_MCP_COMMAND)"
        self.tools: list[str] = []
        self.restarts = 0

    # ------------------------------------------------------------ lifecycle
    @property
    def configured(self) -> bool:
        return bool(self.command)

    @property
    def available(self) -> bool:
        return self.state == "ready"

    def status(self) -> dict[str, Any]:
        return {"state": self.state, "available": self.available, "detail": self.detail,
                "tools": [t for t in SEARCH_TOOLS if t in self.tools] if self.tools else [],
                "restarts": self.restarts}

    def start(self) -> None:
        if self.configured and self._runner is None:
            self._runner = asyncio.create_task(self._run(), name="waypost-search-mcp")

    async def close(self) -> None:
        self._stop.set()
        self._broken.set()
        tasks = [t for t in [self._runner, *self._children] if t is not None]
        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=5)
            for t in pending:
                t.cancel()
        self._runner = None

    async def _run(self) -> None:
        """Keep one live session; start a new one each time it breaks.

        Each session lives in its own task (the MCP client's context
        managers must be entered and left in one task — anyio cancel
        scopes). A broken one is left to close in the background: closing
        a hung server takes seconds, and the next search should not wait
        for it."""
        backoff = 1.0
        while not self._stop.is_set():
            broken = asyncio.Event()
            self._broken = broken
            self._was_ready = False
            self.state = "starting"
            child = asyncio.create_task(self._hold(broken), name="waypost-search-session")
            self._children.add(child)
            child.add_done_callback(self._children.discard)
            await broken.wait()
            if self._stop.is_set():
                break
            self.restarts += 1
            # A server that worked and then died starts again at once; one
            # that cannot start backs off.
            delay = 0.0 if self._was_ready else backoff
            backoff = 1.0 if self._was_ready else min(backoff * 2, 60.0)
            if delay:
                try:
                    await asyncio.wait_for(self._stop.wait(), delay)
                except asyncio.TimeoutError:
                    pass
        self.state, self.detail = "off", "search was stopped"

    async def _hold(self, broken: asyncio.Event) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        argv = shlex.split(self.command)
        try:
            params = StdioServerParameters(command=argv[0], args=argv[1:])
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await asyncio.wait_for(session.initialize(), self.startup_timeout_s)
                    listed = await asyncio.wait_for(session.list_tools(), self.startup_timeout_s)
                    tools = [t.name for t in listed.tools]
                    if not any(t in tools for t in SEARCH_TOOLS):
                        raise RuntimeError("the MCP server has none of " + ", ".join(SEARCH_TOOLS))
                    if broken.is_set():
                        return
                    self.tools = tools
                    self._session = session
                    self._was_ready = True
                    self.state, self.detail = "ready", ""
                    self._ready.set()
                    log.info("search: MCP server ready (%d tools)", len(tools))
                    await broken.wait()
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # noqa: BLE001 - anyio wraps errors in groups
            if self._broken is broken and not self._stop.is_set():
                self.state, self.detail = "failed", _reason(exc)
                log.warning("search: MCP server failed: %s", self.detail)
        finally:
            if self._broken is broken:
                if self._session is not None:
                    self._session = None
                    self._ready.clear()
                if self.state == "ready":
                    self.state, self.detail = "restarting", "the search server stopped; starting it again"
            broken.set()

    def _mark_broken(self, session, broken: asyncio.Event) -> None:
        # Stop lending the session now: closing the old process can take
        # seconds, and a call that borrowed it meanwhile would hang too.
        # Only the session the failing call used — a newer one is healthy.
        if self._session is session and session is not None:
            self._session = None
            self._ready.clear()
            self.state, self.detail = "restarting", "the search server stopped; starting it again"
        broken.set()

    # ----------------------------------------------------------------- calls
    async def call(self, tool: str, arguments: dict[str, Any], *,
                   max_chars: int | None = None) -> SearchResult:
        t0 = time.perf_counter()
        limit = self.max_chars if max_chars is None else max_chars
        args = dict(arguments or {})
        res = SearchResult(tool=tool, arguments=args, ok=False)

        def done(error: str = "") -> SearchResult:
            res.ms = int((time.perf_counter() - t0) * 1000)
            res.error = error
            return res

        if tool not in SEARCH_TOOLS:
            return done(f"unknown tool {tool}")
        if tool == "web_read":
            try:
                check_public_url(str(args.get("url", "")))
            except ValueError as exc:
                return done(str(exc))
        if tool != "web_read":
            args.setdefault("num", 6)
            if not str(args.get("query", "")).strip():
                return done("empty query")
        if self._session is None and self._runner is not None and not self._stop.is_set():
            # Starting, or starting again after a crash: worth a short wait,
            # a fresh process is up in about a second.
            try:
                await asyncio.wait_for(self._ready.wait(), self.timeout_s)
            except asyncio.TimeoutError:
                pass
        if self._session is None:
            return done("search is unavailable: " + (self.detail or self.state))
        session, broken = self._session, self._broken
        try:
            out = await asyncio.wait_for(session.call_tool(tool, args), self.timeout_s)
        except asyncio.TimeoutError:
            # A hung server answers nothing after this one either; replace it.
            self._mark_broken(session, broken)
            return done(f"timed out after {self.timeout_s:g} s")
        except Exception as exc:  # noqa: BLE001 - a dead process, a closed pipe
            # The session is unusable; the runner starts a new process.
            self._mark_broken(session, broken)
            return done("search server error: " + _reason(exc))
        text = "".join(getattr(c, "text", "") or "" for c in (out.content or []))
        # The field is isError in mcp 1.x and is_error in later releases.
        if getattr(out, "is_error", None) or getattr(out, "isError", None):
            return done(text[:300] or "the tool returned an error")
        res.count, res.sources = _summarize(tool, args, text)
        if len(text) > limit:
            text = text[:limit] + f"\n…[cut at {limit} characters]"
            res.truncated = True
        if self._scan is not None:
            try:
                res.guard = sorted({f.kind for f in self._scan(text)})
            except Exception:  # noqa: BLE001 - a scanner bug must not lose the result
                res.guard = []
        res.text = text
        res.ok = True
        return done()


def _reason(exc: BaseException) -> str:
    """The first real error inside an anyio exception group."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    text = str(exc) or type(exc).__name__
    return text.splitlines()[0][:240]
