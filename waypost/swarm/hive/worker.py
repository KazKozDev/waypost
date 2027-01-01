"""In-process LLM worker pool for Hive (no Herdr or external terminals)."""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Protocol

import httpx

from .quota import is_quota_error
from .store import HiveStore

MAX_TOOL_ROUNDS = 4

HIVE_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web and return titles, URLs, and snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "freshness": {
                        "type": "string",
                        "enum": ["live", "news", "reference", "stable"],
                        "description": "Cache lifetime hint (default reference)",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch a public http(s) web page or PDF and return readable text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Public http(s) URL"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files inside your isolated git worktree.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative directory path"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 file inside your isolated git worktree.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "offset": {"type": "integer", "description": "Character offset"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a UTF-8 file inside your isolated git worktree.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "content": {"type": "string", "description": "File content"},
                },
                "required": ["path", "content"],
            },
        },
    },
]


class WorkerBackend(Protocol):
    """Minimal backend interface expected by the Hive bus."""

    name: str

    def state(self, name: str) -> str:
        """Return one of: `idle`, `working`, `blocked`, `exited`."""

    def turn(self, name: str) -> int:
        """Return monotonically increasing completed-turn counter."""

    def send(self, name: str, message: str, worktree: Path, model: str = "auto") -> None:
        """Start an asynchronous turn for `name`."""

    def take_reply(self, name: str) -> str:
        """Pop the last captured reply text for `name`, if any."""

    def last_error(self, name: str) -> str | None:
        """Return last turn error text for `name`, if any."""


def write_swarm_doc(
    store: HiveStore,
    state: dict[str, Any],
    agent_name: str,
    role: str,
    brief: str,
    wt: Path,
    available_agents: dict[str, dict[str, Any]] | None = None,
) -> Path:
    """Write `.waypost_out/SWARM.md` with role, roster, and board rules."""
    roster = state.get("roster", {})
    my_model = str(roster.get(agent_name, {}).get("model") or "auto")
    peers = [
        f"- `@{n}` (model: `{info.get('model', 'auto')}`) — {info.get('role', '')}"
        for n, info in roster.items()
        if n != agent_name
    ]
    avail = [
        f"`@{n}`"
        for n in (state.get("available_ops") or [])
        if n not in roster and n != agent_name
    ]
    peers_block = "\n".join(peers) if peers else "- *(see `## Roster` in the shared board)*"
    if avail and not state.get("fixed_roster"):
        peers_block += f"\n- Available free agents (mention `@name` to recruit): {', '.join(avail)}"
        if available_agents and any(
            available_agents.get(n, {}).get("billing") == "quota" for n in state.get("available_ops", [])
        ):
            peers_block += (
                "\n- Quota-billed seniors should be invited only when needed: "
                "the bus substitutes whichever free senior has the most quota left."
            )

    relay_hint = (
        "Direct `@mention` relay is ON: mentioning `@teammate` (or `@all`) in your reply "
        "immediately wakes those teammates in parallel. Debate directly when you need facts, "
        "reviews, interface agreements, or want to challenge claims."
        if state.get("relay")
        else "Coordinator-gated mode (`--no-relay`): post updates for `@coordinator` to relay."
    )
    post_file = wt / ".waypost_out" / "post.md"
    swarm_doc = f"""# Hive Assignment — @{agent_name} ({role.strip()})

## Overall Goal
{state['goal']}

## Your Role & Assignment
- **Name:** `@{agent_name}`
- **Pinned LLM:** `{my_model}`
- **Role:** {role.strip()}
- **Working directory (your isolated git worktree):** `{wt}`
- **Shared board (read first):** `{store.board_md}`

## Teammates
{peers_block}

{brief.strip()}

## Rules for Debate & Critique (MANDATORY)
- You are an independent model (`{my_model}`). **Do NOT simply agree with teammates.**
- Read teammates' latest messages on `{store.board_md}` and **explicitly critique them**: point out concrete flaws, edge cases, missing evidence, risks, or stronger alternatives.
- Always address at least one teammate directly using `@teammate` so the debate stays alive.
- {relay_hint}
- Option A: write your board message (include `@teammate` mentions and `[DONE]` only after debate rounds converge) to `{post_file}`.
- Option B: end your final answer with your board message — the Hive bus automatically captures it and routes any `@mentions`.
- Keep edits strictly inside `{wt}`.
"""
    out_dir = wt / ".waypost_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    swarm_file = out_dir / "SWARM.md"
    swarm_file.write_text(swarm_doc, encoding="utf-8")
    return swarm_file


def _safe_resolve(worktree: Path, rel_path: str) -> Path:
    root = worktree.resolve()
    target = (root / rel_path).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"path escapes worktree: {rel_path}") from exc
    return target


def _apply_file_ops(worktree: Path, content: str) -> list[str]:
    """Optional structured file edits inside the worker's reply JSON block."""
    applied: list[str] = []
    if not content.strip().startswith("{"):
        return applied
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return applied
    if not isinstance(payload, dict):
        return applied
    for item in payload.get("writes") or []:
        if not isinstance(item, dict) or "path" not in item or "content" not in item:
            continue
        target = _safe_resolve(worktree, str(item["path"]))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(item["content"]), encoding="utf-8")
        applied.append(str(item["path"]))
    return applied


def call_waypost_chat(
    *,
    base_url: str,
    model: str,
    system: str,
    user: str,
    session_id: str,
    timeout: float = 180.0,
    max_tokens: int = 2048,
    privacy: str = "default",
    worktree: Path | None = None,
    allow_network: bool = True,
    max_tool_rounds: int = MAX_TOOL_ROUNDS,
    log_fn: Callable[[str], None] | None = None,
) -> str:
    """Send a chat-completion turn to Waypost with optional tool-calling loop."""
    api_key = os.getenv("WAYPOST_API_KEY", "unused")
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "X-Session-Id": session_id,
    }
    normalized_privacy = "strict" if privacy == "strict" else "default"
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    workspace_tools = None
    if worktree is not None:
        from ..tools import WorkspaceTools

        workspace_tools = WorkspaceTools(
            root=worktree,
            output_prefix=".",
            allow_python=False,
            allow_network=allow_network,
            read_only=False,
            search_url=base_url.rstrip("/"),
        )
    tool_schemas = [
        s for s in HIVE_TOOL_SCHEMAS
        if allow_network or s["function"]["name"] not in ("web_search", "fetch_url")
    ]
    use_tools = workspace_tools is not None

    for _round in range(max(1, max_tool_rounds) + 1):
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.4,
            "no_cache": True,
            "latency_class": "batch",
            "privacy": normalized_privacy,
        }
        if use_tools:
            body["tools"] = tool_schemas
        resp = httpx.post(url, json=body, headers=headers, timeout=timeout)
        if resp.status_code == 400 and use_tools and "tool" in resp.text.lower():
            use_tools = False
            continue
        if resp.status_code == 429:
            raise RuntimeError(f"quota exhausted (HTTP 429): {resp.text[:300]}")
        if resp.status_code >= 400:
            raise RuntimeError(f"Waypost router error HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("Waypost router returned no choices")
        msg = choices[0].get("message") or {}
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls or not use_tools or workspace_tools is None:
            return str(msg.get("content") or "").strip()

        messages.append(msg)
        for tc in tool_calls:
            fn = tc.get("function") or {}
            tname = str(fn.get("name") or "")
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except (ValueError, TypeError):
                args = {}
            if log_fn:
                log_fn(f"tool {tname}({json.dumps(args, ensure_ascii=False)[:140]})")
            try:
                result = workspace_tools.execute(tname, args, timeout=min(30.0, timeout))
            except Exception as exc:  # noqa: BLE001
                result = json.dumps({"error": str(exc)}, ensure_ascii=False)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": str(tc.get("id") or f"call_{tname}"),
                    "content": str(result)[:12000],
                }
            )
    return ""


class WorkerPool:
    """Thread-based in-process worker pool driving Waypost LLM agents."""

    name = "waypost-inproc"

    def __init__(
        self,
        store: HiveStore,
        *,
        base_url: str = "http://127.0.0.1:8080/v1",
        request_timeout: float = 180.0,
        max_tokens: int = 2048,
        runner: Callable[[str, str, Path, str, str], str] | None = None,
    ) -> None:
        self.store = store
        self.base_url = base_url
        self.request_timeout = request_timeout
        self.max_tokens = max_tokens
        self._runner = runner
        self._lock = threading.Lock()
        self._status: dict[str, str] = {}
        self._turns: dict[str, int] = {}
        self._replies: dict[str, str] = {}
        self._errors: dict[str, str | None] = {}
        self._threads: dict[str, threading.Thread] = {}

    def state(self, name: str) -> str:
        with self._lock:
            return self._status.get(name, "idle")

    def turn(self, name: str) -> int:
        with self._lock:
            return self._turns.get(name, 0)

    def take_reply(self, name: str) -> str:
        with self._lock:
            return self._replies.pop(name, "")

    def last_error(self, name: str) -> str | None:
        with self._lock:
            return self._errors.get(name)

    def quota_exhausted(self, name: str) -> bool:
        return is_quota_error(self.last_error(name))

    def send(self, name: str, message: str, worktree: Path, model: str = "auto") -> None:
        """Spawn a background thread to run one agent turn."""
        with self._lock:
            if self._status.get(name) == "working":
                return
            self._status[name] = "working"
            self._errors[name] = None

        thread = threading.Thread(
            target=self._run_one,
            args=(name, message, worktree, model),
            name=f"hive-{name}",
            daemon=True,
        )
        with self._lock:
            self._threads[name] = thread
        thread.start()

    def _run_one(self, name: str, message: str, worktree: Path, model: str) -> None:
        board_text = ""
        if self.store.board_md.exists():
            board_text = self.store.board_md.read_text(encoding="utf-8", errors="replace")[-12000:]
        swarm_doc_path = worktree / ".waypost_out" / "SWARM.md"
        swarm_text = (
            swarm_doc_path.read_text(encoding="utf-8", errors="replace")
            if swarm_doc_path.exists()
            else ""
        )
        try:
            if self._runner is not None:
                reply = self._runner(name, message, worktree, model, board_text)
            else:
                system = (
                    f"You are Hive agent @{name} running on your own pinned LLM ({model}) "
                    "in a live multi-model debate on a shared board.\n"
                    "RULES:\n"
                    "1. Critique teammates' latest board posts directly: find flaws, edge cases, "
                    "weak assumptions, or better alternatives.\n"
                    "2. Always address at least one peer with @name so the discussion continues.\n"
                    "3. Use tools (`web_search`, `fetch_url`, `list_files`, `read_file`, `write_file`) "
                    "whenever you need to verify facts or edit files in your worktree.\n"
                    "4. Stay concise, concrete, and evidence-driven. Only include [DONE] when "
                    "the debate has genuinely converged after critique rounds."
                )
                user = f"{message}\n\n--- SWARM.md ---\n{swarm_text}\n\n--- board.md ---\n{board_text}"

                def _log_tool(detail: str) -> None:
                    self.store.dir.mkdir(parents=True, exist_ok=True)
                    ts = time.strftime("%H:%M:%S")
                    with self.store.log_path.open("a", encoding="utf-8") as fh:
                        fh.write(f"[{ts}] @{name}: {detail}\n")

                # The run's own setting, so every way of starting an agent obeys it.
                privacy = self.store.load_state().get("privacy", "default")
                reply = call_waypost_chat(
                    base_url=self.base_url,
                    model=model,
                    system=system,
                    user=user,
                    session_id=f"hive-{name}",
                    timeout=self.request_timeout,
                    max_tokens=self.max_tokens,
                    privacy=privacy,
                    worktree=worktree,
                    # A search query or a fetched address leaves the machine too.
                    allow_network=privacy != "strict",
                    log_fn=_log_tool,
                )
            _apply_file_ops(worktree, reply)
            post_file = worktree / ".waypost_out" / "post.md"
            if not post_file.exists() and reply.strip():
                with self._lock:
                    self._replies[name] = reply.strip()
            with self._lock:
                self._turns[name] = self._turns.get(name, 0) + 1
                self._status[name] = "idle"
        except Exception as exc:  # noqa: BLE001
            err = str(exc)
            with self._lock:
                self._errors[name] = err
                self._turns[name] = self._turns.get(name, 0) + 1
                self._status[name] = "idle" if is_quota_error(err) else "blocked"

    def join_all(self, timeout: float = 5.0) -> None:
        """Wait briefly for active worker threads to finish."""
        with self._lock:
            threads = list(self._threads.values())
        for thread in threads:
            thread.join(timeout=timeout)
