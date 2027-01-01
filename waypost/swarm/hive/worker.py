"""In-process LLM worker pool for Hive (no Herdr or external terminals)."""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Protocol

import httpx

from ...tool_history import flatten_tool_history
from .agent_tools import AgentToolbox
from .briefing import system_prompt, user_prompt
from .quota import fetch_distinct_models, is_quota_error
from .store import HiveStore

MAX_TOOL_ROUNDS = 8

MAX_FALLBACK_MODELS = 3
FALLBACK_POOL = 12
MAX_TOOL_RESULT_CHARS = 12_000
MAX_BOARD_CHARS = 24_000
RETRYABLE_TOOL_ERROR = 400
MAX_LOGGED_ARGUMENTS = 200
OUT_OF_ROUNDS = "The tool budget is used up. Write your message now from what you have found."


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


class _Models:
    """The agent's model, and what replaces it when it cannot answer.

    A pinned model is one provider's free quota: it runs out while dozens of
    others are ready. The router's own choice ("auto") is the last resort."""

    def __init__(self, model: str, fallbacks: Callable[[set[str]], list[str]] | None,
                 on_change: Callable[[str, str, str], None] | None) -> None:
        self.current = model
        self._tried = {model}
        self._fallbacks = fallbacks
        self._left = MAX_FALLBACK_MODELS
        self._on_change = on_change

    def advance(self, why: str) -> bool:
        """Move to the next model; False when none is left."""
        # Asked anew each time: a teammate may have taken one meanwhile.
        others = self._fallbacks(self._tried) if self._fallbacks and self._left > 0 else []
        self._left -= 1
        following = next((m for m in [*others, "auto"] if m not in self._tried), None)
        if following is None:
            return False
        previous, self.current = self.current, following
        self._tried = {*self._tried, self.current}
        if self._on_change:
            self._on_change(previous, self.current, why)
        return True


def _ask(url: str, headers: dict[str, str], body: dict[str, Any], timeout: float) -> dict[str, Any]:
    """One request: the answer's message, or RuntimeError with the reason."""
    try:
        resp = httpx.post(url, json=body, headers=headers, timeout=timeout)
    except httpx.HTTPError as exc:
        raise RuntimeError(f"no answer from the router: {exc or type(exc).__name__}") from exc
    if resp.status_code == RETRYABLE_TOOL_ERROR and "tools" in body and "tool" in resp.text.lower():
        raise _NoTools(resp.text[:300])
    if resp.status_code == 429:
        raise RuntimeError(f"quota exhausted (HTTP 429): {resp.text[:300]}")
    if resp.status_code >= 400:
        raise RuntimeError(f"Waypost router error HTTP {resp.status_code}: {resp.text[:300]}")
    message = ((resp.json().get("choices") or [{}])[0].get("message")) or {}
    if not message.get("tool_calls") and not str(message.get("content") or "").strip():
        raise RuntimeError("the model returned an empty answer")
    return message


class _NoTools(RuntimeError):
    """This model takes no tool definitions."""


def call_waypost_chat(
    *,
    base_url: str,
    model: str,
    system: str,
    user: str,
    session_id: str,
    timeout: float = 180.0,
    max_tokens: int = 4096,
    privacy: str = "default",
    worktree: Path | None = None,
    allow_network: bool = True,
    max_tool_rounds: int = MAX_TOOL_ROUNDS,
    on_tool: Callable[[str, str], None] | None = None,
    fallbacks: Callable[[set[str]], list[str]] | None = None,
    on_model: Callable[[str, str, str], None] | None = None,
) -> str:
    """One agent turn: answer, calling tools on the way.

    Never ends in silence: a model that fails is replaced in the middle of the
    conversation, spent tool rounds end in an answer from what was found, and
    when no model is left the last reason is raised."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {os.getenv('WAYPOST_API_KEY', 'unused')}", "X-Session-Id": session_id}
    private = privacy == "strict"
    toolbox = AgentToolbox(worktree, base_url=base_url, headers=headers, allow_network=allow_network,
                           privacy="strict" if private else "default") if worktree is not None else None
    # Strict privacy: only the router knows which providers are allowed.
    models = _Models(model, None if private else fallbacks, on_model)
    messages: list[dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    rounds, with_tools = 0, toolbox is not None

    while True:
        tools_now = with_tools and rounds < max_tool_rounds
        body = {
            "model": models.current, "max_tokens": max_tokens, "temperature": 0.4, "no_cache": True,
            "latency_class": "batch", "privacy": "strict" if private else "default",
            "messages": messages if tools_now or not rounds else flatten_tool_history(messages, OUT_OF_ROUNDS),
            **({"tools": toolbox.schemas} if tools_now else {}),
        }
        try:
            message = _ask(url, headers, body, timeout)
        except _NoTools:
            with_tools = False
            continue
        except RuntimeError as exc:
            if not models.advance(str(exc)):
                raise
            continue
        calls = message.get("tool_calls") or []
        if not calls or not tools_now:
            text = str(message.get("content") or "").strip()
            if text:
                return text
            if not models.advance("it called a tool instead of answering"):
                raise RuntimeError("no model wrote an answer")
            continue
        rounds += 1
        # Only the standard fields: another provider may refuse the extras.
        messages = [*messages, {"role": "assistant", "content": message.get("content") or "", "tool_calls": calls},
                    *(_run_call(toolbox, call, on_tool) for call in calls)]


def _run_call(
    toolbox: AgentToolbox, call: dict[str, Any], on_tool: Callable[[str, str], None] | None
) -> dict[str, Any]:
    fn = call.get("function") or {}
    name, arguments = str(fn.get("name") or ""), fn.get("arguments") or "{}"
    if on_tool:
        try:
            # Readable in the log: models send Cyrillic as \\u escapes.
            parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
            shown = json.dumps(parsed, ensure_ascii=False)
        except ValueError:
            shown = str(arguments)
        on_tool(name, shown[:MAX_LOGGED_ARGUMENTS])
    return {"role": "tool", "tool_call_id": str(call.get("id") or f"call_{name}"), "name": name,
            "content": toolbox.run(name, arguments)[:MAX_TOOL_RESULT_CHARS]}


class WorkerPool:
    """Thread-based in-process worker pool driving Waypost LLM agents."""

    name = "waypost-inproc"

    def __init__(
        self,
        store: HiveStore,
        *,
        base_url: str = "http://127.0.0.1:8080/v1",
        request_timeout: float = 180.0,
        max_tokens: int = 4096,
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
        self._models: dict[str, str] = {}
        self._reserving = threading.Lock()
        self._tools: dict[str, list[str]] = {}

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

    def model(self, name: str) -> str | None:
        """The model that answered last, when it is not the pinned one."""
        with self._lock:
            return self._models.get(name)

    def take_tools(self, name: str) -> list[str]:
        """Tools the agent used since its last message, for the board."""
        with self._lock:
            return self._tools.pop(name, [])

    def _tool_used(self, name: str, tool: str, arguments: str) -> None:
        with self._lock:
            self._tools[name] = [*self._tools.get(name, []), tool]
        self._log(name, f"tool {tool}({arguments})")

    def _log(self, name: str, detail: str) -> None:
        self.store.dir.mkdir(parents=True, exist_ok=True)
        with self.store.log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"[{time.strftime('%H:%M:%S')}] @{name}: {detail}\n")

    def _reserve_model(self, name: str, tried: set[str]) -> list[str]:
        """A ready model no teammate uses, so the team stays diverse.

        Choosing and reserving are one step: free quotas run out for several
        agents in the same second, and they used to pick the same model."""
        with self._reserving:
            roster = self.store.load_state().get("roster", {})
            with self._lock:
                taken = {self._models.get(n) or str(i.get("model")) for n, i in roster.items() if n != name}
            ready = fetch_distinct_models(self.base_url, count=FALLBACK_POOL)
            chosen = [m for m in ready if m not in taken and m not in tried][:1]
            if chosen:
                with self._lock:
                    self._models[name] = chosen[0]
            return chosen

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

    def _ask_agent(self, name: str, message: str, worktree: Path, model: str) -> str:
        board = ""
        if self.store.board_md.exists():
            board = self.store.board_md.read_text(encoding="utf-8", errors="replace")[-MAX_BOARD_CHARS:]
        if self._runner is not None:
            return self._runner(name, message, worktree, model, board)
        doc = worktree / ".waypost_out" / "SWARM.md"
        assignment = doc.read_text(encoding="utf-8", errors="replace") if doc.exists() else ""
        state = self.store.load_state()
        # The run's own setting, so every way of starting an agent obeys it.
        privacy = state.get("privacy", "default")
        # A search query or a fetched address leaves the machine too.
        allow_network = privacy != "strict"

        def switched(old: str, new: str, why: str) -> None:
            with self._lock:
                self._models[name] = new
            self._log(name, f"{old} could not answer ({why[:160]}); switched to {new}")

        return call_waypost_chat(
            base_url=self.base_url, model=model, system=system_prompt(state, name, allow_network),
            user=user_prompt(state, message, assignment, board, name), session_id=f"hive-{self.store.root.name}-{name}",
            timeout=self.request_timeout, max_tokens=self.max_tokens, privacy=privacy, worktree=worktree,
            allow_network=allow_network, on_tool=lambda tool, arguments: self._tool_used(name, tool, arguments),
            fallbacks=lambda tried: self._reserve_model(name, tried), on_model=switched)

    def _run_one(self, name: str, message: str, worktree: Path, model: str) -> None:
        try:
            reply = self._ask_agent(name, message, worktree, model)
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
                # Idle, not blocked: the bus reports the error, and the next
                # message may find the providers in a better state.
                self._status[name] = "idle"

    def join_all(self, timeout: float = 5.0) -> None:
        """Wait briefly for active worker threads to finish."""
        with self._lock:
            threads = list(self._threads.values())
        for thread in threads:
            thread.join(timeout=timeout)
