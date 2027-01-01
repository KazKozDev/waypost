"""Atomic state, shared board (JSONL + Markdown), and @mention parsing for Hive."""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Iterator

DEFAULT_MAX_HOPS = 12
DEFAULT_MAX_MESSAGES = 30
DEFAULT_MAX_MINUTES = 15.0
DEFAULT_IDLE_STOP_S = 30.0
DEFAULT_WAIT_TIMEOUT_S = 300.0
DEFAULT_WAIT_POLL_S = 2.0
CLOSING_MINUTES = 10.0
WAKE_GRACE_S = 10.0
OUT_STATUSES = ("exited", "spent")

EXIT_OK = 0
EXIT_ERR = 2
EXIT_DONE = 10
EXIT_STOP = 11
EXIT_RUNNING = 13

MENTION_RE = re.compile(r"(?:^|[\s(\[«\"',;:])@([A-Za-z0-9][A-Za-z0-9_-]{0,31})\b")
DONE_TAG_RE = re.compile(r"\[DONE\]", re.I)


class HiveStore:
    """Atomic storage for Hive state, board, and bus logs in <repo>/.waypost/swarm/."""

    def __init__(self, root: Path, *, state_subdir: str = ".waypost/swarm") -> None:
        """Initialize storage paths for the given repository root.

        Args:
            root: Path to the main repository or run directory.
            state_subdir: Relative directory holding swarm artifacts.
        """
        self.root = Path(root).resolve()
        self.meta_dir = self.root / ".waypost"
        self.dir = self.root / state_subdir
        self.state_path = self.dir / "state.json"
        self.board_jsonl = self.dir / "board.jsonl"
        self.board_md = self.dir / "board.md"
        self.lock_path = self.dir / "board.lock"
        self.result_patch = self.dir / "result.patch"
        self.pid_path = self.dir / "run.pid"
        self.log_path = self.dir / "run.log"
        self.status_path = self.dir / "run.status.json"

    @contextlib.contextmanager
    def locked(self) -> Iterator[None]:
        """Acquire an exclusive file lock for board and state mutations."""
        self.dir.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def exists(self) -> bool:
        """Return True if a Hive run is initialized in this store."""
        return self.state_path.exists()

    def load_state(self) -> dict[str, Any]:
        """Load state.json or raise RuntimeError if not initialized."""
        if not self.state_path.exists():
            raise RuntimeError(
                f"hive is not initialized ({self.state_path}). Run `waypost-swarm hive init --goal ...`"
            )
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def save_state(self, state: dict[str, Any]) -> None:
        """Atomically persist state.json."""
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.state_path)

    def load_entries(self) -> list[dict[str, Any]]:
        """Read all valid entries from board.jsonl."""
        if not self.board_jsonl.exists():
            return []
        entries: list[dict[str, Any]] = []
        for line in self.board_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return entries

    def append_entry(
        self,
        state: dict[str, Any],
        sender: str,
        recipients: list[str],
        text: str,
        kind: str = "post",
        auto: bool = False,
        tools: list[str] | None = None,
    ) -> dict[str, Any]:
        """Append an entry (M1, M2, ...) to board.jsonl and re-render board.md."""
        self.dir.mkdir(parents=True, exist_ok=True)
        entries = self.load_entries()
        mid = f"M{len(entries) + 1}"
        entry: dict[str, Any] = {
            "id": mid,
            "ts": round(time.time(), 1),
            "from": sender,
            "to": recipients,
            "kind": kind,
            "hop": state.get("hops_since_coord", 0),
            "auto": auto,
            "text": text.strip(),
            **({"tools": tools} if tools else {}),
        }
        with self.board_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        entries.append(entry)
        self.render_board(state, entries)
        return entry

    def render_board(
        self,
        state: dict[str, Any],
        entries: list[dict[str, Any]] | None = None,
    ) -> None:
        """Render the human-readable board.md atomically."""
        self.dir.mkdir(parents=True, exist_ok=True)
        rows = self.load_entries() if entries is None else entries
        relay_str = (
            f"on (hops {state.get('hops_since_coord', 0)}/{state.get('max_hops', DEFAULT_MAX_HOPS)})"
            if state.get("relay")
            else "off (coordinator-gated)"
        )
        recruit_str = (
            "off (--fixed-roster)"
            if state.get("fixed_roster")
            else "on (any free @agent)"
        )
        lines = [
            "# Hive Swarm Board",
            "",
            f"- **Goal:** {state.get('goal', '')}",
            f"- **Base:** `{str(state.get('base', ''))[:10]}`",
            f"- **Relay:** {relay_str} · **Self-recruit:** {recruit_str}",
            f"- **Messages:** {state.get('msg_count', 0)}/{state.get('max_messages', DEFAULT_MAX_MESSAGES)}",
            "",
            "## Roster",
            "",
            "| Agent | Model | Role | Status | Queued |",
            "|---|---|---|---|---|",
        ]
        roster = state.get("roster", {})
        if roster:
            for name, info in roster.items():
                queued = ", ".join(info.get("queued", [])) or "—"
                model = str(info.get("model") or "auto")
                lines.append(
                    f"| `@{name}` | `{model}` | {info.get('role', '')} | {info.get('status', 'idle')} | {queued} |"
                )
        else:
            lines.append("| *(empty)* | — | — | — | — |")
        avail = state.get("available_ops") or []
        spare = [f"`@{n}`" for n in avail if n not in roster]
        if spare and not state.get("fixed_roster"):
            lines.extend(["", f"Available agents (mention `@name` to recruit): {', '.join(spare)}"])
        lines.extend(["", "## Messages", ""])
        if not rows:
            lines.append("*(no messages yet)*")
        for e in rows:
            ts = time.strftime("%H:%M:%S", time.localtime(e.get("ts", 0)))
            to_str = ", ".join(f"@{r}" for r in e.get("to", [])) or "@all"
            auto_tag = " · auto" if e.get("auto") else ""
            lines.append(
                f"### {e['id']} · {ts} · `{e['from']}` → {to_str} [{e.get('kind', 'post')}{auto_tag}]"
            )
            lines.append("")
            lines.append(e.get("text", ""))
            lines.append("")
        tmp = self.board_md.with_suffix(".tmp")
        tmp.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        tmp.replace(self.board_md)

    def running_pid(self) -> int | None:
        """Return the PID of a live background bus process, or None."""
        if not self.pid_path.exists():
            return None
        try:
            pid = int(self.pid_path.read_text(encoding="utf-8").strip())
            os.kill(pid, 0)
            return pid
        except (ValueError, OSError):
            self.pid_path.unlink(missing_ok=True)
            return None


def normalize_recipients(raw: list[str] | str | None) -> list[str]:
    """Normalize recipients: strip `@`, split commas, deduplicate, default to coordinator."""
    if raw is None:
        return ["coordinator"]
    items = [raw] if isinstance(raw, str) else list(raw)
    out: list[str] = []
    for item in items:
        for part in str(item).split(","):
            name = part.strip().lstrip("@")
            if name and name not in out:
                out.append(name)
    return out or ["coordinator"]


def extract_mentions(text: str, known_ops: set[str]) -> list[str]:
    """Extract unique `@mentions` matching known agents, `all`, or `coordinator`."""
    allowed = set(known_ops) | {"all", "coordinator"}
    found: list[str] = []
    for match in MENTION_RE.finditer(text or ""):
        name = match.group(1)
        if name in allowed and name not in found:
            found.append(name)
    return found
