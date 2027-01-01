"""Providers the user paused from the Providers page.

A paused provider keeps its key and its models, but none of them may take
traffic until it is resumed: Offering.usable reads this set, so routing,
probing and the counts on the pages all agree.

The set survives restarts in a small JSON file next to the other state.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

log = logging.getLogger(__name__)

# Offerings name some providers differently from the Providers page.
# The set stores Providers-page ids; this maps an offering's provider name
# onto the row that owns it. "ollama" as an offering is the daemon on this
# machine, which has no row: the "Ollama Cloud" row (id "ollama") owns the
# "ollama-cloud" offerings, so pausing it must leave local models alone.
OFFERING_TO_PAGE = {
    "google": "gemini",
    "azure": "github",
    "ollama-cloud": "ollama",
    "ollama": "",
}

_lock = threading.Lock()
_path = Path("var/paused_providers.json")
_paused: set[str] | None = None


def page_id(provider: str) -> str:
    """The Providers-page row an offering's provider belongs to ("" if none)."""
    p = provider.strip().lower()
    return OFFERING_TO_PAGE.get(p, p)


def configure(path: Path) -> None:
    """Point at another file (tests) and forget the cached set."""
    global _path, _paused
    with _lock:
        _path = Path(path)
        _paused = None


def _load() -> set[str]:
    global _paused
    if _paused is None:
        try:
            data = json.loads(_path.read_text())
            _paused = {p.strip().lower() for p in data if isinstance(p, str)}
        except FileNotFoundError:
            _paused = set()
        except (OSError, ValueError) as exc:
            log.warning("could not read %s: %s", _path, exc)
            _paused = set()
    return _paused


def all_paused() -> set[str]:
    with _lock:
        return set(_load())


def is_paused_id(prov_id: str) -> bool:
    """Is this Providers-page row paused?"""
    paused = _paused if _paused is not None else all_paused()
    return bool(paused) and prov_id.strip().lower() in paused


def is_paused(provider: str) -> bool:
    """Is the row owning this offering provider paused?"""
    paused = _paused if _paused is not None else all_paused()
    if not paused:
        return False
    pid = page_id(provider)
    return bool(pid) and pid in paused


def set_paused(provider: str, paused: bool) -> None:
    """provider is a Providers-page id."""
    global _paused
    with _lock:
        current = set(_load())
        p = provider.strip().lower()
        if paused:
            current.add(p)
        else:
            current.discard(p)
        _path.parent.mkdir(parents=True, exist_ok=True)
        tmp = _path.with_suffix(".tmp")
        tmp.write_text(json.dumps(sorted(current)))
        tmp.replace(_path)
        _paused = current
