"""Which plan each API key is on, remembered across restarts.

Groq publishes its paid plan's list prices in /models; only a chat reply's
rate-limit headers show that a key is on the free plan. The verdict lived
in memory, so after every restart discovery read the list prices and marked
every Groq model paid until a chat call happened to reach Groq — which the
router, preferring free models, was in no hurry to make.

Keys are stored as a short hash, never in the clear.
"""
from __future__ import annotations

import hashlib
import logging
import sqlite3
import time
from pathlib import Path

from .registry import Registry

log = logging.getLogger("waypost.plans")


def key_id(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()[:16]


class PlanStore:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as c:
            c.execute(
                """CREATE TABLE IF NOT EXISTS key_plans (
                provider TEXT, key_id TEXT, free INTEGER, ts REAL,
                PRIMARY KEY (provider, key_id))"""
            )
        # Every reply states the plan; write only when it changes.
        self._known: dict[tuple[str, str], bool] = self._load()

    def _load(self) -> dict[tuple[str, str], bool]:
        with sqlite3.connect(self.db_path) as c:
            rows = c.execute("SELECT provider, key_id, free FROM key_plans").fetchall()
        return {(p, k): bool(f) for p, k, f in rows}

    def record(self, provider: str, api_key: str | None, on_free: bool) -> None:
        if not api_key:
            return
        slot = (provider, key_id(api_key))
        if self._known.get(slot) is on_free:
            return
        self._known[slot] = on_free
        with sqlite3.connect(self.db_path) as c:
            c.execute(
                "INSERT OR REPLACE INTO key_plans VALUES (?,?,?,?)",
                (provider, slot[1], int(on_free), time.time()),
            )

    def restore(self, registry: Registry) -> list[str]:
        """Apply the remembered plans of the keys configured now. One paid
        key makes the provider paid; free needs every key known free — a
        key never seen may pay, and paid beats free."""
        changed: list[str] = []
        seen: set[str] = set()
        for o in registry.all():
            if not o.list_prices or o.provider in seen:
                continue
            seen.add(o.provider)
            plans = [self._known.get((o.provider, key_id(k))) for k in o.api_keys]
            if False in plans:
                changed += registry.apply_plan(o.provider, False)
            elif plans and all(plans):
                changed += registry.apply_plan(o.provider, True)
            else:
                continue
            log.info("plan %s: restored %s", o.provider,
                     "paid" if False in plans else "free")
        return changed
