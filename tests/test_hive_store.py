"""Tests for HiveStore, board rendering, and mention parsing."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from waypost.swarm.hive.store import (
    HiveStore,
    extract_mentions,
    normalize_recipients,
)


def test_store_lifecycle_and_render(tmp_path: Path) -> None:
    store = HiveStore(tmp_path)
    assert not store.exists()
    with pytest.raises(RuntimeError):
        store.load_state()

    state = {
        "goal": "Debate caching strategy",
        "base": "abc1234567890",
        "relay": True,
        "fixed_roster": False,
        "max_hops": 12,
        "max_messages": 30,
        "hops_since_coord": 1,
        "msg_count": 2,
        "available_ops": ["alpha", "beta", "gamma"],
        "roster": {
            "alpha": {"role": "architect", "status": "working", "queued": ["M2"]},
        },
    }
    with store.locked():
        store.save_state(state)
        e1 = store.append_entry(state, "coordinator", ["alpha"], "Start debate", kind="brief")
        e2 = store.append_entry(state, "alpha", ["beta"], "Check @beta", kind="post", auto=True)

    assert store.exists()
    assert e1["id"] == "M1"
    assert e2["id"] == "M2"
    assert e2["auto"] is True
    assert len(store.load_entries()) == 2

    md = store.board_md.read_text(encoding="utf-8")
    assert "Debate caching strategy" in md
    assert "`@alpha`" in md
    assert "`@beta`" in md
    assert "`@gamma`" in md
    assert "### M1" in md
    assert "### M2" in md
    assert "auto" in md


def test_running_pid_detects_self_and_cleans_stale(tmp_path: Path) -> None:
    store = HiveStore(tmp_path)
    store.dir.mkdir(parents=True, exist_ok=True)
    assert store.running_pid() is None

    store.pid_path.write_text(str(os.getpid()), encoding="utf-8")
    assert store.running_pid() == os.getpid()

    store.pid_path.write_text("99999999", encoding="utf-8")
    assert store.running_pid() is None
    assert not store.pid_path.exists()


def test_normalize_recipients() -> None:
    assert normalize_recipients(None) == ["coordinator"]
    assert normalize_recipients("@alpha, beta, @alpha") == ["alpha", "beta"]
    assert normalize_recipients(["@a,b", "c", ""]) == ["a", "b", "c"]
    assert normalize_recipients(["   "]) == ["coordinator"]


def test_extract_mentions_filters_known_and_ignores_emails() -> None:
    known = {"alpha", "beta_2", "senior-1"}
    text = "Ping @alpha and (@beta_2), skip user@alpha.com and @unknown, cc @all @coordinator @senior-1"
    assert extract_mentions(text, known) == ["alpha", "beta_2", "all", "coordinator", "senior-1"]
