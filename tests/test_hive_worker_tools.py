"""Tests for Hive worker tool-calling loop (web_search, read_file, write_file)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from waypost.swarm.hive import worker


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self) -> dict[str, Any]:
        return self._payload


def test_call_waypost_chat_executes_tool_call_and_returns_final(monkeypatch: Any, tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    responses = [
        _FakeResponse(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "write_file",
                                        "arguments": json.dumps({"path": "note.txt", "content": "verified"}),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        ),
        _FakeResponse(
            200,
            {"choices": [{"message": {"role": "assistant", "content": "Saved note. @critic check it"}}]},
        ),
    ]

    def _fake_post(url: str, json: dict[str, Any], headers: dict[str, str], timeout: float) -> _FakeResponse:
        _ = (url, headers, timeout)
        calls.append(json)
        return responses.pop(0)

    monkeypatch.setattr(worker.httpx, "post", _fake_post)
    logs: list[str] = []
    reply = worker.call_waypost_chat(
        base_url="http://127.0.0.1:8080/v1",
        model="auto",
        system="sys",
        user="usr",
        session_id="hive-test",
        worktree=tmp_path,
        on_tool=lambda tool, arguments: logs.append(f"tool {tool}({arguments})"),
    )
    assert "Saved note" in reply
    assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "verified"
    assert any("write_file" in line for line in logs)
    assert len(calls) == 2
    assert calls[0]["tools"]
    assert calls[1]["messages"][-1]["role"] == "tool"
