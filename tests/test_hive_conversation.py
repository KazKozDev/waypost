"""A Hive run must not go quiet: failed models, spent tool rounds, follow-ups,
the final answer and attached files. Each test repeats a failure of a live run."""
from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Any

import pytest

from waypost.swarm.hive import attachments, bus, ui_bridge, worker
from waypost.swarm.hive.bus import bus_tick, close_discussion, post_message
from waypost.swarm.hive.store import HiveStore
from waypost.swarm.hive.ui_bridge import hive_create_ui_run, hive_message, hive_status
from waypost.swarm.hive.worker import WorkerPool, call_waypost_chat

from test_hive_bus import FakeBackend, FakeQuota

QUOTA = FakeQuota({})
PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"0" * 32).decode()


class Reply:
    def __init__(self, status: int = 200, text: str = "", calls: list[dict] | None = None) -> None:
        self.status_code = status
        message = {"role": "assistant", "content": text, **({"tool_calls": calls} if calls else {})}
        self._body = {"choices": [{"message": message}]}
        self.text = text

    def json(self) -> dict:
        return self._body


def tool(name: str, **args: Any) -> dict:
    return {"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


@pytest.fixture
def router(monkeypatch):
    """Stands in for the router: `answer(body)` decides, `bodies` records."""
    class Router:
        bodies: list[dict] = []
        answer = staticmethod(lambda body: Reply(text="ok"))

    fake = Router()
    fake.bodies = []

    def post(url, json, headers, timeout):
        fake.bodies.append(json)
        return fake.answer(json)

    monkeypatch.setattr(worker.httpx, "post", post)
    monkeypatch.setattr(worker, "fetch_distinct_models", lambda *_a, **_k: ["p/one", "p/two", "p/three"])
    monkeypatch.setattr(ui_bridge, "fetch_distinct_models", lambda *_a, **_k: ["p/one", "p/two"])
    return fake


@pytest.fixture
def run(tmp_path, router):
    directory = tmp_path / "run"
    hive_create_ui_run(directory, "новости Испании 26 декабря", start_bus=False)
    return directory


def chat(tmp_path: Path, **extra: Any) -> str:
    return call_waypost_chat(base_url="http://x/v1", model="p/one", system="s", user="u",
                             session_id="t", worktree=tmp_path, **extra)


def wait_idle(pool: WorkerPool, *names: str) -> None:
    deadline = time.time() + 5
    while any(pool.state(n) == "working" for n in names) and time.time() < deadline:
        time.sleep(0.01)


# ------------------------------------------------------------------ models


def test_a_rate_limited_model_is_replaced_and_the_change_is_visible(run, router):
    router.answer = lambda body: (Reply(502, "429: temporarily rate-limited") if body["model"] == "p/one"
                                  else Reply(text="Вот ответ. @critic проверь"))
    store = HiveStore(run)
    pool = WorkerPool(store, base_url="http://x/v1")
    bus_tick(store, pool, quota_provider=QUOTA)
    wait_idle(pool, "architect", "critic")
    bus_tick(store, pool, quota_provider=QUOTA)

    assert any(e["from"] == "architect" for e in store.load_entries())
    assert store.load_state()["roster"]["architect"]["model"] == "p/three"  # p/two is the critic's
    assert "p/one" in store.log_path.read_text() and "p/three" in store.log_path.read_text()


def test_an_agent_that_cannot_answer_is_reported_on_the_board(run, router):
    router.answer = lambda body: Reply(502, "429 everywhere")
    store = HiveStore(run)
    pool = WorkerPool(store, base_url="http://x/v1")
    bus_tick(store, pool, quota_provider=QUOTA)
    wait_idle(pool, "architect", "critic")
    tick = bus_tick(store, pool, quota_provider=QUOTA)

    notes = [e["text"] for e in store.load_entries() if e["from"] == "system"]
    assert any("@architect" in n and "429" in n for n in notes)
    assert any("@architect" in e for e in tick["events"])
    assert store.load_state()["roster"]["architect"]["status"] == "blocked"
    # The failure is temporary: the next message may wake the agent again.
    assert pool.state("architect") == "idle"


def test_two_agents_failing_at_once_get_different_models(run, router, monkeypatch):
    def slowly(*_a, **_k):
        time.sleep(0.05)  # both are choosing at this moment
        return ["p/one", "p/two", "p/three", "p/four"]

    monkeypatch.setattr(worker, "fetch_distinct_models", slowly)
    router.answer = lambda body: (Reply(502, "429") if body["model"] in ("p/one", "p/two") else Reply(text="ok"))
    store = HiveStore(run)
    pool = WorkerPool(store, base_url="http://x/v1")
    bus_tick(store, pool, quota_provider=QUOTA)
    wait_idle(pool, "architect", "critic")
    assert {pool.model("architect"), pool.model("critic")} == {"p/three", "p/four"}


def test_the_number_of_replacements_is_limited(tmp_path, router):
    router.answer = lambda body: Reply(502, "down")
    with pytest.raises(RuntimeError, match="down"):
        chat(tmp_path, fallbacks=lambda tried: [f"p/{i}" for i in range(2, 20)])
    assert [b["model"] for b in router.bodies] == ["p/one", "p/2", "p/3", "p/4", "auto"]


def test_an_agent_left_on_auto_still_has_replacements(tmp_path, router):
    router.answer = lambda body: Reply(422, "no") if body["model"] == "auto" else Reply(text="ok")
    assert call_waypost_chat(base_url="http://x/v1", model="auto", system="s", user="u", session_id="t",
                             worktree=tmp_path, fallbacks=lambda tried: ["p/two"]) == "ok"


def test_strict_privacy_never_falls_back_to_a_pinned_model(tmp_path, router):
    router.answer = lambda body: Reply(502, "down") if body["model"] != "auto" else Reply(text="ok")
    assert chat(tmp_path, privacy="strict", fallbacks=lambda tried: ["p/two"]) == "ok"
    assert [b["model"] for b in router.bodies] == ["p/one", "auto"]


# ------------------------------------------------------------------- tools


def test_spent_tool_rounds_end_in_an_answer_from_what_was_found(tmp_path, router):
    (tmp_path / "a.txt").write_text("факт 42")
    router.answer = lambda body: (Reply(calls=[tool("read_file", path="a.txt")]) if "tools" in body
                                  else Reply(text="В файле факт 42"))
    assert chat(tmp_path, max_tool_rounds=2) == "В файле факт 42"
    last = router.bodies[-1]
    assert all(m["role"] != "tool" and not m.get("tool_calls") for m in last["messages"])
    assert "42" in json.dumps(last["messages"], ensure_ascii=False)


def test_a_model_change_keeps_what_the_tools_found(tmp_path, router):
    (tmp_path / "a.txt").write_text("факт 42")

    def answer(body):
        if body["model"] == "p/one":
            return Reply(502, "429") if len(body["messages"]) > 2 else Reply(calls=[tool("read_file", path="a.txt")])
        return Reply(text="готово")

    router.answer = answer
    assert chat(tmp_path, fallbacks=lambda tried: ["p/two"]) == "готово"
    assert "42" in json.dumps(router.bodies[-1]["messages"], ensure_ascii=False)


def test_absolute_paths_inside_the_worktree_are_understood(tmp_path, router):
    (tmp_path / "a.txt").write_text("факт 42")
    router.answer = lambda body: (Reply(text="done") if len(body["messages"]) > 2
                                  else Reply(calls=[tool("read_file", path=str(tmp_path / "a.txt"))]))
    chat(tmp_path)
    assert "42" in router.bodies[-1]["messages"][-1]["content"]


def test_an_agent_knows_the_date_the_goal_and_who_can_be_called(run, router):
    store = HiveStore(run)
    pool = WorkerPool(store, base_url="http://x/v1")
    bus_tick(store, pool, quota_provider=QUOTA)
    wait_idle(pool, "architect", "critic")
    prompt = json.dumps(router.bodies[0]["messages"], ensure_ascii=False)
    assert time.strftime("%Y-%m-%d") in prompt
    assert "новости Испании 26 декабря" in prompt
    assert "@researcher" in prompt and "verify facts" in prompt


def test_the_board_says_which_tools_stand_behind_a_message(run, router):
    router.answer = lambda body: (Reply(text="нашёл @critic") if len(body["messages"]) > 2
                                  else Reply(calls=[tool("list_files")]))
    store = HiveStore(run)
    pool = WorkerPool(store, base_url="http://x/v1")
    bus_tick(store, pool, quota_provider=QUOTA)
    wait_idle(pool, "architect", "critic")
    bus_tick(store, pool, quota_provider=QUOTA)
    posts = [b for b in hive_status("r", run, full_board=True)["board"] if b["kind"] == "post"]
    assert posts and all(p["tools"] == ["list_files"] for p in posts)


# --------------------------------------------------------------------- bus


def _started(run: Path) -> tuple[HiveStore, FakeBackend]:
    store, be = HiveStore(run), FakeBackend()
    bus_tick(store, be, quota_provider=QUOTA)
    return store, be


def test_a_mentioned_specialist_joins_with_their_own_role(run):
    store, be = _started(run)
    be.finish("architect", "@researcher найди источники")
    bus_tick(store, be, quota_provider=QUOTA)
    assert be.state("researcher") == "working"
    assert "verify facts" in store.load_state()["roster"]["researcher"]["role"]


def test_the_same_message_is_not_posted_twice(run):
    store, be = _started(run)
    be.finish("critic", "Риск: цены \\& сроки. @architect")
    bus_tick(store, be, quota_provider=QUOTA)
    be.states["critic"] = "working"
    state = store.load_state()
    state["roster"]["critic"].update(status="working", last_woke_at=time.time() + 1)
    store.save_state(state)
    be.finish("critic", "Риск: цены & сроки. @architect")
    bus_tick(store, be, quota_provider=QUOTA)
    assert sum(e["from"] == "critic" for e in store.load_entries()) == 1


def test_finished_agents_do_not_wake_each_other_for_ever(run):
    store, be = _started(run)
    state = store.load_state()
    store.save_state({**state, "msg_count": 10})
    be.finish("critic", "Согласен [DONE]")
    bus_tick(store, be, quota_provider=QUOTA)
    be.finish("architect", "Готово, спасибо @critic [DONE]")
    before = len(be.sent)
    tick = bus_tick(store, be, quota_provider=QUOTA)
    assert tick["all_done"] and len(be.sent) == before
    assert tick["needs_answer"]  # the user has no answer yet


def test_the_lead_writes_the_final_answer(run):
    store, be = _started(run)
    be.finish("architect", "часть 1 @critic")
    be.finish("critic", "часть 2 @architect")
    bus_tick(store, be, quota_provider=QUOTA)
    be.finish("architect"), be.finish("critic")
    bus_tick(store, be, quota_provider=QUOTA)
    be.sent.clear()
    close_discussion(store, "quiet")
    bus_tick(store, be, quota_provider=QUOTA)
    assert [name for name, _ in be.sent] == ["architect"]
    be.finish("architect", "Итог: три новости")
    tick = bus_tick(store, be, quota_provider=QUOTA)
    assert tick["all_done"] and not tick["unfinished"]
    last = store.load_entries()[-1]
    assert (last["kind"], last["text"]) == ("result", "Итог: три новости")


def test_another_agent_answers_when_the_lead_cannot(run):
    store, be = _started(run)
    be.finish("architect", "a @critic"), be.finish("critic", "b @architect")
    bus_tick(store, be, quota_provider=QUOTA)
    be.finish("architect"), be.finish("critic")
    bus_tick(store, be, quota_provider=QUOTA)
    close_discussion(store, "quiet")
    bus_tick(store, be, quota_provider=QUOTA)
    be.errors["architect"] = "429"
    be.finish("architect")
    bus_tick(store, be, quota_provider=QUOTA)
    assert be.sent[-1][0] == "critic"
    be.finish("critic", "Итог от критика")
    assert bus_tick(store, be, quota_provider=QUOTA)["all_done"]
    assert store.load_entries()[-1]["kind"] == "result"


def test_a_follow_up_wakes_the_agents_and_restarts_a_finished_bus(run, monkeypatch):
    launched: list[HiveStore] = []
    monkeypatch.setattr(ui_bridge, "_launch_hive_bus", lambda store, *_a, **_k: launched.append(store))
    store, be = _started(run)
    be.finish("architect", "x"), be.finish("critic", "y")
    close_discussion(store, "quiet")
    be.sent.clear()
    be.states.clear()
    hive_message(run, "а что в Барселоне?", base_url="http://x/v1")
    assert len(launched) == 1
    bus_tick(store, be, quota_provider=QUOTA)
    assert {name for name, _ in be.sent} == {"architect", "critic"}
    assert store.load_state()["closing"] is None


def test_every_question_brings_its_own_message_budget(run):
    store, be = _started(run)
    be.finish("architect", "x"), be.finish("critic", "y")
    bus_tick(store, be, quota_provider=QUOTA)
    be.finish("architect"), be.finish("critic")
    bus_tick(store, be, quota_provider=QUOTA)
    state = store.load_state()
    store.save_state({**state, "msg_count": state["max_messages"]})
    post_message(store, "coordinator", ["all"], "ещё вопрос", route_later=True)
    bus_tick(store, be, quota_provider=QUOTA)
    be.finish("critic", "новая находка")
    bus_tick(store, be, quota_provider=QUOTA)
    assert any(e["text"] == "новая находка" for e in store.load_entries())


def test_a_message_over_the_limit_is_logged(run):
    store, be = _started(run)
    state = store.load_state()
    store.save_state({**state, "msg_count": state["max_messages"]})
    be.finish("critic", "поздно")
    tick = bus_tick(store, be, quota_provider=QUOTA)
    assert any("@critic" in e and "limit" in e for e in tick["events"])


def test_queued_messages_do_not_hold_up_the_end(run):
    store, be = _started(run)
    be.finish("architect", "a @critic")
    bus_tick(store, be, quota_provider=QUOTA)  # the critic is busy: queued
    assert store.load_state()["roster"]["critic"]["queued"]
    close_discussion(store, "time")
    be.finish("critic")
    bus_tick(store, be, quota_provider=QUOTA)
    be.finish("architect", "Итог")
    assert bus_tick(store, be, quota_provider=QUOTA)["all_done"]


def test_the_bus_does_not_leave_while_a_message_waits(run):
    store, _ = _started(run)
    store.pid_path.write_text("1")
    assert bus._release_if_settled(store)
    post_message(store, "coordinator", ["all"], "ещё вопрос", route_later=True)
    store.pid_path.write_text("1")
    assert not bus._release_if_settled(store)
    assert store.pid_path.exists()


# ------------------------------------------------------------------- files


def _file(name: str, data: bytes) -> dict:
    return {"name": name, "data": base64.b64encode(data).decode()}


def test_attached_files_reach_every_agent_even_one_called_later(tmp_path, router):
    run = tmp_path / "run"
    hive_create_ui_run(run, "разбери", start_bus=False,
                       files=[_file("../отчёт 1.csv", "a,б\n1,2".encode()), {"name": "p.png", "data": PNG}])
    store, be = _started(run)
    be.finish("architect", "@researcher посмотри файл")
    bus_tick(store, be, quota_provider=QUOTA)
    for name in ("architect", "critic", "researcher"):
        tree = Path(store.load_state()["roster"][name]["worktree"])
        assert (tree / "attachments" / "отчёт 1.csv").read_text() == "a,б\n1,2"
        assert (tree / "attachments" / "p.png").exists()
    assert [a["name"] for a in hive_status("r", run)["attachments"]] == ["отчёт 1.csv", "p.png"]


def test_files_sent_later_reach_agents_already_at_work(run, monkeypatch):
    monkeypatch.setattr(ui_bridge, "_launch_hive_bus", lambda *_a, **_k: None)
    store, _ = _started(run)
    hive_message(run, "вот ещё", base_url="http://x/v1", files=[_file("b.txt", b"two")])
    tree = Path(store.load_state()["roster"]["critic"]["worktree"])
    assert (tree / "attachments" / "b.txt").read_text() == "two"
    assert "b.txt" in store.load_entries()[-1]["text"]


@pytest.mark.parametrize("files, why", [
    ([{"name": "a.txt", "data": "***"}], "base64"),
    ([_file("a.zip", b"PK\x03\x04\x00\x00\xff\xfe\x00")], "cannot be read"),
    ([_file("big.txt", b"x" * (attachments.MAX_TEXT_BYTES + 1))], "larger"),
    ([_file(f"{i}.txt", b"x") for i in range(attachments.MAX_FILES + 1)], "at most"),
    ("nonsense", "list"),
])
def test_bad_files_are_refused_with_a_reason(files, why):
    with pytest.raises(ValueError, match=why):
        attachments.decode_files(files)


def test_an_agent_can_look_at_an_image_whatever_its_own_model(tmp_path, router):
    (tmp_path / "p.png").write_bytes(base64.b64decode(PNG))

    def answer(body):
        if isinstance(body["messages"][-1]["content"], list):
            assert body["model"] == "auto" and body["privacy"] == "strict"
            assert body["messages"][-1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
            return Reply(text="На картинке график")
        return (Reply(text="вижу") if len(body["messages"]) > 2
                else Reply(calls=[tool("look_at_image", path="p.png", question="что это?")]))

    router.answer = answer
    assert chat(tmp_path, privacy="strict") == "вижу"
    assert "график" in router.bodies[-1]["messages"][-1]["content"]
