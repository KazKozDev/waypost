"""The chat's rating reaches the router, and the interface does not do
irreversible things on a keystroke or move for people who asked it not to."""
from test_server import client  # noqa: F401 - the app with a fake upstream


def test_a_rating_of_a_streamed_answer_still_reaches_the_router(client):
    server = client
    key = server.app.state.registry.all()[0].key
    bandit = server.app.state.bandit
    before = bandit.quality("chat", key, prior=0.5)
    # A streamed answer is not in the session memory: the request id alone
    # finds nothing, the model the chat names is rated instead.
    r = server.post("/v1/feedback", json={"request_id": "req_gone", "offering": key,
                                          "task_class": "chat", "rating": "bad"})
    assert r.status_code == 200 and r.json()["applied_to_offering"] is True
    assert bandit.quality("chat", key, prior=0.5) < before
    # Full weight: one person's thumbs-down outweighs one checker's verdict.
    assert r.json()["learn_class"] == "chat"
    # An unknown model is not an error for the chat: the rating is stored.
    r = server.post("/v1/feedback", json={"request_id": "req_gone2", "offering": "nope/none",
                                          "task_class": "chat", "rating": "good"})
    assert r.status_code == 200 and r.json()["applied_to_offering"] is False


def test_the_chat_offers_a_rating_and_the_swarm_shortcut_stops_nothing():
    from waypost.ui import render_chat_html, render_swarm_html, theme_css
    chat = render_chat_html()
    assert "rateHtml(meta, failed)" in chat and "/v1/feedback" in chat
    swarm = render_swarm_html()
    assert "clearRun" not in swarm
    shortcut = swarm[swarm.index("e.key.toLowerCase()==='k'"):][:120]
    assert "startNew()" in shortcut and "interrupt" not in shortcut
    assert "prefers-reduced-motion: reduce" in theme_css()


def test_a_tool_answer_reads_as_a_sentence_with_its_links():
    import json
    from waypost.swarm.service import tool_view
    from waypost.ui import render_swarm_html
    page = {"query": "llm news now", "status": "ok", "results": [
        {"title": "LLM <strong>News</strong> Today", "url": "https://www.llm-stats.com/ai-news", "snippet": "s" * 900}]}
    view = tool_view("web_search", json.dumps(page))
    assert view["summary"] == "1 result for “llm news now”"
    link = view["links"][0]
    assert link["title"] == "LLM News Today" and link["host"] == "llm-stats.com" and len(link["note"]) < 170
    assert tool_view("run_artifact", json.dumps({"exit_code": 1, "timed_out": False, "output": "boom"})) == {
        "summary": "Failed · exit code 1", "failed": True, "preview": "boom"}
    assert tool_view("list_files", json.dumps({"directory": "a", "entries": ["a/x.py", "a/sub/"]}))["preview"] == "x.py, sub/"
    assert tool_view("read_file", '{"error": "File not found"}')["failed"] is True
    assert tool_view("web_search", "not json")["summary"] == "not json"
    assert "addToolLog(e,agentKey(task))" in render_swarm_html()


def test_the_board_says_why_a_task_stopped():
    from waypost.swarm.service import _end_reason
    from waypost.ui import render_swarm_html
    late = {"status": "partial", "assessment": "time_limit", "found": "x",
            "result": "Not finished (its time ran out while waiting for a model). What was found, unconfirmed:\nx"}
    assert _end_reason(late) == ("Its time limit was reached; "
                                 "part of the answer was found, not confirmed")
    rejected = {"status": "partial", "assessment": "rejected", "result": "a\n\nNot confirmed by verification:\nno data"}
    assert _end_reason(rejected) == "The checker rejected it: no data"
    assert _end_reason({"status": "done", "assessment": "accepted"}) == ""
    page = render_swarm_html()
    assert "'out of steps':'out of time'" in page and "t.why?' title=" in page
