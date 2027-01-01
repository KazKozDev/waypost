"""Regressions found in the 2027-01 audit: the key file, the batch queue,
dropped provider connections and malformed requests."""
import asyncio
import os
import stat

import httpx
import pytest

from waypost import cli, config, keychain, keys
from waypost.batch import BatchQueue, BatchWorker
from waypost.providers.openai_compat import OpenAICompatAdapter, ProviderError, Verdict
from waypost.registry import Offering
from waypost.schemas import ChatRequest

from test_endpoints import client  # noqa: F401 - the app fixture


# ------------------------------------------------------------- key file
@pytest.fixture
def env_file(tmp_path, monkeypatch):
    path = tmp_path / "env"
    monkeypatch.setattr(keys, "ENV_FILE", path)
    monkeypatch.setattr(cli, "ENV_PATH", path)
    monkeypatch.setattr(keychain, "available", lambda: True)
    monkeypatch.setattr(keychain, "put", lambda *a, **k: True)
    monkeypatch.setattr(keychain, "delete", lambda *a, **k: True)
    for name in ("GROQ_API_KEY", "MISTRAL_API_KEY"):
        monkeypatch.setenv(name, "before")
    return path


def test_saving_a_key_keeps_comments_and_every_other_line(env_file):
    env_file.write_text("# note\nMISTRAL_API_KEY=m\nEMPTY=\nGROQ_API_KEY=old\n")
    keys.save_key("GROQ_API_KEY", "new")
    assert env_file.read_text() == "# note\nMISTRAL_API_KEY=m\nEMPTY=\nGROQ_API_KEY=new\n"
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600


def test_an_unreadable_file_is_left_alone(env_file):
    before = b"MISTRAL_API_KEY=m\nNOTE=\xff\n"
    env_file.write_bytes(before)
    with pytest.raises(UnicodeDecodeError):
        keys.save_key("GROQ_API_KEY", "new")
    assert env_file.read_bytes() == before


def test_deleting_a_key_removes_only_its_line(env_file):
    env_file.write_text("# note\nGROQ_API_KEY=g\nMISTRAL_API_KEY=m\n")
    keys.delete_key("GROQ_API_KEY")
    assert env_file.read_text() == "# note\nMISTRAL_API_KEY=m\n"


def test_purge_really_removes_moved_keys_from_the_file(env_file):
    env_file.write_text("# note\nGROQ_API_KEY=g\nOTHER=1\n")
    args = cli.build_parser().parse_args(["keys", "keychain", "--purge"])
    cli.cmd_keys_keychain(args)
    assert env_file.read_text() == "# note\nOTHER=1\n"


def test_env_values_may_be_quoted_or_commented(tmp_path, monkeypatch):
    for name in ("AUDIT_A", "AUDIT_B", "AUDIT_C"):
        monkeypatch.setenv(name, "x")
        monkeypatch.delenv(name)
    path = tmp_path / "e"
    path.write_text('AUDIT_A="quoted"\nAUDIT_B=off        # off | on\nAUDIT_C=a#b$c\n')
    config.load_env(path)
    assert [os.environ[n] for n in ("AUDIT_A", "AUDIT_B", "AUDIT_C")] == ["quoted", "off", "a#b$c"]


@pytest.mark.parametrize("body", [
    {"env_var": "ROUTER_HOST", "api_key": "0.0.0.0"},
    {"env_var": "GROQ_API_KEY", "api_key": "k\nROUTER_HOST=0.0.0.0"},
    {"env_var": None, "api_key": "k"},
])
def test_only_provider_keys_can_be_saved(client, env_file, body):  # noqa: F811
    assert client.post("/v1/providers/keys", json=body).status_code == 400
    assert not env_file.exists()


# ---------------------------------------------------------- batch queue
def _queue(tmp_path, *requests):
    queue = BatchQueue(tmp_path / "b.db")
    return queue, queue.create(list(requests) or [{"custom_id": "x", "body": {}}])["id"]


async def test_items_interrupted_by_a_restart_run_again(tmp_path):
    queue, batch_id = _queue(tmp_path)
    assert queue.claim()

    async def run(body):
        return {"ok": True}

    worker = BatchWorker(BatchQueue(tmp_path / "b.db"), run, idle_s=0.01)
    worker.start()
    for _ in range(200):
        if queue.get(batch_id)["status"] == "completed":
            break
        await asyncio.sleep(0.01)
    await worker.stop()
    assert queue.get(batch_id)["status"] == "completed"


def test_items_sharing_a_custom_id_keep_their_own_answers(tmp_path):
    same = [{"custom_id": "x", "body": {"n": n}} for n in (1, 2)]
    queue, batch_id = _queue(tmp_path, *same)
    for item in queue.claim():
        queue.finish(item, {"n": item.body["n"]})
    assert [o["response"] for o in queue.output(batch_id)] == [{"n": 1}, {"n": 2}]
    assert queue.get(batch_id)["status"] == "completed"


def test_a_late_answer_does_not_undo_a_cancel(tmp_path):
    queue, batch_id = _queue(tmp_path)
    item, = queue.claim()
    queue.cancel(batch_id)
    queue.finish(item, {"ok": True})
    assert queue.get(batch_id)["status"] == "cancelled"


def test_a_finished_batch_cannot_be_cancelled(tmp_path):
    queue, batch_id = _queue(tmp_path)
    queue.finish(queue.claim()[0], {"ok": True})
    assert queue.cancel(batch_id)["status"] == "completed"


# ------------------------------------------------- provider connections
OFFERING = Offering(provider="p", model_id="m", base_url="http://x/v1")
REQUEST = ChatRequest(messages=[{"role": "user", "content": "hi"}])


def _drop(_):
    raise httpx.RemoteProtocolError("server disconnected")


@pytest.mark.parametrize("handler, verdict", [
    (_drop, Verdict.RETRY),
    (lambda _: httpx.Response(200, text="<html>"), Verdict.SWITCH),
])
async def test_a_broken_answer_lets_the_ladder_go_on(handler, verdict):
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        with pytest.raises(ProviderError) as err:
            await OpenAICompatAdapter(http).complete(OFFERING, REQUEST, 5)
    assert err.value.verdict is verdict


async def test_a_dropped_stream_is_a_provider_error():
    async with httpx.AsyncClient(transport=httpx.MockTransport(_drop)) as http:
        with pytest.raises(ProviderError):
            async for _ in OpenAICompatAdapter(http).stream(OFFERING, REQUEST, 5):
                pass


# --------------------------------------------------- malformed requests
@pytest.mark.parametrize("path, body", [
    ("/v1/rerank", {"query": "q", "documents": ["d"], "top_n": "many"}),
    ("/v1/batches", {"input_jsonl": "{broken"}),
    ("/v1/batches", {"requests": ["text"]}),
    ("/v1/batches", {"requests": [{"body": {}}], "completion_window_h": "soon"}),
])
def test_malformed_input_is_a_400(client, path, body):  # noqa: F811
    assert client.post(path, json=body).status_code == 400
