"""What the server keeps in memory.

The embedding model (~0.5-1 GB) was loaded twice, and the cross-encoder
(several GB) was loaded by the first cacheable request even when there was
nothing to compare. These tests pin both, and the structures that used to
grow with every request.
"""
import sqlite3
import threading
import time

import numpy as np
import pytest

from waypost import classify, embeddings, rerank
from waypost.cache import ExactCache, SemanticCache
from waypost.metrics import LATENCY_BUCKETS_MS, Metrics

from test_server import client  # noqa: F401 - fixture

CACHEABLE = {
    "model": "auto",
    "temperature": 0,
    "messages": [{"role": "user", "content": "вопрос без кандидатов"}],
}


class FakeStaticModel:
    dim = 4

    def encode(self, texts):
        return np.full((len(texts), self.dim), 2.0, dtype=np.float32)


@pytest.fixture
def static_loads(monkeypatch):
    """Count real loads of the static model, without loading one."""
    loads = []

    def load(name):
        time.sleep(0.02)  # widen the window for a racing second load
        loads.append(name)
        return FakeStaticModel()

    monkeypatch.setattr(embeddings, "_load_static_model", load)
    monkeypatch.setattr(embeddings, "_static_models", {})
    classify._static_encoder.cache_clear()
    classify.routing_encoder.cache_clear()
    yield loads
    classify._static_encoder.cache_clear()
    classify.routing_encoder.cache_clear()


@pytest.fixture
def reranker_loads(monkeypatch):
    loads = []

    def load(name, **_):
        time.sleep(0.02)
        loads.append(name)
        return rerank.LexicalReranker()

    monkeypatch.setattr(rerank, "load_reranker", load)
    return loads


def test_classifier_and_embedding_service_share_one_model(static_loads):
    service = embeddings.EmbeddingService()
    routing, _ = classify.routing_encoder(True)

    assert len(static_loads) == 1
    # Routing keeps the raw model output, the service normalizes: the stored
    # routing vectors and the trained head depend on that difference.
    assert routing.encode(["x"])[0].tolist() == [2.0] * 4
    assert service.encode_one("x").tolist() == [0.5] * 4


def test_static_model_loads_once_under_concurrency(static_loads):
    threads = [
        threading.Thread(target=embeddings.shared_static_model, args=("m",))
        for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert static_loads == ["m"]


def test_mapped_model_matches_the_regular_loader():
    model2vec = pytest.importorskip("model2vec")
    mapped = embeddings._mapped_static_model(embeddings.DEFAULT_MODEL)
    if mapped is None:
        pytest.skip("model is not in the local cache")
    regular = model2vec.StaticModel.from_pretrained(embeddings.DEFAULT_MODEL)
    texts = ["hello world", "Привет, напиши сортировку", "", "a", "漢字 🙂", "слово word " * 3000]
    np.testing.assert_array_equal(mapped.encode(texts), regular.encode(texts))


def test_reranker_backend_loads_once_under_concurrency(reranker_loads):
    shared = rerank.Reranker("m")
    threads = [threading.Thread(target=shared.score, args=("a", "b")) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert reranker_loads == ["m"]


@pytest.mark.parametrize("enabled", ["true", "false"])
def test_request_without_candidates_does_not_load_the_reranker(
    monkeypatch, request, reranker_loads, enabled
):
    monkeypatch.setenv("ROUTER_ENABLE_SEMANTIC_RERANK", enabled)
    http = request.getfixturevalue("client")
    assert http.post("/v1/chat/completions", json=CACHEABLE).status_code == 200
    assert reranker_loads == []


def test_semantic_cache_keeps_its_verifier(monkeypatch, request, reranker_loads):
    """Lazy must not mean absent: without the verifier the cache serves
    false hits."""
    monkeypatch.setenv("ROUTER_ENABLE_SEMANTIC_RERANK", "true")
    http = request.getfixturevalue("client")
    semantic = http.app.state.semantic
    assert semantic.reranker is not None
    vec = np.array([1.0, 0.0])
    semantic.put("один два", vec, "ns", {"a": 1})
    assert semantic.lookup("три четыре", vec, "ns") is None  # verifier refused
    assert len(reranker_loads) == 1


def test_histogram_memory_does_not_grow_with_observations():
    m = Metrics()
    for i in range(5000):
        m.observe("lat", float(i), provider="p")
    (hist,) = m._hist.values()
    assert len(hist.buckets) == len(LATENCY_BUCKETS_MS)
    text = m.render()
    assert 'lat_bucket{le="50",provider="p"} 51' in text
    assert 'lat_bucket{le="1000",provider="p"} 1001' in text
    assert 'lat_bucket{le="+Inf",provider="p"} 5000' in text
    assert 'lat_count{provider="p"} 5000' in text
    assert 'lat_sum{provider="p"} 1.24975e+07' in text


def test_semantic_cache_purges_expired_entries(tmp_path):
    db = tmp_path / "c.db"
    sc = SemanticCache(enabled=True, db_path=db, ttl_s=3600)
    vec = np.array([1.0, 0.0])
    sc.put("old", vec, "ns", {"a": 1})
    sc.put("new", vec, "ns", {"a": 2})
    sc._items[0]["created_at"] -= 7200
    with sqlite3.connect(db) as c:
        c.execute("UPDATE semantic_cache SET created_at = created_at - 7200 WHERE query='old'")

    assert sc.purge() == 1
    assert [i["query"] for i in sc._items] == ["new"]
    assert [i["query"] for i in SemanticCache(enabled=True, db_path=db)._items] == ["new"]


def test_exact_cache_purges_expired_entries(tmp_path):
    cache = ExactCache(tmp_path / "c.db", ttl_s=3600)
    cache.put("old", {"a": 1})
    cache.put("new", {"a": 2})
    with sqlite3.connect(cache.db_path) as c:
        c.execute("UPDATE cache SET created_at = created_at - 7200 WHERE key='old'")
    assert cache.purge() == 1
    assert cache.get("new") == {"a": 2}


def test_reranker_runs_one_inference_at_a_time(monkeypatch):
    """Lookups run in worker threads; the tokenizer and the GPU backend
    under the model are not safe to enter twice."""
    active, peak = [], []

    class Backend(rerank.LexicalReranker):
        def score(self, query, candidate):
            active.append(1)
            peak.append(len(active))
            time.sleep(0.005)
            active.pop()
            return 1.0

    monkeypatch.setattr(rerank, "load_reranker", lambda name: Backend())
    shared = rerank.Reranker("m")
    calls = [lambda: shared.score("a", "b"), lambda: shared.rank("a", ["b", "c"], 2)] * 4
    threads = [threading.Thread(target=c) for c in calls]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert max(peak) == 1
