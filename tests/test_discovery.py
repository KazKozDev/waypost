"""Check the auto-discovery of free models."""
import pytest

from waypost.discovery import _caps, _tier, discover_provider, is_free_openrouter
from waypost.providers.openai_compat import ProviderError, Verdict
from waypost.registry import Offering, Registry
from waypost.schemas import Capability, Tier


def test_manifest_loads_all_providers():
    """The real manifest parses: all providers and models are valid."""
    reg = Registry.from_manifest("config/providers.yaml")
    providers = {o.provider for o in reg.all()}
    assert {
        "local",
        "openrouter",
        "groq",
        "nvidia",
        "mistral",
        "gemini",
    } <= providers
    assert any(o.is_local for o in reg.all())
    assert all(o.ctx_window > 0 for o in reg.all())
    assert all(o.tier in Tier for o in reg.all())


class FakeAdapter:
    def __init__(self, models):
        self.models = models

    async def list_models(self, o, timeout=30.0):
        return self.models


class FailingLocalAdapter:
    async def list_models(self, o, timeout=30.0):
        raise ProviderError(Verdict.RETRY, 408, "connection refused")


def test_is_free_openrouter():
    assert is_free_openrouter({"id": "x:free", "pricing": {"prompt": "0"}})
    assert is_free_openrouter({"id": "y", "pricing": {"prompt": "0"}})
    assert not is_free_openrouter({"id": "z", "pricing": {"prompt": "0.5"}})


def test_caps_from_params():
    m = {
        "supported_parameters": ["tools", "response_format"],
        "architecture": {"modality": "image+text->text"},
    }
    caps = _caps(m)
    assert Capability.TOOLS in caps
    assert Capability.JSON in caps
    assert Capability.VISION in caps
    assert Capability.STREAM in caps


def test_tier_heuristic():
    # Tier S: tiny 'малютка' models (<= 4b)
    assert _tier("x-mini") is Tier.S
    assert _tier("qwen3:4b-instruct") is Tier.S
    assert _tier("llama3.2:3b") is Tier.S
    assert _tier("gemma3:1b-it-qat") is Tier.S
    assert _tier("lfm2.5-thinking:1.2b") is Tier.S
    assert _tier("gemma4:e2b") is Tier.S
    assert _tier("smollm:135m") is Tier.S

    # Tier M: 7B-16B models
    assert _tier("gemma-4-31b") is Tier.M
    assert _tier("qwen2.5:7b") is Tier.M
    assert _tier("deepseek-r1:8b") is Tier.M
    assert _tier("translategemma:12b") is Tier.M

    # Tier L: heavy 20B+ models
    assert _tier("nemotron-3-ultra-550b") is Tier.L
    assert _tier("qwen3.6:27b") is Tier.L
    assert _tier("qwen3.6:35b") is Tier.L
    assert _tier("granite4.1:30b") is Tier.L
    assert _tier("gpt-oss:20b") is Tier.L


@pytest.mark.asyncio
async def test_discover_adds_free_models():
    provider = Offering(
        provider="openrouter", model_id="seed", base_url="http://x/v1", api_key_env="K"
    )
    registry = Registry([provider])
    adapter = FakeAdapter(
        [
            {
                "id": "new/free-model:free",
                "pricing": {"prompt": "0"},
                "context_length": 100000,
                "supported_parameters": ["tools", "response_format"],
                "architecture": {"modality": "text->text"},
                "top_provider": {"max_completion_tokens": 4096},
            },
            {
                "id": "paid/model",
                "pricing": {"prompt": "0.5"},
                "context_length": 100000,
            },
        ]
    )

    r = await discover_provider(adapter, registry, provider)
    assert r["status"] == "ok"
    assert r["added"] == ["openrouter/new/free-model:free"]
    assert registry.get("openrouter/new/free-model:free") is not None
    # the paid model is not added
    assert registry.get("openrouter/paid/model") is None


@pytest.mark.asyncio
async def test_discover_does_not_duplicate():
    provider = Offering(
        provider="openrouter", model_id="seed", base_url="http://x/v1", api_key_env="K"
    )
    registry = Registry([provider])
    adapter = FakeAdapter(
        [
            {
                "id": "m:free",
                "pricing": {"prompt": "0"},
                "context_length": 100000,
                "supported_parameters": [],
                "architecture": {"modality": "text->text"},
            },
        ]
    )
    await discover_provider(adapter, registry, provider)
    r = await discover_provider(adapter, registry, provider)
    assert r["added"] == []  # a repeat run duplicates nothing


@pytest.mark.asyncio
async def test_non_openrouter_reconciles_only():
    provider = Offering(
        provider="groq", model_id="known-model", base_url="http://x/v1", api_key_env="K"
    )
    registry = Registry([provider])
    adapter = FakeAdapter([{"id": "known-model"}, {"id": "other-model"}])
    r = await discover_provider(adapter, registry, provider)
    assert r["status"] == "ok"
    # other-model not added: freeness is not visible in the API
    assert registry.get("groq/other-model") is None


@pytest.mark.asyncio
async def test_discover_local_backend():
    provider = Offering(
        provider="ollama",
        model_id="seed",
        base_url="http://127.0.0.1:11434/v1",
        is_local=True,
    )
    registry = Registry([])
    adapter = FakeAdapter(
        [
            {"id": "qwen3:4b-instruct"},
            {"id": "llama3.2:3b"},
            {"id": "qwen3.6:27b"},
            {"id": "cloud/deepseek-r1:70b"},
            {
                "id": "nomic-embed-text:latest"
            },  # embedding model - should be filtered out
        ]
    )
    r = await discover_provider(adapter, registry, provider)
    assert r["status"] == "ok"
    assert "ollama/qwen3:4b-instruct" in r["added"]
    assert "ollama/llama3.2:3b" in r["added"]
    assert "ollama/qwen3.6:27b" in r["added"]
    assert "ollama/cloud/deepseek-r1:70b" in r["added"]
    assert "ollama/nomic-embed-text:latest" not in r["added"]

    # Verify tiers and local vs cloud distribution
    qwen4b = registry.get("ollama/qwen3:4b-instruct")
    assert qwen4b is not None
    assert qwen4b.tier == Tier.S
    assert qwen4b.is_local is True
    assert qwen4b.trains_on_data is False

    llama3b = registry.get("ollama/llama3.2:3b")
    assert llama3b.tier == Tier.S
    assert llama3b.is_local is True

    qwen27b = registry.get("ollama/qwen3.6:27b")
    assert qwen27b.tier == Tier.L
    assert qwen27b.is_local is True

    # Cloud-prefixed Ollama model must be marked as is_local = False
    cloud_model = registry.get("ollama/cloud/deepseek-r1:70b")
    assert cloud_model is not None
    assert cloud_model.is_local is False
    assert cloud_model.tier == Tier.L


@pytest.mark.asyncio
async def test_local_runtime_is_removed_from_routing_when_health_check_fails():
    local = Offering(
        provider="mlx",
        model_id="qwen",
        base_url="http://127.0.0.1:8081/v1",
        is_local=True,
        runtime_available=True,
    )
    registry = Registry([local])

    result = await discover_provider(FailingLocalAdapter(), registry, local)

    assert result["status"] == "error"
    assert local.runtime_available is False
    assert local.usable is False
    assert registry.usable() == []


@pytest.mark.asyncio
async def test_local_runtime_requires_the_configured_model_and_recovers():
    local = Offering(
        provider="mlx",
        model_id="qwen",
        base_url="http://127.0.0.1:8081/v1",
        is_local=True,
        runtime_available=False,
    )
    registry = Registry([local])

    missing = await discover_provider(FakeAdapter([{"id": "other"}]), registry, local)
    assert missing["status"] == "ok"
    assert local.usable is False

    found = await discover_provider(FakeAdapter([{"id": "qwen"}]), registry, local)
    assert found["status"] == "ok"
    assert local.runtime_available is True
    assert local.usable is True


@pytest.mark.asyncio
async def test_discover_ollama_cloud_provider():
    provider = Offering(
        provider="ollama",
        model_id="seed",
        base_url="https://ollama.com/v1",
        is_local=False,
    )
    registry = Registry([])
    adapter = FakeAdapter(
        [
            {"id": "qwen3.5:397b"},
            {"id": "cloud/gpt-oss:120b"},
        ]
    )
    r = await discover_provider(adapter, registry, provider)
    assert r["status"] == "ok"
    assert "ollama/cloud/qwen3.5:397b" in r["added"]
    assert "ollama/cloud/gpt-oss:120b" in r["added"]

    m1 = registry.get("ollama/cloud/qwen3.5:397b")
    assert m1 is not None
    assert m1.is_local is False

    m2 = registry.get("ollama/cloud/gpt-oss:120b")
    assert m2 is not None
    assert m2.is_local is False


@pytest.mark.asyncio
async def test_a_pinned_cloud_ollama_keeps_only_the_manifest_models():
    """discover: false — the pool is the hand-picked manifest list, not
    whatever ollama.com's catalog lists today."""
    pinned = Offering(provider="ollama", model_id="cloud/gemma4:31b",
                      base_url="https://ollama.com/v1", api_key_env="K", discover=False)
    registry = Registry([pinned])
    adapter = FakeAdapter([{"id": "gemma4:31b"}, {"id": "kimi-k2.7-code"}])
    r = await discover_provider(adapter, registry, pinned)
    assert r["added"] == []
    assert [o.key for o in registry.all()] == ["ollama/cloud/gemma4:31b"]


def test_manifest_discover_flag_reaches_the_offering(tmp_path):
    manifest = tmp_path / "p.yaml"
    manifest.write_text("providers:\n  - name: ollama\n    base_url: https://ollama.com/v1\n"
                        "    discover: false\n    models:\n      - id: cloud/gemma4:31b\n")
    [o] = Registry.from_manifest(manifest).all()
    assert o.discover is False and o.wire_model_id == "gemma4:31b"


@pytest.mark.asyncio
async def test_a_discovered_cloud_ollama_model_waits_for_its_probe():
    seed = Offering(provider="ollama", model_id="cloud/gemma4:31b",
                    base_url="https://ollama.com/v1", api_key_env="K")
    registry = Registry([seed])
    await discover_provider(FakeAdapter([{"id": "gemma4:31b"}, {"id": "new-model:70b"}]), registry, seed)
    new = registry.get("ollama/cloud/new-model:70b")
    assert new is not None and new.lifecycle == "candidate" and new not in registry.usable()


@pytest.mark.asyncio
async def test_a_local_runtime_too_busy_to_answer_stays_in_routing():
    # Ollama loading a 21 GB model answers /models a minute late. That is a
    # busy runtime, not a missing one; a refused connection still removes it.
    import httpx

    class SlowAdapter:
        async def list_models(self, o, timeout=30.0):
            raise httpx.ReadTimeout("loading")

    class DownAdapter:
        async def list_models(self, o, timeout=30.0):
            raise httpx.ConnectError("refused")

    local = Offering(provider="local", model_id="qwen", base_url="http://127.0.0.1:11434/v1",
                     is_local=True, runtime_available=True)
    registry = Registry([local])
    busy = await discover_provider(SlowAdapter(), registry, local)
    assert busy["status"] == "busy"
    assert local.usable is True
    await discover_provider(DownAdapter(), registry, local)
    assert local.usable is False


def _groq():
    paid = Offering(provider="groq", model_id="gpt-oss-20b", base_url="https://g/v1",
                    list_prices=True, limit_rpd=1000, limit_tpm=8000)
    plain = Offering(provider="groq", model_id="allam-2-7b", base_url="https://g/v1",
                     list_prices=True, limit_rpd=7000, limit_tpm=6000)
    return paid, plain, Registry([paid, plain])


LISTED = [{"id": "gpt-oss-20b", "pricing": {"prompt": "0.000000075", "completion": "0.0000003"}},
          {"id": "allam-2-7b"}]


@pytest.mark.asyncio
async def test_a_list_price_is_paid_until_the_key_shows_the_free_plan():
    paid, plain, registry = _groq()
    await discover_provider(FakeAdapter(LISTED), registry, paid)
    assert paid.free is False  # fail-closed: the plan is not known yet
    # Any model of the provider shows the account's plan, even a free one.
    registry.note_plan(plain, {"rpd": 7000, "tpm": 6000})
    assert paid.free is True and paid.free_source == "plan"
    # The next discovery sees the same list price and leaves it free.
    await discover_provider(FakeAdapter(LISTED), registry, paid)
    assert paid.free is True


@pytest.mark.asyncio
async def test_paid_plan_limits_make_list_priced_models_paid_for_good():
    paid, plain, registry = _groq()
    await discover_provider(FakeAdapter(LISTED), registry, paid)
    registry.note_plan(paid, {"rpd": 1000, "tpm": 8000})
    assert paid.free is True
    registry.note_plan(paid, {"rpd": 500_000, "tpm": 250_000})  # Developer
    assert paid.free is False and plain.free is False
    registry.note_plan(paid, {"rpd": 1000, "tpm": 8000})  # another key, free
    assert paid.free is False


def test_a_provider_without_list_prices_ignores_stated_limits():
    o = Offering(provider="mistral", model_id="m", base_url="https://m/v1",
                 limit_rpm=30, free=False, free_source="api")
    registry = Registry([o])
    assert registry.note_plan(o, {"rpm": 2}) == []
    assert o.free is False


def _groq_keyed(monkeypatch, *keys):
    for i, k in enumerate(keys):
        monkeypatch.setenv("WP_TEST_GROQ" + ("" if i == 0 else f"_{i + 1}"), k)
    o = Offering(provider="groq", model_id="gpt-oss-20b", base_url="https://g/v1",
                 api_key_env="WP_TEST_GROQ", list_prices=True,
                 limit_rpd=1000, limit_tpm=8000)
    return o, Registry([o])


@pytest.mark.asyncio
async def test_a_free_plan_survives_a_restart(tmp_path, monkeypatch):
    """Live: after every restart discovery read Groq's list prices and every
    Groq model was paid until a chat call happened to reach Groq."""
    from waypost.plans import PlanStore

    db = tmp_path / "r.db"
    PlanStore(db).record("groq", "gsk_one", True)  # the previous run
    o, registry = _groq_keyed(monkeypatch, "gsk_one")
    PlanStore(db).restore(registry)  # startup, before discovery
    await discover_provider(FakeAdapter(LISTED), registry, o)
    assert o.free is True


@pytest.mark.asyncio
async def test_an_unseen_key_is_not_assumed_free(tmp_path, monkeypatch):
    from waypost.plans import PlanStore

    db = tmp_path / "r.db"
    PlanStore(db).record("groq", "gsk_one", True)
    o, registry = _groq_keyed(monkeypatch, "gsk_one", "gsk_new")
    PlanStore(db).restore(registry)
    await discover_provider(FakeAdapter(LISTED), registry, o)
    assert o.free is False  # the new key may pay: paid beats free


def test_a_paid_plan_is_remembered_and_the_key_is_not_stored(tmp_path, monkeypatch):
    import sqlite3

    from waypost.plans import PlanStore

    db = tmp_path / "r.db"
    PlanStore(db).record("groq", "gsk_secret", False)
    o, registry = _groq_keyed(monkeypatch, "gsk_secret")
    PlanStore(db).restore(registry)
    assert o.free is False and o.free_source == "plan"
    dump = "\n".join(sqlite3.connect(db).iterdump())
    assert "gsk_secret" not in dump


def test_cloudflare_takes_its_account_id_from_the_environment(monkeypatch):
    """Cloudflare's URL carries the account ID; until it is set the provider
    is out of the pool, like a provider without a key."""
    from waypost import keychain
    monkeypatch.setattr(keychain, "get", lambda name: None)
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "t")
    offline = [o for o in Registry.from_manifest("config/providers.yaml").all()
               if o.provider == "cloudflare"]
    assert offline and not any(o.usable for o in offline)

    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "abc123")
    cf = [o for o in Registry.from_manifest("config/providers.yaml").all() if o.provider == "cloudflare"]
    assert all(o.usable and o.free and not o.trains_on_data for o in cf)
    assert {o.base_url for o in cf} == {"https://api.cloudflare.com/client/v4/accounts/abc123/ai/v1"}
    glm = next(o for o in cf if o.model_id == "@cf/zai-org/glm-4.7-flash")
    assert Capability.TOOLS in glm.caps


@pytest.mark.asyncio
async def test_an_empty_model_list_retires_nothing():
    """A host without a real /models must not lose its models one by one."""
    provider = Offering(provider="cloudflare", model_id="@cf/x", base_url="http://x/v1",
                        api_key_env="K")
    registry = Registry([provider])
    for _ in range(10):
        r = await discover_provider(FakeAdapter([]), registry, provider)
    assert r["gone"] == [] and r["missing"] == []
    assert registry.all()[0].lifecycle != "quarantine"
