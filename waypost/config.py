"""Configuration. Providers are added by editing the manifest, not the code."""
from __future__ import annotations

import os
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


def load_env(env_file: str | Path = ".env") -> None:
    """Load .env into os.environ.

    pydantic-settings reads .env into its Settings, but the registry reads
    keys straight from os.environ. Without this, keys from .env are not
    visible to the server. Existing environment variables are not
    overwritten.
    """
    p = Path(env_file)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k, v = k.strip(), v.strip()
        if k and k not in os.environ:
            os.environ[k] = v


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ROUTER_",
        # Which env file to read. Overridable so that a deployment can
        # point at its own, and — the reason it exists — so the test
        # suite can point at nothing. A test whose result depends on an
        # untracked file in the developer's working copy is not a test:
        # it passes here and fails there for reasons no one can see.
        env_file=os.environ.get("ROUTER_ENV_FILE", ".env"),
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = 8080
    # Bearer token for clients that are not on this machine. Loopback is
    # always let through, so the UI and the menu bar app need nothing.
    # Binding beyond loopback without it refuses every remote request:
    # the provider keys live here, and an open port would lend them out.
    api_token: str = ""
    # Web pages that may call the router besides those served from this
    # machine: comma-separated origins, e.g. https://waypost.my.ts.net
    allowed_origins: str = ""

    @property
    def allowed_origin_set(self) -> frozenset[str]:
        return frozenset(
            o.strip().rstrip("/") for o in self.allowed_origins.split(",") if o.strip()
        )

    manifest_path: Path = Path("config/providers.yaml")
    db_path: Path = Path("var/router.db")
    # Written by scripts/measure_beta.py; read by the setup page.
    beta_path: Path = Path("data/beta_measurement.json")

    cache_ttl_s: int = 86_400
    request_timeout_s: float = 120.0
    max_attempts: int = 4
    # Wall-clock budget for the WHOLE ladder, per latency class. Without
    # these the worst case is max_attempts x retries x request_timeout_s.
    deadline_interactive_s: float = 20.0
    deadline_code_s: float = 12.0
    deadline_batch_s: float = 300.0
    deadline_reasoning_s: float = 90.0
    # Thompson draw instead of the posterior mean when scoring: the noise
    # is what keeps a burst from stampeding onto one provider.
    stochastic_routing: bool = True
    # Local models are the fallback tail, never the lead (see Router).
    # False lets a local model lead when it scores best, to save quota.
    local_last: bool = True

    # L1 classifier: requires `pip install model2vec` and a trained head.
    # Off by default — heuristics cover most cases.
    # The head trains in seconds and weighs kilobytes; when it is absent
    # the classifier falls back to rules on its own, so leaving this off
    # only meant a trained head sat on disk unused.
    enable_l1_classifier: bool = True
    head_path: Path = Path("var/head.json")

    # Per-model quality predictor: P(pass | query, model) over the query
    # embedding. Trained offline by scripts/train_predictor.py from the
    # attempt log. Absent weights mean the manifest prior, which is the
    # right answer until there is enough traffic to beat it.
    predictor_path: Path = Path("var/predictor.json")
    retrain_interval_h: float = 12.0
    enable_retrain: bool = True

    # kNN over past attempts: sharper than the bandit's five task
    # buckets, and needs no training step — useful from a few hundred
    # rows, where the regression is still noise.
    enable_neighbors: bool = True
    neighbor_capacity: int = 5000

    # Routing policy A/B. Off by default: an experiment nobody asked for
    # is noise in the log. Turn one on to replace an argument with a
    # number — GET /v1/experiments reports what each arm cost.
    experiment_stochastic: bool = False

    # Multimodal decomposition: a vision model describes the attachment,
    # the (much larger and stronger) text pool reasons about the
    # description. Only where the gap is worth a second call, and never
    # for prompts that point at the image.
    enable_decomposition: bool = True

    # Counterfactual evidence: ask a model we did not pick, but only
    # where the user is not waiting — a cache hit or a batch job. Learning
    # only from your own choices is the standard bias of on-policy data;
    # paying for it with live latency was tried and removed.
    enable_shadow: bool = True
    shadow_budget: float = 0.05

    # Implicit feedback: read the user's next action as a verdict on the
    # last answer. The only quality signal that exists for free-form
    # text, where the verifier has nothing to check.
    enable_feedback: bool = True

    # Semantic cache (L2): requires embeddings (model2vec). The threshold
    # is tuned on your own logs, not borrowed from a paper.
    enable_semantic_cache: bool = True
    semantic_threshold: float = 0.95

    # Exploration: duplicate 5-10% of requests to a 2nd random candidate in background
    # to avoid training bias on own policy.
    # Off by default: the router now samples the bandit posterior when it
    # picks, so exploration is part of the choice instead of a second call
    # that spends free-tier quota for nothing.
    enable_exploration: bool = False
    explore_rate: float = 0.10
    explore_floor: float = 0.02

    # Bandit scoring: online quality learning per (task × model) pair.
    enable_bandit: bool = True

    # PII detector: detected personal data forces privacy: strict.
    enable_pii: bool = True

    # Cascade verifier: a failed lower-tier answer → escalation.
    enable_verifier: bool = True

    # Adaptive quota threshold (Phase K): dynamic local vs cloud threshold based on remaining quota
    enable_adaptive_threshold: bool = True

    # Ensemble & Self-Consistency (Phase L):
    enable_ensemble: bool = True
    self_consistency_samples: int = 3
    fanout_timeout_ms: int = 4000
    ensemble_risk_threshold: float = 0.70

    # Auto-discovery of free models at startup (control plane).
    enable_discovery: bool = True

    # Free models only. No paid providers in the manifest, but the flag
    # stays as a line of defense in case a free tier stops being free
    # (see waypost/pricing.py).
    free_only: bool = True
    # Paid models free_only lets through, comma-separated: a provider name
    # (groq — a key moved to a pay-per-token plan on purpose) or a model
    # pattern (meta/*-contributor — only what a coupon covers). Everything
    # else stays free-only. Set a spend limit at the provider — the router
    # does not cap the bill.
    paid_providers: str = ""

    @property
    def paid_provider_set(self) -> frozenset[str]:
        return frozenset(p.strip() for p in self.paid_providers.split(",") if p.strip())

    # ---- web search (MCP) -------------------------------------------
    # The command that starts an MCP search server over stdio, e.g.
    # footnote-mcp. Empty: no search — the chat's toggle says so and the
    # swarm keeps its built-in web_search. The chat and the swarm use it;
    # /v1/chat/completions never does.
    search_mcp_command: str = ""
    search_timeout_s: float = 15.0
    # Each result is cut to this many characters before a model sees it.
    search_max_chars: int = 8000
    # Searches one chat answer may make.
    search_max_calls: int = 3

    # Terminal log level: DEBUG/INFO/WARNING/ERROR.
    log_level: str = "INFO"

    # ---- guard layer ------------------------------------------------
    # Injection detection in untrusted blocks (tool outputs, RAG chunks).
    # scope=all makes sense when the router is not for you alone.
    enable_guard: bool = True
    guard_scope: str = "untrusted"  # untrusted | all
    guard_action: str = "annotate"  # annotate | block
    guard_neutralize: bool = True

    # ---- embeddings -------------------------------------------------
    # Local, so /v1/embeddings does not burn provider quota.
    embed_model: str = "minishlab/potion-multilingual-128M"
    embed_micro_batch_ms: float = 25.0
    embed_max_batch: int = 64

    # ---- semantic cache --------------------------------------------
    # The cross-encoder confirms a bi-encoder hit. With it the threshold
    # can be lowered: the verifier absorbs the false-hit risk.
    enable_semantic_rerank: bool = False
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_threshold: float = 0.5
    # Last step of the ladder: an approximate answer from the cache when
    # all providers refused. Always marked approximate.
    enable_degraded_cache: bool = True

    # ---- execution -------------------------------------------------
    enable_hedging: bool = True
    hedge_budget: float = 0.05  # share of requests, no more
    idempotency_ttl_s: int = 86_400

    # ---- batch API --------------------------------------------------
    enable_batch: bool = True
    batch_concurrency: int = 2
    batch_window_h: float = 24.0

    # ---- context compression ---------------------------------------
    # off — until you have your own measurements, this is the right mode.
    compress_mode: str = "off"  # off | safe | llmlingua
    compress_min_tokens: int = 3000
    compress_rate: float = 0.6

    # ---- control plane ----------------------------------------------
    # Probing spends quota — about one canary per offering per day, which
    # is a fraction of a percent of any free tier. Leaving it off meant the
    # whole measurement layer was dead: latency, real rate limits and
    # working (as opposed to declared) capabilities all came from the
    # manifest and never changed.
    # Shared state across replicas. Empty means single-node: quota,
    # breaker and learned rate limits live in this process, and the
    # instance lock refuses a second one. Set this and the three shared
    # counters move to Redis, which is what makes a second replica safe.
    redis_url: str = ""
    redis_namespace: str = "waypost"
    cluster_sync_interval_s: float = 15.0

    # Hot reload of the offering pool: validated staging build, atomic
    # swap, and a rollback if the error rate regresses afterwards.
    enable_hot_reload: bool = True
    reload_interval_h: float = 6.0
    reload_observe_window_s: float = 600.0

    enable_probe: bool = True
    probe_interval_h: float = 24.0
    # A quarantined offering gets one call after this long to prove it is
    # back. Without a resurrection path the pool can only shrink.
    resurrect_after_h: float = 24.0
    discovery_interval_h: float = 12.0
    health_interval_min: float = 5.0
    purge_interval_h: float = 6.0

    # ---- observability ----------------------------------------------
    enable_metrics: bool = True
    # Log request texts. Needed to train the head, cluster traffic and
    # for offline reward — and for the same reason off by default: these
    # are the most sensitive data in the system and must be stored
    # deliberately.
    enable_prompt_log: bool = False
