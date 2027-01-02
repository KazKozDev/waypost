"""Router: hard filter, then scoring.

The stages must not be mixed. If capability is weighed as a score, a
model without tool calling gets a high speed score and breaks the
request. The privacy policy is also a filter, not a weight: a score can
be outweighed, a rule cannot.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

from .bandit import Bandit
from .breaker import CircuitBreaker
from .families import model_family
from .latency import LatencyTracker
from .ledger import Ledger
from .neighbors import NeighborIndex
from .registry import Offering, Registry
from .schemas import Capability, ChatRequest, RequestProfile, Tier

log = logging.getLogger("waypost.router")

TIER_ORDER = {Tier.S: 0, Tier.M: 1, Tier.L: 2}

FIM_MARKERS = (
    "<fim_prefix>",
    "<fim_suffix>",
    "<fim_middle>",
    "<PRE>",
    "<SUF>",
    "<MID>",
    "[PREFIX]",
    "[SUFFIX]",
    "[INSERT]",
    "<｜fim begin｜>",
    "<｜fim hole｜>",
    "<｜fim end｜>",
)


def has_fim_markers(req: ChatRequest) -> bool:
    """Detect if request contains Fill-In-The-Middle code completion markers."""
    for m in req.messages:
        content = m.content
        if isinstance(content, str):
            if any(marker in content for marker in FIM_MARKERS):
                return True
        elif isinstance(content, list):
            for b in content:
                if isinstance(b, dict) and any(
                    marker in b.get("text", "") for marker in FIM_MARKERS
                ):
                    return True
    return False


# Scoring weights by latency class. For background work, speed barely
# matters, but not burning the quota needed by interactive traffic does.
WEIGHTS = {
    "interactive": dict(
        quality=1.0, latency=0.6, burn=0.3, affinity=0.4, reliability=0.5,
        pressure=0.5, inflight=0.4,
    ),
    "batch": dict(
        quality=1.2, latency=0.05, burn=1.0, affinity=0.2, reliability=0.5,
        pressure=0.9, inflight=0.1,
    ),
    "code_completion": dict(
        quality=0.8, latency=1.5, burn=0.2, affinity=0.5, reliability=0.8,
        pressure=0.4, inflight=0.5,
    ),
    "reasoning": dict(
        quality=1.6, latency=0.1, burn=0.2, affinity=0.3, reliability=0.8,
        pressure=0.5, inflight=0.3,
    ),
}

# Above this many concurrent calls a provider is treated as saturated. The
# term exists to break the herd: without it the scoring is a deterministic
# argmax, every request in a burst picks the same top provider, and they
# all collect a 429 together.
SOFT_CONCURRENCY = 8

# A model with a hard concurrency limit (a local mlx/ollama server: one
# generation at a time) does not slow down under load, it queues: each call
# ahead is a whole generation to wait. Five swarm agents queued on the one
# local slot, 36 s a step, and their time ran out; the soft term above,
# scaled by 8 and weighted 0.1 for batch work, never noticed.
QUEUE_PENALTY = 0.6


def queued_ahead(o: Offering, inflight: dict[str, int]) -> int:
    """Generations a new call to o would wait for before it starts."""
    if not o.concurrency:
        return 0
    return max(0, inflight.get(o.key, 0) - o.concurrency + 1)


@dataclass
class Candidate:
    offering: Offering
    score: float
    reasons: dict[str, float]


def _diversify(
    cands: list["Candidate"], per_provider: int = 2, per_family: int = 2
) -> list["Candidate"]:
    """Cap how many candidates one provider — or one model — may occupy.

    Two axes, because they protect against different things. A plan of
    four models behind one host fails together when the host does. A plan
    of four *different hosts serving the same weights* looks diverse and
    is not: if the failure is the model — no tool calling, wrong
    language, too small for the task — every rung fails identically and
    the ladder spends four attempts learning one fact.

    Ordering is preserved; the excess is pushed to the tail rather than
    dropped, so a thin pool loses nothing.
    """
    kept: list[Candidate] = []
    spill: list[Candidate] = []
    providers: dict[str, int] = {}
    families: dict[str, int] = {}
    for c in cands:
        fam = model_family(c.offering.model_id)
        if (
            providers.get(c.offering.provider, 0) < per_provider
            and families.get(fam, 0) < per_family
        ):
            providers[c.offering.provider] = providers.get(c.offering.provider, 0) + 1
            families[fam] = families.get(fam, 0) + 1
            kept.append(c)
        else:
            spill.append(c)
    return kept + spill


class Router:
    def __init__(
        self,
        registry: Registry,
        ledger: Ledger,
        breaker: CircuitBreaker,
        bandit: Bandit | None = None,
        predictor: Any | None = None,
        free_only: bool = True,
        paid_providers: frozenset[str] = frozenset(),
        sticky_limit: int = 2048,
        latency: LatencyTracker | None = None,
        inflight: dict[str, int] | None = None,
        stochastic: bool = True,
        neighbors: NeighborIndex | None = None,
        escalation_threshold: float = 0.5,
        escalation_trust: float = 0.6,
        local_last: bool = False,
    ):
        self.registry = registry
        # Local models as the fallback tail only, never the lead. Batch
        # scoring ignores latency and charges cloud quota, so without this a
        # slow local model wins every background call — a 27B on a laptop
        # answering in 80-110 s while the cloud idles.
        self.local_last = local_last
        self.ledger = ledger
        self.breaker = breaker
        self.bandit = bandit
        self.predictor = predictor
        self.free_only = free_only
        self.paid_providers = frozenset(paid_providers)
        self.sticky_limit = sticky_limit
        self.latency = latency or LatencyTracker()
        for o in registry.all():
            self.latency.seed(o.key, o.ttft_p50_ms)
        # Live per-offering concurrency, owned by the executor and read
        # here. A dict rather than a callback: the hot path must not pay
        # for an indirection it does not need.
        self.inflight = inflight if inflight is not None else {}
        # Thompson draw instead of the posterior mean. Deterministic
        # scoring is what makes a burst stampede onto one provider.
        self.stochastic = stochastic
        # kNN over past attempts: "who handled requests like this one".
        # Sharper than the bandit's five task buckets, and unlike the
        # predictor it needs no training step.
        self.neighbors = neighbors
        # Above this failure share among similar past queries, and with at
        # least this much evidence, the plan starts a tier higher instead
        # of paying for the cheap attempt twice.
        self.escalation_threshold = escalation_threshold
        self.escalation_trust = escalation_trust
        # Sticky routing: switching providers zeroes a warmed-up prefix,
        # and that is more expensive than a small scoring loss. Two
        # binding keys: the session (a dialogue) and the hash of the
        # static zone (the same system prompt + tools from different
        # sessions).
        self._sticky: dict[str, str] = {}
        self._sticky_prefix: dict[str, str] = {}
        self._neighbor_cache: dict[str, tuple[float, float]] = {}

    def local_vs_cloud_threshold(self) -> float:
        """Calculates adaptive quota threshold (Spec K.2).

        When quota is abundant (near 100%), threshold is lower (~0.35) to utilize cloud.
        As quota is consumed (near 0%), threshold rises to 1.0 to enforce local routing.
        """
        with self.ledger._lock:
            if not self.ledger._buckets:
                return 0.50
            now = time.time()
            used_ratios: list[float] = []
            for buckets in self.ledger._buckets.values():
                for b in buckets.values():
                    if b.limit > 0:
                        b._roll(now)
                        used_ratios.append(min(1.0, b.used / b.limit))
            avg_used = sum(used_ratios) / len(used_ratios) if used_ratios else 0.0
            return round(min(1.0, max(0.35, 0.35 + 0.65 * avg_used)), 2)

    # ------------------------------------------------------------ filter
    def _passes(
        self,
        o: Offering,
        req: ChatRequest,
        p: RequestProfile,
        quality_floor: float = 0.0,
        allow_dead: bool = False,
    ) -> bool:
        if not o.usable:
            return False
        # The last probe found it dead (402, 404, auth): quarantine only
        # comes after a second dead probe a day later, and until then it
        # took ladder rungs from live models on every request.
        if o.dead_streak and not o.is_local and not allow_dead:
            return False
        if not o.may_spend(self.free_only, self.paid_providers):
            return False
        # Pure admission check. Taking the half-open probe token here — as
        # allows() used to — spent it during *planning*, on candidates that
        # were often never called, and nothing ever gave it back.
        if not self.breaker.can_admit(o.provider):
            return False
        if p.est_input_tokens + p.est_output_tokens > o.ctx_window:
            return False
        if not p.required_caps.issubset(o.caps):
            return False

        # Spec I: Hard modality filtering
        has_image = any(
            isinstance(m.content, list)
            and any(
                isinstance(b, dict) and b.get("type") in ("image_url", "image")
                for b in m.content
            )
            for m in req.messages
        )
        if has_image and Capability.VISION not in o.caps:
            return False

        has_audio = any(
            isinstance(m.content, list)
            and any(
                isinstance(b, dict) and b.get("type") in ("input_audio", "audio")
                for b in m.content
            )
            for m in req.messages
        )
        if has_audio:
            # Gemma 4 26B-A4B and 31B do not support audio despite vision cap
            if "26b-a4b" in o.model_id.lower() or "31b" in o.model_id.lower():
                return False
            if "audio" not in [
                c.value if hasattr(c, "value") else str(c) for c in o.caps
            ]:
                return False

        if (req.tools or req.functions) and Capability.TOOLS not in o.caps:
            return False

        if (
            req.response_format
            and req.response_format.get("type") == "json_object"
            and Capability.JSON not in o.caps
        ):
            return False

        if not self._privacy_allows(o, req):
            return False
        if not self.ledger.can_afford(o, p.est_total_tokens):
            return False
        # Profile: reasoning filter to models capable of reasoning or Tier.L
        if req.profile == "reasoning":
            is_reasoning_model = any(
                k in o.model_id.lower()
                for k in ("r1", "qwq", "thinking", "reason", "o1", "o3", "deepseek")
            )
            if o.tier != Tier.L and not is_reasoning_model:
                return False
        # The quality floor from policy: a local model is not bound by
        # it, it is the end of the ladder and must always stay available.
        if (
            quality_floor
            and not o.is_local
            and o.quality_for(p.task_class) < quality_floor
        ):
            return False
        return True

    def moa_candidates(self, req: ChatRequest, profile: RequestProfile,
                       floor: float, prefix: str | None) -> list[Candidate]:
        """Use the ordinary task ranking, spreading parallel drafts over hosts and families."""
        plan = self.plan(req, profile, limit=len(self.registry.all()),
                         quality_floor=floor, prefix=prefix)
        return _diversify([c for c in plan if not c.offering.dead_streak or c.offering.is_local],
                          per_provider=1, per_family=1)

    def moa_editors(self, req: ChatRequest, profile: RequestProfile,
                    floor: float, prefix: str | None) -> list[Candidate]:
        """Only Tier L may synthesize the final answer, including replacements."""
        self._refresh_neighbors(profile)
        # tier_hint affects scoring only. Apply the hard floor before ranking
        # so neither a preferred model nor a local fallback can bypass it.
        plan = self._auto_plan(req.model_copy(update={"tier_hint": Tier.L.value}),
                               profile, len(self.registry.all()), min_tier=Tier.L,
                               quality_floor=floor, prefix=prefix)
        return [c for c in plan if c.offering.is_local or not c.offering.dead_streak]

    def capacity(self, tokens: int = 6000, tools: bool = True) -> list[Offering]:
        """The offerings that could take a request of this size right now,
        by the checks a real plan makes: policy, breaker, quota, caps."""
        from .classify import classify_l0
        from .schemas import ChatMessage

        probe = {"type": "function", "function": {"name": "probe", "parameters": {"type": "object"}}}
        req = ChatRequest(messages=[ChatMessage(role="user", content="capacity")],
                          max_tokens=1536, tools=[probe] if tools else None)
        profile = classify_l0(req)
        profile.est_output_tokens = min(1536, tokens)
        profile.est_input_tokens = max(0, tokens - profile.est_output_tokens)
        return [o for o in self.registry.usable() if self._passes(o, req, profile)]

    # ------------------------------------------------------------- score
    def _score(
        self,
        o: Offering,
        req: ChatRequest,
        p: RequestProfile,
        prefix: str | None = None,
    ) -> Candidate:
        # Determine weight scheme based on profile or latency class
        if req.profile in WEIGHTS:
            w = WEIGHTS[req.profile]
        elif req.latency_class in WEIGHTS:
            w = WEIGHTS[req.latency_class]
        else:
            w = WEIGHTS["interactive"]

        # Tier fit: a model below the required tier is heavily penalized
        # (it would cause an escalation), one above is lightly penalized
        # (just overspend).
        gap = TIER_ORDER[o.tier] - TIER_ORDER[p.tier]
        tier_fit = 1.0 if gap == 0 else (0.75 if gap > 0 else 0.35)

        # Measured latency, not the manifest constant: this is the only
        # thing that notices a provider degrading while still returning
        # 200 OK.
        latency = min(1.0, self.latency.get(o.key, o.ttft_p50_ms) / 5000.0)
        burn = self.ledger.burn_ratio(o, p.est_total_tokens)
        pressure = self.ledger.pressure(o)
        load = min(1.0, self.inflight.get(o.key, 0) / SOFT_CONCURRENCY)
        # Session affinity is stronger than prefix affinity: in a
        # dialogue the whole history tail is cached, not just the system
        # part.
        affinity = 0.0
        if self._sticky.get(req.session_id or "") == o.key:
            affinity = 1.0
        elif prefix and self._sticky_prefix.get(prefix) == o.key:
            affinity = 0.6
        # A warmed prefix is only worth staying for while the provider is
        # still fast. Once it drifts, stickiness just pins traffic to the
        # slow host.
        if affinity and self.latency.drifted(o.key):
            affinity = 0.0

        # General evidence first, query-specific evidence last. Passing a
        # contextual prediction as the bandit's prior loses it as soon as
        # that task/model pair has any observations.
        embedding = getattr(p, "embedding", None)
        quality = o.quality_for(p.task_class)
        if self.bandit is not None:
            if self.stochastic:
                quality = self.bandit.sample(p.learn_class, o.key, quality)
            else:
                quality = self.bandit.quality(p.learn_class, o.key, quality)
        if self.predictor:
            quality = self.predictor.predict_p_pass(
                o, p, embedding=embedding, prior=quality, max_trust=0.9
            )
        if self.neighbors is not None and embedding is not None:
            est = self._neighbor_cache.get(o.key)
            if est is not None:
                mean, trust = est
                # Keep a small contribution from the broader estimate,
                # including its exploration, even in a dense neighbourhood.
                trust = min(0.9, trust)
                quality = trust * mean + (1.0 - trust) * quality

        # Code model specialization bonus for code completion profile
        code_bonus = 0.0
        if req.profile == "code_completion" or has_fim_markers(req):
            if any(
                k in o.model_id.lower()
                for k in ("code", "coder", "codestral", "starcoder", "qwen2.5-coder")
            ):
                code_bonus = 0.3

        reasons = {
            "quality": w["quality"] * quality * tier_fit + code_bonus,
            "latency": -w["latency"] * latency,
            "burn": -w["burn"] * burn,
            "pressure": -w.get("pressure", 0.5) * pressure,
            "inflight": -w.get("inflight", 0.4) * load,
            "queue": -QUEUE_PENALTY * queued_ahead(o, self.inflight),
            "affinity": w["affinity"] * affinity,
            "reliability": w["reliability"] * o.success_rate,
        }
        return Candidate(o, sum(reasons.values()) * o.weight, reasons)

    # -------------------------------------------------------------- plan
    @staticmethod
    def _privacy_allows(o: Offering, req: ChatRequest) -> bool:
        """The one privacy rule, for ranked and for named models alike."""
        # Profile: privacy_only requires strictly local providers
        if req.profile == "privacy_only" and not o.is_local:
            return False
        # A free tier is paid for with data. strict — only where data is
        # not trained on (in practice: a local model).
        return not (req.privacy == "strict" and o.trains_on_data)

    def plan(
        self,
        req: ChatRequest,
        p: RequestProfile,
        limit: int = 4,
        *,
        quality_floor: float = 0.0,
        prefix: str | None = None,
    ) -> list[Candidate]:
        """Returns an ordered list of attempts, not a single model. The
        executor descends it on failures."""
        self._refresh_neighbors(p)
        if req.model != "auto":
            low_model = req.model.lower()
            # Support targeting a tier directly (e.g. 'Tier S', 'Tier M', 'Tier L', 'tier:s')
            if (
                low_model in ("tier s", "tier m", "tier l", "tier:s", "tier:m", "tier:l", "tier-s", "tier-m", "tier-l")
                or (low_model.startswith("tier") and len(low_model.strip()) <= 8)
            ):
                t_str = low_model.replace("tier", "").replace(":", "").replace("-", "").strip().upper()
                if t_str in Tier.__members__:
                    target_tier = Tier[t_str]
                    tier_offerings = [o for o in self.registry.all() if o.tier == target_tier]
                    valid = [o for o in tier_offerings if self._passes(o, req, p)]
                    if valid:
                        scored = [self._score(o, req, p, prefix) for o in valid]
                        scored.sort(key=lambda c: c.score, reverse=True)
                        fallbacks = [
                            c
                            for c in self._auto_plan(req, p, limit=2, prefix=prefix)
                            if c.offering.key not in {c_s.offering.key for c_s in scored}
                        ]
                        return scored + fallbacks

            prov_key = low_model.split(":")[0]
            if prov_key in ("local", "ollama", "lmstudio", "llamacpp", "mlx") or (
                self.registry.find_by_provider(prov_key)
                and not self.registry.get(req.model)
            ):
                target_tier = None
                if ":" in low_model:
                    t_str = low_model.split(":")[1].upper()
                    if t_str in Tier.__members__:
                        target_tier = Tier[t_str]

                prov_offerings = self.registry.find_by_provider(prov_key)
                if target_tier:
                    prov_offerings = [
                        o for o in prov_offerings if o.tier == target_tier
                    ]

                valid = [o for o in prov_offerings if self._passes(o, req, p)]
                if valid:
                    scored = [self._score(o, req, p, prefix) for o in valid]
                    scored.sort(key=lambda c: c.score, reverse=True)
                    fallbacks = [
                        c
                        for c in self._auto_plan(req, p, limit=2, prefix=prefix)
                        if c.offering.key not in {c_s.offering.key for c_s in scored}
                    ]
                    return scored + fallbacks

            o = self.registry.find_by_model_id(req.model)
            if o is None:
                return []
            # An explicit model name must not resurrect a stale local
            # manifest entry.  Fall back through the normal plan when its
            # runtime did not pass the live availability check.
            if not o.usable:
                return self._auto_plan(req, p, limit, prefix=prefix)
            # The user's will — but not above the free_only policy: a
            # paid model cannot be called even explicitly, otherwise the
            # rule stops being a rule. Fall through to the auto-plan
            # (free only).
            if not o.may_spend(self.free_only, self.paid_providers):
                return self._auto_plan(req, p, limit, prefix=prefix)
            # Nor above privacy: a name must not send personal data to a
            # provider that trains on it. The auto-plan finds a private
            # model or returns nothing, and then the request is refused.
            if not self._privacy_allows(o, req):
                log.info("PRIVACY %s refused: not allowed for this request", o.key)
                return self._auto_plan(req, p, limit, prefix=prefix)
            # An explicitly requested model is the user's will. But the
            # local fallback is still appended next.
            plan = [self._score(o, req, p, prefix)]
            plan += [
                c
                for c in self._auto_plan(req, p, limit=2, prefix=prefix)
                if c.offering.is_local and c.offering.key != o.key
            ]
            return plan
        return self._auto_plan(
            req, p, limit, quality_floor=quality_floor, prefix=prefix
        )

    def predicted_tier(self, p: RequestProfile, floor: Tier | None = None) -> Tier:
        """Raise the starting tier when queries like this one have needed
        escalating before.

        The cascade is measured, not assumed: this only fires where the
        neighbourhood is both confident and pessimistic. Raising the tier
        on thin evidence would give up the saving the cascade exists for.
        """
        tier = floor or p.tier
        if self.neighbors is None or getattr(p, "embedding", None) is None:
            return tier
        risk, trust = self.neighbors.escalation_risk(p.embedding, embedding_version=p.embedder_version)
        if trust < self.escalation_trust or risk < self.escalation_threshold:
            return tier
        nxt = {Tier.S: Tier.M, Tier.M: Tier.L, Tier.L: Tier.L}[tier]
        if nxt is not tier:
            log.info(
                "PREEMPT tier %s → %s (similar queries escalated %.0f%% of the time)",
                tier.value,
                nxt.value,
                risk * 100,
            )
        return nxt

    def _skip_doomed_first_rungs(self, head: list[Candidate]) -> list[Candidate]:
        """Start higher when the cheap first rung is likely to fail itself.

        predicted_tier() reads the neighbourhood *average*; this reads the
        estimate for the specific candidate. A high-trust failure record
        for this offering means the cheap attempt is a tax — a round trip
        plus quota spent to learn what the neighbours already say — not a
        saving. The last rung is never skipped: a weak answer now beats
        no answer, and with no neighbourhood data nothing is skipped.
        """
        while len(head) > 1:
            first = head[0]
            if first.offering.is_local:
                break
            est = self._neighbor_cache.get(first.offering.key)
            if est is None:
                break
            mean, trust = est
            if trust < self.escalation_trust:
                break
            if mean >= 1.0 - self.escalation_threshold:
                break
            log.info(
                "SKIP %s (similar queries failed %.0f%% of the time)",
                first.offering.key,
                (1.0 - mean) * 100,
            )
            head = head[1:]
        return head

    def _refresh_neighbors(self, p: RequestProfile) -> None:
        """One neighbourhood lookup per request, shared by every candidate.

        Finding the nearest past queries is the expensive half; splitting
        them by who answered is free. Doing it per candidate would repeat
        the same scan a dozen times for one plan.
        """
        self._neighbor_cache = {}
        embedding = getattr(p, "embedding", None)
        if self.neighbors is None or embedding is None:
            return
        try:
            self._neighbor_cache = self.neighbors.estimate(embedding, embedding_version=p.embedder_version)
        except Exception:  # noqa: BLE001 — scoring must not fail on this
            self._neighbor_cache = {}

    def _auto_plan(
        self,
        req: ChatRequest,
        p: RequestProfile,
        limit: int,
        min_tier: Tier | None = None,
        *,
        quality_floor: float = 0.0,
        prefix: str | None = None,
    ) -> list[Candidate]:
        def survivors(floor: float, allow_dead: bool = False) -> list[Candidate]:
            return [
                self._score(o, req, p, prefix)
                for o in self.registry.all()
                if self._passes(o, req, p, floor, allow_dead=allow_dead)
                and (min_tier is None or TIER_ORDER[o.tier] >= TIER_ORDER[min_tier])
            ]

        # A caller-given floor means an escalation (plan_escalated); the
        # predictor's pre-emptive raise below does not.
        escalating = min_tier is not None
        # Pre-empt a likely escalation: raising the floor before the call
        # is cheaper than the cheap model plus the escalation after it.
        if req.tier_hint:
            # The caller knows the step: score against that tier, and do
            # not pre-empt it upward from similar-looking prompts.
            p = p.model_copy(update={"tier": Tier(req.tier_hint)})
        elif min_tier is None:
            predicted = self.predicted_tier(p)
            if TIER_ORDER[predicted] > TIER_ORDER[p.tier]:
                min_tier = predicted

        cands = survivors(quality_floor)
        if not cands and quality_floor:
            # The quality floor is a preference, not a ban: if nobody
            # fits it, a weak candidate is better than a refusal.
            cands = survivors(0.0)
        if not cands:
            # Nothing alive: a probe-dead model may have come back.
            cands = survivors(0.0, allow_dead=True)
        avoid = set(req.avoid_families or ())
        # Money goes where it buys something. A paid model (a pay-per-token
        # key, a coupon) leads only for a hard task — tier L, thinking asked
        # for, an escalation to L. For the rest it waits behind every free
        # candidate as a fallback: a coupon spent on "name three colors"
        # is a coupon not there for the migration script.
        spend_last = not self._worth_paying(req, p, min_tier)

        def paid(c: Candidate) -> bool:
            o = c.offering
            return spend_last and not o.free and not o.is_local and not o.spend_first

        # A flat-rate model marked spend_first (a subscription already paid
        # for) leads an easy task outright: its idle capacity is lost, the
        # free quotas behind it are the reserve. Not for code — a code
        # specialist answers that better — and not on an escalation, where
        # leading again would repeat the answer that just failed its check.
        lead_flat = spend_last and not escalating and p.task_class != "code"

        def leads(c: Candidate) -> bool:
            return lead_flat and c.offering.spend_first

        def order(c: Candidate) -> tuple[bool, bool, bool, float]:
            # A family that already answered goes last, not away.
            return (
                model_family(c.offering.model_id) in avoid,
                paid(c),
                not leads(c),
                -c.score,
            )

        cands.sort(key=order)
        cloud = [c for c in cands if not c.offering.is_local]
        cloud_cands = _diversify([c for c in cloud if not paid(c)]) + _diversify(
            [c for c in cloud if paid(c)]
        )
        local_cands = [c for c in cands if c.offering.is_local]

        # The ladder is ordered by expected value (score), not by hosting:
        # a local model that scores best leads, saving quota and latency.
        # The one guarantee kept: when a usable local model exists, the
        # ladder ends with one — the free, always-available last rung.
        if req.profile == "privacy_only":
            head = (local_cands + cloud_cands)[:limit]
        elif self.local_last and cloud_cands:
            # Local stays behind the cloud — but not behind a family that
            # already answered: asked for a new opinion, a live local model
            # of a new family beats repeating an old one.
            def heard(c: Candidate) -> bool:
                return model_family(c.offering.model_id) in avoid

            fresh_local = [c for c in local_cands if not heard(c)]
            ordered = (
                [c for c in cloud_cands if not heard(c)]
                + fresh_local[:1]
                + [c for c in cloud_cands if heard(c)]
                + ([] if fresh_local else local_cands[:1])
            )
            head = ordered[:limit]
            if local_cands and not any(c.offering.is_local for c in head):
                head = head[: max(0, limit - 1)] + local_cands[:1]
        else:
            merged = sorted(cloud_cands + local_cands, key=order)
            head = merged[:limit]
            if local_cands and not any(c.offering.is_local for c in head):
                head = head[: max(0, limit - 1)] + local_cands[:1]
        if req.prefer_model:
            preferred = next((c for c in cands if c.offering.key == req.prefer_model), None)
            # An agent's own model leads while it can take the call; behind
            # a queue it does not — the agent moves to a free model instead
            # of waiting out other agents' generations.
            if preferred is not None and not queued_ahead(preferred.offering, self.inflight):
                head = [preferred] + [c for c in head if c.offering.key != req.prefer_model]
                head = head[:limit]
        return self._skip_doomed_first_rungs(head)

    @staticmethod
    def _worth_paying(req: ChatRequest, p: RequestProfile, min_tier: Tier | None) -> bool:
        if req.thinking_mode:
            return True
        tier = p.tier if min_tier is None or TIER_ORDER[p.tier] >= TIER_ORDER[min_tier] else min_tier
        return tier is Tier.L

    def plan_escalated(
        self, req: ChatRequest, p: RequestProfile, min_tier: Tier, limit: int = 4
    ) -> list[Candidate]:
        """Plan for a cascade escalation: only models not below min_tier.
        Called by the verifier when a lower-tier answer failed its
        check."""
        return self._auto_plan(req, p, limit, min_tier=min_tier)

    def remember(
        self, session_id: str | None, key: str, prefix: str | None = None
    ) -> None:
        """Remember where a prefix is warmed. The dicts are size-bounded:
        the router lives for weeks and its memory is not infinite."""
        if session_id:
            if len(self._sticky) >= self.sticky_limit:
                self._sticky.clear()
            self._sticky[session_id] = key
        if prefix:
            if len(self._sticky_prefix) >= self.sticky_limit:
                self._sticky_prefix.clear()
            self._sticky_prefix[prefix] = key
