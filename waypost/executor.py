"""Executor: the degradation ladder.

  1. Retry on the same provider and key — only 5xx/timeout, exponential
     backoff with jitter, at most two attempts
  2. Another key of the same provider — the model is the same, the prefix
     is not lost
  3. Another provider (the same model at another host, or a neighbor)
  4. Another model of the same tier
  5. A local model — the end of the cascade, always available
  6. An approximate answer from the semantic cache (see server.py)
  7. A structured error

Hedging: if the first candidate stays silent longer than its typical
TTFT, a second one starts in parallel, the first to answer wins. This
costs quota, so it is bounded by a share of requests (hedge_budget) —
otherwise the spend doubles for nothing.

Idempotency: reserve is done on a specific key and returned if the
attempt did not happen (an error or a canceled hedge). Without this a
canceled hedge would charge the quota that nobody spent.
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import time
import uuid
from collections import deque
from typing import Any, AsyncIterator

from . import pricing
from .bandit import Bandit
from .breaker import CircuitBreaker
from .latency import LatencyTracker
from .ledger import Ledger
from .ratelimit import RateGovernor
from .providers.openai_compat import (
    OpenAICompatAdapter,
    ProviderError,
    Verdict,
)
from .registry import Offering
from .router import Candidate
from .schemas import (
    ChatRequest,
    ChatResponse,
    RequestProfile,
    RouterError,
    RouterMeta,
    Usage,
)
from .telemetry import AttemptLogEntry, Telemetry
from .verify import Verifier, map_outcome, quality_signal

log = logging.getLogger("waypost.executor")

# How many times the typical TTFT we wait before hedging.
HEDGE_TTFT_FACTOR = 3.0
HEDGE_MIN_DELAY_S = 0.5

# Total wall-clock budget for one request, by latency class. Without it the
# ladder is unbounded: max_attempts candidates x retries_per_provider x
# timeout_s is ~16 minutes of a client holding a socket open, and every
# rung of the ladder is spent on a request nobody is waiting for any more.
DEADLINE_S = {
    "interactive": 20.0,
    "code_completion": 12.0,
    "batch": 300.0,
    "reasoning": 90.0,
}
DEFAULT_DEADLINE_S = 30.0
# Below this there is no point starting another attempt.
MIN_SLICE_S = 0.75
# Share of the remaining budget a single attempt may spend while lower rungs
# of the ladder are still ahead. Letting the first candidate use the whole
# budget means the local fallback — the rung that always answers — never
# gets its turn, and the client gets a 502 instead of a slightly worse
# answer. The last candidate gets whatever is left.
ATTEMPT_SHARE = 0.6


class _StreamUsageTracker:
    """Incrementally read usage from arbitrarily chunked SSE bytes.

    Also taps the answer text (OpenAI-compat `choices[].delta.content`)
    so a completed stream can be verified like a regular answer instead
    of counted as a success for merely arriving. Anything that does not
    look like chat deltas leaves `saw_chat_shape` false, and the stream
    keeps the old treatment: delivered, but not quality evidence.
    """

    # Enough for any honest answer; a runaway stream must not grow
    # memory without a bound.
    MAX_TAPPED_CHARS = 512_000

    def __init__(self) -> None:
        self._buffer = b""
        self.body: dict[str, Any] | None = None
        self._parts: list[str] = []
        self._tapped_chars = 0
        self.text_chars = 0
        self.truncated_text = False
        self.finish_reason: str | None = None
        self.tool_deltas = 0
        self.saw_chat_shape = False
        self.interrupted = False

    @property
    def text(self) -> str:
        return "".join(self._parts)

    def feed(self, chunk: bytes) -> None:
        self._buffer += chunk
        lines = self._buffer.split(b"\n")
        self._buffer = lines.pop()
        for line in lines:
            self._parse_line(line.rstrip(b"\r"))

    def finish(self) -> None:
        if self._buffer:
            self._parse_line(self._buffer.rstrip(b"\r"))
            self._buffer = b""

    def _parse_line(self, line: bytes) -> None:
        if not line.startswith(b"data:"):
            return
        raw = line[5:].strip()
        if not raw or raw == b"[DONE]":
            return
        try:
            body = json.loads(raw)
        except (TypeError, ValueError):
            return
        if isinstance(body, dict) and body.get("error"):
            self.interrupted = True
        if isinstance(body, dict) and isinstance(body.get("usage"), dict):
            self.body = body
        choices = body.get("choices") if isinstance(body, dict) else None
        if not isinstance(choices, list) or not choices:
            return
        first = choices[0]
        if not isinstance(first, dict):
            return
        delta = first.get("delta")
        if not isinstance(delta, dict):
            if isinstance(first.get("message"), dict):
                self.saw_chat_shape = True
            return
        self.saw_chat_shape = True
        if isinstance(first.get("finish_reason"), str):
            self.finish_reason = first["finish_reason"]
        piece = delta.get("content")
        if isinstance(piece, str) and piece:
            self.text_chars += len(piece)
            if not self.truncated_text:
                room = self.MAX_TAPPED_CHARS - self._tapped_chars
                if len(piece) <= room:
                    self._parts.append(piece)
                    self._tapped_chars += len(piece)
                else:
                    self._parts.append(piece[:room])
                    self._tapped_chars += room
                    self.truncated_text = True
        calls = delta.get("tool_calls")
        if isinstance(calls, list):
            self.tool_deltas += len(calls)


def _backend_of(o: Offering) -> str:
    if "ollama" in o.provider.lower():
        return "ollama"
    if "mlx" in o.provider.lower():
        return "mlx"
    return "cloud" if not o.is_local else "local"


def _detect_modality(req: ChatRequest) -> tuple[str, int, float, int | None]:
    """Detect modality from ChatRequest messages."""
    image_count = 0
    audio_duration_s = 0.0
    has_audio = False
    has_video = False
    for m in req.messages:
        if isinstance(m.content, list):
            for part in m.content:
                if isinstance(part, dict):
                    t = part.get("type")
                    if t in ("image_url", "image"):
                        image_count += 1
                    elif t in ("audio", "input_audio"):
                        has_audio = True
                    elif t == "video":
                        has_video = True
    if image_count and (has_audio or has_video):
        return "mixed", image_count, audio_duration_s, None
    if image_count:
        return "image", image_count, audio_duration_s, None
    if has_audio:
        return "audio", image_count, audio_duration_s, None
    if has_video:
        return "video", image_count, audio_duration_s, None
    return "text", 0, 0.0, None


def step_reason(err: ProviderError | None) -> str:
    """Why a rung refused, in words a person reads in the route ladder."""
    if err is None:
        return "no answer"
    s = err.status
    if s == 429:
        return "rate limited"
    if s in (408, 504):
        return "timeout"
    if s in (401, 403):
        return "auth refused"
    if s == 404:
        return "model not found"
    if s == 402:
        return "payment required"
    if s >= 500:
        return f"server error {s}"
    return (err.message or f"error {s}").strip()[:80]


def add_step(meta: RouterMeta | None, key: str, ok: bool, reason: str, status: int, ms: int) -> None:
    if meta is not None:
        meta.ladder.append({"key": key, "ok": ok, "reason": reason, "status": status, "ms": ms})


class Attempt:
    """The result of an attempt: either an answer or an error. Only FATAL
    escapes upward — the ladder must digest the rest."""

    __slots__ = ("response", "error", "offering", "key_index")

    def __init__(
        self,
        response: ChatResponse | None = None,
        error: ProviderError | None = None,
        offering: Offering | None = None,
        key_index: int = 0,
    ):
        self.response = response
        self.error = error
        self.offering = offering
        self.key_index = key_index

    @property
    def ok(self) -> bool:
        return self.response is not None


class Executor:
    def __init__(
        self,
        adapter: OpenAICompatAdapter,
        ledger: Ledger,
        breaker: CircuitBreaker,
        telemetry: Telemetry,
        *,
        verifier: Verifier | None = None,
        max_attempts: int = 4,
        timeout_s: float = 120.0,
        retries_per_provider: int = 2,
        bandit: Bandit | None = None,
        hedge_budget: float = 0.05,
        enable_hedging: bool = True,
        enable_exploration: bool = False,
        explore_rate: float = 0.10,
        latency: LatencyTracker | None = None,
        rate_governor: RateGovernor | None = None,
        inflight: dict[str, int] | None = None,
        deadlines: dict[str, float] | None = None,
        hedge_window_s: float = 300.0,
        triggers: Any | None = None,
        neighbors: Any | None = None,
        enable_shadow: bool = True,
        shadow_budget: float = 0.05,
        shadow_timeout_s: float = 30.0,
        registry: Any | None = None,
    ):
        self.adapter = adapter
        self.registry = registry
        self.ledger = ledger
        self.breaker = breaker
        self.telemetry = telemetry
        self.bandit = bandit
        self.latency = latency or LatencyTracker()
        self.rate_governor = rate_governor or RateGovernor(ledger)
        self.inflight = inflight if inflight is not None else {}
        self.deadlines = deadlines or dict(DEADLINE_S)
        # ProbeTriggers, if the control plane is running. A run of server
        # errors is worth re-measuring now rather than at the next daily
        # probe, by which time the model may be long gone.
        self.triggers = triggers
        self._error_runs: dict[str, int] = {}
        # Counterfactual evidence goes straight into the neighbourhood:
        # it is the one consumer that can use "model X would have done
        # this on a query like that" without a training step.
        self.neighbors = neighbors
        self.enable_shadow = enable_shadow
        self.shadow_budget = shadow_budget
        self.shadow_timeout_s = shadow_timeout_s
        self.verifier = verifier or Verifier()
        self.max_attempts = max_attempts
        self.timeout_s = timeout_s
        self.retries_per_provider = retries_per_provider
        self.enable_hedging = enable_hedging
        self.hedge_budget = hedge_budget
        self.enable_exploration = enable_exploration
        self.explore_rate = explore_rate
        self._slots: dict[str, asyncio.Semaphore] = {}
        self._counters = {
            "requests": 0,
            "hedges": 0,
            "billed": 0,
            "deadline_exceeded": 0,
            "explorations": 0,
            "shadows": 0,
        }
        # Fire-and-forget exploration tasks: asyncio only holds a weak
        # reference, so without this set they can be collected mid-flight.
        self._background: set[asyncio.Task] = set()
        # Sliding window for the hedge budget — see _hedge_allowed().
        self.hedge_window_s = hedge_window_s
        self._req_times: deque[float] = deque()
        self._hedge_times: deque[float] = deque()

    # ------------------------------------------------------------ deadline
    def budget_for(self, req: ChatRequest, factor: float = 1.0) -> float:
        """The wall-clock budget, scaled by what a wrong answer costs.

        It is worth waiting longer for an answer that will be acted on,
        and not worth it for one that will be glanced at.
        """
        base = self.deadlines.get(
            req.profile or "", self.deadlines.get(req.latency_class, DEFAULT_DEADLINE_S)
        )
        budget = max(MIN_SLICE_S * 2, base * max(0.25, factor))
        if req.deadline_s is not None:
            # The caller's own limit: no answer is worth more to it than
            # this, so the ladder must not spend more.
            budget = min(budget, max(MIN_SLICE_S * 2, req.deadline_s))
        return budget

    # --------------------------------------------------------------- util
    ERROR_RUN_TRIGGER = 3

    def _note_error_run(self, o: Offering) -> None:
        """Three server errors in a row from one offering: ask for a probe.

        Not a breaker decision — that one is per provider and about
        admission. This is per model and about knowledge: the model may
        have been retired, or lost a capability, and only a canary can
        tell the difference from a bad afternoon.
        """
        n = self._error_runs.get(o.key, 0) + 1
        self._error_runs[o.key] = n
        if n >= self.ERROR_RUN_TRIGGER and self.triggers is not None:
            self.triggers.request(o.key, f"{n} consecutive errors")
            self._error_runs[o.key] = 0

    def _enter(self, o: Offering) -> None:
        self.inflight[o.key] = self.inflight.get(o.key, 0) + 1

    def _leave(self, o: Offering) -> None:
        n = self.inflight.get(o.key, 0) - 1
        if n > 0:
            self.inflight[o.key] = n
        else:
            self.inflight.pop(o.key, None)

    def _account(
        self, o: Offering, est: int, body: dict[str, Any], key_index: int
    ) -> Usage:
        pt, ct, total, _, measured = self._usage_details(o, body)
        self.ledger.commit(o, est, total if measured else est, key_index)
        self._check_billed(o, body)
        return Usage(
            prompt_tokens=pt or 0,
            completion_tokens=ct or 0,
            total_tokens=total,
        )

    def _check_billed(self, o: Offering, body: dict[str, Any]) -> None:
        """The last line of wallet defense."""
        if o.unbillable:
            return
        cost = pricing.billed_cost(body)
        if cost is None or cost <= 0:
            return
        verdict = pricing.Verdict(
            pricing.Cost.PAID, pricing.Source.BILLED, f"billed {cost:g}"
        )
        self._counters["billed"] = self._counters.get("billed", 0) + 1
        if o.set_pricing(verdict):
            log.error(
                "PAID: %s billed %g — model marked paid and excluded from selection",
                o.key,
                cost,
            )

    @staticmethod
    def _usage_details(
        o: Offering, body: dict[str, Any]
    ) -> tuple[int | None, int | None, int, float | None, bool]:
        usage = body.get("usage")
        measured = isinstance(usage, dict) and any(
            key in usage
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        )
        prompt_tokens = (
            int(usage["prompt_tokens"])
            if measured and usage.get("prompt_tokens") is not None
            else None
        )
        completion_tokens = (
            int(usage["completion_tokens"])
            if measured and usage.get("completion_tokens") is not None
            else None
        )
        split_total = (prompt_tokens or 0) + (completion_tokens or 0)
        total_tokens = (
            int(usage["total_tokens"])
            if measured and usage.get("total_tokens") is not None
            else split_total
        )
        billed = 0.0 if o.unbillable else pricing.billed_cost(body)
        # The bill when the provider sent one; else tokens × list price
        # (Groq and Meta send no bill) — None only when no price is known.
        actual_cost = (
            billed
            if billed is not None
            else o.estimate_cost(prompt_tokens, completion_tokens)
        )
        return prompt_tokens, completion_tokens, total_tokens, actual_cost, measured

    def _slice(self, deadline: float | None, share: float) -> float:
        """How long this attempt may run: a share of what is left, so the
        rungs below it still have a budget to run in."""
        left = self._left(deadline)
        if left == float("inf"):
            return self.timeout_s
        return min(self.timeout_s, max(0.0, left * share))

    @staticmethod
    def _left(deadline: float | None) -> float:
        """Seconds of budget left. No deadline means the old unbounded
        behaviour, kept for embedded callers and the batch worker."""
        if deadline is None:
            return float("inf")
        return deadline - time.monotonic()

    async def _backoff(self, attempt: int, deadline: float | None = None) -> None:
        delay = min(8.0, 0.4 * (2**attempt)) * (0.5 + random.random())
        # Sleeping past the deadline burns the budget the retry needs.
        delay = min(delay, max(0.0, self._left(deadline) - MIN_SLICE_S))
        if delay > 0:
            await asyncio.sleep(delay)

    def _slot(self, o: Offering) -> asyncio.Semaphore | None:
        """A parallelism limiter. For mlx-lm this is not tuning: two
        heavy generations at once contend for Mac Studio memory."""
        if not o.concurrency:
            return None
        sem = self._slots.get(o.key)
        if sem is None:
            sem = asyncio.Semaphore(o.concurrency)
            self._slots[o.key] = sem
        return sem

    # ------------------------------------------------------------- attempt
    async def _call(
        self,
        o: Offering,
        req: ChatRequest,
        profile: RequestProfile,
        key_index: int,
        *,
        meta: RouterMeta | None = None,
        routing_source: str | None = None,
        is_exploration: bool = False,
        attempt_no: int = 1,
        timeout: float | None = None,
    ) -> Attempt:
        """One provider call with reservation, accounting and attempt logging."""
        est = profile.est_total_tokens
        call_timeout = self.timeout_s if timeout is None else max(0.1, timeout)
        # The half-open probe token is taken HERE, at the real call — not
        # while planning. It is released on every path below.
        probe = self.breaker.acquire_probe(o.provider)
        if CircuitBreaker.probe_lost_race(probe):
            return Attempt(
                error=ProviderError(
                    Verdict.SWITCH, 503, "circuit open (probe in flight)", 5.0
                ),
                offering=o,
                key_index=key_index,
            )
        if not self.ledger.reserve(o, est, key_index):
            # A shared ledger refused: another replica took the last slot
            # between planning and calling. Skip without spending the
            # request — that refusal is exactly what it exists to prevent.
            self.breaker.release_probe(probe)
            return Attempt(
                error=ProviderError(
                    Verdict.SWITCH, 429, "quota taken by another replica", 5.0
                ),
                offering=o,
                key_index=key_index,
            )
        t0 = time.perf_counter()
        sem = self._slot(o)
        modality, img_cnt, aud_dur, vis_bud = _detect_modality(req)
        # Never fall back to session_id. attempt_log is keyed on
        # (request_id, attempt_no) and written with INSERT OR REPLACE, so
        # a session id shared by every request in a conversation makes
        # each one overwrite the last — silently destroying exactly the
        # rows the predictor is trained on.
        req_id = (meta.request_id if meta and meta.request_id else None) or (
            f"req_{uuid.uuid4().hex[:12]}"
        )
        if meta and not meta.request_id:
            meta.request_id = req_id
        src = routing_source or (
            meta.routing_source
            if meta and meta.routing_source
            else profile.classifier_source
        )
        backend = _backend_of(o)

        async def _do() -> dict[str, Any]:
            if sem is not None:
                async with sem:
                    return await self.adapter.complete(
                        o,
                        req,
                        call_timeout,
                        api_key=o.api_key_at(key_index),
                        idempotency_key=req.idempotency_key,
                    )
            return await self.adapter.complete(
                o,
                req,
                call_timeout,
                api_key=o.api_key_at(key_index),
                idempotency_key=req.idempotency_key,
            )

        self._enter(o)
        try:
            # The transport timeout is not enough to bound an attempt: it
            # applies per socket operation, so a provider dripping bytes
            # slowly can outlive any read timeout. The budget is enforced
            # here, where it is actually a deadline.
            body = await asyncio.wait_for(_do(), call_timeout)
            # Some OpenAI-compatible upstreams answer HTTP 200 without a
            # completion. Treat that as a failed candidate so the normal
            # fallback ladder can try another model.
            if not isinstance(body, dict) or not isinstance(body.get("choices"), list) or not body["choices"]:
                raise ProviderError(Verdict.SWITCH, 502, "upstream returned no choices")
        except (asyncio.TimeoutError, TimeoutError):
            self.ledger.commit(o, est, 0, key_index)
            self._leave(o)
            self.breaker.release_probe(probe)
            latency = (time.perf_counter() - t0) * 1000
            self.latency.observe(o.key, latency)
            self.telemetry.log_attempt(
                o.key,
                profile,
                ok=False,
                verdict=Verdict.RETRY.value,
                latency_ms=latency,
                key_index=key_index,
            )
            log.warning(
                "attempt %s[key%d] exceeded its %.1fs slice", o.key, key_index,
                call_timeout,
            )
            return Attempt(
                error=ProviderError(
                    Verdict.RETRY, 408, f"attempt exceeded {call_timeout:.1f}s", 1.0
                ),
                offering=o,
                key_index=key_index,
            )
        except asyncio.CancelledError:
            # A canceled hedge: return the quota, otherwise the losing
            # branch eats the limit while spending nothing.
            self.ledger.commit(o, est, 0, key_index)
            self.breaker.release_probe(probe)
            self._leave(o)
            raise
        except ProviderError as exc:
            self.ledger.commit(o, est, 0, key_index)
            self._leave(o)
            latency = (time.perf_counter() - t0) * 1000
            # A refusal is not a quality signal, so the bandit is not
            # touched here. A timeout IS a latency signal: the budget it
            # burned is exactly what the router needs to see.
            if exc.status in (408, 504):
                self.latency.observe(o.key, latency)
            if exc.status == 429:
                self.rate_governor.on_rate_limit(o, key_index)
            self.breaker.release_probe(probe)
            self.telemetry.log_attempt(
                o.key,
                profile,
                ok=False,
                verdict=exc.verdict.value,
                latency_ms=latency,
                key_index=key_index,
            )
            stat = (
                "rate_limited"
                if exc.status == 429
                else (
                    "timeout"
                    if exc.status == 408
                    else ("refused" if exc.status == 403 else "error")
                )
            )
            outcome, outcome_source, outcome_detail = map_outcome(
                False, status=stat, error_detail=exc.message
            )
            entry = AttemptLogEntry(
                request_id=req_id,
                attempt_no=attempt_no,
                ts=time.time(),
                embedding=profile.embedding,
                embedder_version=profile.embedder_version,
                l0_labels={
                    "task_type": profile.task_class,
                    "tier": profile.tier.value,
                    "complexity": profile.complexity,
                    "lang": profile.language,
                    "requires": [c.value for c in profile.required_caps],
                },
                l1_prediction=getattr(meta, "l1_prediction", None) if meta else None,
                input_tokens=est,
                modality=modality,
                image_count=img_cnt,
                audio_duration_s=aud_dur,
                vision_token_budget=vis_bud,
                provider=o.provider,
                backend=backend,
                model=o.model_id,
                model_version=getattr(o, "model_version", "") or "",
                tier=profile.tier.value,
                thinking_mode=bool(getattr(req, "thinking_mode", False)),
                routing_source=src,
                is_exploration=is_exploration,
                quota_remaining_pct=100.0,
                quota_window_reset_in_s=0,
                quota_binding_limit="requests",
                status=stat,
                error_class=type(exc).__name__,
                latency_ms=int(latency),
                ttft_ms=0,
                output_tokens=0,
                reasoning_tokens=None,
                peak_memory_mb=None,
                is_final=False,
                outcome=outcome,
                outcome_source=outcome_source,
                outcome_detail=outcome_detail,
                arm=meta.arm if meta else "",
            )
            self.telemetry.log_attempt_row(entry)
            log.warning("attempt %s[key%d] failed: %s", o.key, key_index, exc)
            return Attempt(error=exc, offering=o, key_index=key_index)

        self._leave(o)
        usage = self._account(o, est, body, key_index)
        prompt_tokens, completion_tokens, _, actual_cost, usage_measured = (
            self._usage_details(o, body)
        )
        self.breaker.on_success(o.provider)  # also clears the probe token
        self.rate_governor.on_success(o, key_index)
        self._error_runs.pop(o.key, None)
        latency = (time.perf_counter() - t0) * 1000
        self.latency.observe(o.key, latency)
        self.telemetry.log_attempt(
            o.key,
            profile,
            ok=True,
            verdict="ok",
            latency_ms=latency,
            tokens=usage.total_tokens,
            key_index=key_index,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            actual_cost_usd=actual_cost,
            usage_measured=usage_measured,
        )

        v_ok, v_reason = (
            self.verifier.verify(req, profile, body) if self.verifier else (True, "")
        )
        # The reward is the verifier's verdict, not the HTTP status. A 200
        # carrying malformed JSON or truncated code is not a success, and
        # rewarding it teaches the bandit to prefer exactly that model.
        reward, weight = quality_signal(req, body, v_ok, v_reason)
        if reward is not None:
            if self.bandit is not None:
                self.bandit.update(profile.learn_class, o.key, reward, weight=weight)
            if self.neighbors is not None and profile.embedding is not None:
                self.neighbors.add(profile.embedding, o.key, reward, weight=weight, embedding_version=profile.embedder_version)
        outcome, outcome_source, outcome_detail = map_outcome(
            v_ok, v_reason, status="ok"
        )
        outcome_detail["quality_reward"] = reward
        outcome_detail["quality_weight"] = weight
        stat = "truncated" if v_reason == "truncated" else ("ok" if v_ok else "error")
        usage_body = body.get("usage") or {}
        completion_details = usage_body.get("completion_tokens_details") or {}
        reasoning_tokens = completion_details.get("reasoning_tokens")
        entry = AttemptLogEntry(
            request_id=req_id,
            attempt_no=attempt_no,
            ts=time.time(),
            embedding=profile.embedding,
            embedder_version=profile.embedder_version,
            l0_labels={
                "task_type": profile.task_class,
                "tier": profile.tier.value,
                "complexity": profile.complexity,
                "lang": profile.language,
                "requires": [c.value for c in profile.required_caps],
            },
            l1_prediction=getattr(meta, "l1_prediction", None) if meta else None,
            input_tokens=usage.prompt_tokens,
            modality=modality,
            image_count=img_cnt,
            audio_duration_s=aud_dur,
            vision_token_budget=vis_bud,
            provider=o.provider,
            backend=backend,
            model=o.model_id,
            model_version=getattr(o, "model_version", "") or "",
            tier=profile.tier.value,
            thinking_mode=bool(getattr(req, "thinking_mode", False)),
            routing_source=src,
            is_exploration=is_exploration,
            quota_remaining_pct=100.0,
            quota_window_reset_in_s=0,
            quota_binding_limit="requests",
            status=stat,
            error_class="",
            latency_ms=int(latency),
            ttft_ms=int(getattr(o, "ttft_p50_ms", 0) or 0),
            output_tokens=usage.completion_tokens,
            reasoning_tokens=reasoning_tokens,
            peak_memory_mb=None,
            is_final=True,
            outcome=outcome,
            outcome_source=outcome_source,
            outcome_detail=outcome_detail,
            arm=meta.arm if meta else "",
        )
        self.telemetry.log_attempt_row(entry)

        log.debug(
            "attempt %s[key%d] ok tokens=%d %.0fms",
            o.key,
            key_index,
            usage.total_tokens,
            latency,
        )
        resp = ChatResponse(
            id=body.get("id") or f"chatcmpl-{uuid.uuid4().hex[:20]}",
            model=o.key,
            choices=body.get("choices", []),
            usage=usage,
            router=RouterMeta(
                cost_usd=actual_cost,
                billing=o.billing(),
                reasoning_tokens=reasoning_tokens,
            ),
        )
        return Attempt(response=resp, offering=o, key_index=key_index)

    async def _try_candidate(
        self,
        cand: Candidate,
        req: ChatRequest,
        profile: RequestProfile,
        backup: Candidate | None = None,
        meta: RouterMeta | None = None,
        deadline: float | None = None,
        share: float = 1.0,
    ) -> Attempt:
        """A whole candidate: retries on 5xx and key rotation on 429."""
        o = cand.offering
        est = profile.est_total_tokens
        last: Attempt | None = None
        tried: set[int] = set()
        first_call = True

        for _ in range(max(1, o.key_count)):
            if self._left(deadline) < MIN_SLICE_S:
                break
            key_index = self.ledger.pick_key(o, est)
            if key_index is None or key_index in tried:
                # No free keys left: down the ladder.
                break
            tried.add(key_index)

            for attempt in range(self.retries_per_provider):
                slice_s = self._slice(deadline, share)
                if slice_s < MIN_SLICE_S:
                    self._counters["deadline_exceeded"] += 1
                    return last or Attempt(
                        error=ProviderError(
                            Verdict.SWITCH, 504, "request deadline exceeded", 1.0
                        ),
                        offering=o,
                    )
                att_no = (meta.attempts if meta else 1) or 1
                if first_call and backup is not None and self._hedge_allowed(req):
                    res = await self._call_with_hedge(
                        o,
                        req,
                        profile,
                        key_index,
                        backup,
                        meta,
                        attempt_no=att_no,
                        timeout=slice_s,
                    )
                else:
                    res = await self._call(
                        o,
                        req,
                        profile,
                        key_index,
                        meta=meta,
                        attempt_no=att_no,
                        timeout=slice_s,
                    )
                first_call = False
                if res.ok:
                    return res
                last = res
                exc = res.error
                if exc is None:
                    break

                if exc.verdict is Verdict.FATAL:
                    return res
                if exc.verdict is Verdict.SWITCH:
                    # 429 / auth / retired model. The ledger blocks this key
                    # for as long as the provider asked; the breaker is NOT
                    # touched — being rate limited is not being unhealthy,
                    # and counting it here used to open a live provider
                    # after four refusals.
                    self._refused(o, exc, key_index)
                    break  # this key is out — try the next
                # RETRY: 5xx, timeouts, connection errors. Health signal.
                self.breaker.on_failure(o.provider)
                self._note_error_run(o)
                if exc.status == 408:
                    # It did not fail, it ran out of its slice. Retrying
                    # the provider that already proved too slow spends the
                    # ladder's remaining budget on the least likely rung —
                    # a 5xx is worth another go, "you were slow" is not.
                    break
                if attempt + 1 < self.retries_per_provider:
                    await self._backoff(attempt, deadline)
        return last or Attempt(
            error=ProviderError(Verdict.SWITCH, 429, "quota exhausted", 60.0),
            offering=o,
        )

    def _refused(self, o: Offering, exc: ProviderError, key_index: int) -> None:
        """A SWITCH refusal: keep the refused offering — and whatever else
        the refusal covers — out of the ladder for as long as it holds,
        instead of paying a rung for the same answer on every request."""
        self.ledger.penalize(o, exc.retry_after_s, key_index)
        if self.registry is None:
            return
        if exc.scope == "account":
            for other in self.registry.find_by_provider(o.provider):
                if other.key == o.key:
                    continue
                for index in range(other.key_count):
                    if other.api_key_at(index) == o.api_key_at(key_index):
                        self.ledger.penalize(other, exc.retry_after_s, index)
        if exc.scope == "free_tier":
            for other in self.registry.find_by_provider(o.provider):
                if other.key != o.key and other.model_id.endswith(":free"):
                    self.ledger.penalize(other, exc.retry_after_s, key_index)
        if exc.status == 410:
            # Gone is the provider's own word that the model was retired —
            # not a blip. Out of the pool now; the daily resurrection probe
            # brings it back if it ever answers again.
            self.registry.transition(o.key, "quarantine", "410 gone")

    # -------------------------------------------------------------- hedge
    @staticmethod
    async def _cancel(tasks) -> None:
        """Cancel the losing branches and WAIT for the cancellation."""
        tasks = [t for t in tasks if not t.done()]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=2.0)

    def _hedge_delay(self, o: Offering) -> float:
        ttft = self.latency.get(o.key, o.ttft_p50_ms) or o.ttft_p50_ms
        return max(HEDGE_MIN_DELAY_S, ttft * HEDGE_TTFT_FACTOR / 1000.0)

    def _hedge_allowed(self, req: ChatRequest) -> bool:
        """A hedge is a second quota spend. Allowed for interactive and
        only within budget: 5% of requests, no more.

        Measured over a sliding window, not over the life of the process.
        A router that has been up for a week accumulates so many requests
        in the denominator that the ratio stops moving: a burst of hedges
        right now barely dents it, and the budget silently stops being a
        budget.
        """
        if not self.enable_hedging or req.latency_class != "interactive":
            return False
        now = time.monotonic()
        cutoff = now - self.hedge_window_s
        while self._req_times and self._req_times[0] < cutoff:
            self._req_times.popleft()
        while self._hedge_times and self._hedge_times[0] < cutoff:
            self._hedge_times.popleft()
        done = len(self._req_times)
        if done < 20:  # too early to judge the share
            return not self._hedge_times
        return len(self._hedge_times) / done < self.hedge_budget

    async def _call_with_hedge(
        self,
        o: Offering,
        req: ChatRequest,
        profile: RequestProfile,
        key_index: int,
        backup: Candidate,
        meta: RouterMeta | None,
        attempt_no: int = 1,
        timeout: float | None = None,
    ) -> Attempt:
        """The first call of a candidate against a backup: the first to
        answer wins, the loser is canceled and returns the quota."""
        primary = asyncio.create_task(
            self._call(
                o,
                req,
                profile,
                key_index,
                meta=meta,
                routing_source="l0",
                attempt_no=attempt_no,
                timeout=timeout,
            )
        )
        delay = self._hedge_delay(o)
        done, _ = await asyncio.wait({primary}, timeout=delay)
        if primary in done:
            return primary.result()

        self._counters["hedges"] += 1
        self._hedge_times.append(time.monotonic())
        log.info(
            "HEDGE %s silent > %.1fs → in parallel %s",
            o.key,
            delay,
            backup.offering.key,
        )
        hedge = asyncio.create_task(
            self._call(
                backup.offering,
                req,
                profile,
                0,
                meta=meta,
                routing_source="hedge",
                attempt_no=attempt_no + 1,
                timeout=timeout,
            )
        )
        pending = {primary, hedge}
        last: Attempt | None = None
        while pending:
            done, pending = await asyncio.wait(
                pending, return_when=asyncio.FIRST_COMPLETED
            )
            for finished in done:
                res = finished.result()
                if res.ok:
                    await self._cancel(pending)
                    if finished is hedge and meta is not None:
                        meta.hedged = True
                        meta.fallback_path.append(backup.offering.key)
                    return res
                last = res
        return last or Attempt(offering=o, key_index=key_index)

    async def shadow(
        self,
        cand: Candidate,
        req: ChatRequest,
        profile: RequestProfile,
    ) -> None:
        """Ask a second model the same question, and keep only the answer's
        verdict.

        This is the counterfactual the router otherwise never sees. Every
        outcome it learns from is the outcome of the model it chose;
        nothing says what the model it passed over would have done, which
        is the standard bias of learning from your own policy.

        Duplicating live requests to fix that was tried and removed: it
        cost 10% of the free-tier quota and the user waited for nothing.
        So shadows run only where the second call is genuinely free to the
        user — a cache hit that already has its answer, or a batch job
        that nobody is waiting on — and only while the shadowed
        offering's quota is not under pressure.
        """
        o = cand.offering
        if self.ledger.pressure(o) > 0.4:
            return
        key_index = self.ledger.pick_key(o, profile.est_total_tokens)
        if key_index is None:
            return
        self._counters["shadows"] += 1
        try:
            await self._call(
                o,
                req,
                profile,
                key_index,
                routing_source="shadow",
                is_exploration=True,
                attempt_no=98,
                timeout=self.shadow_timeout_s,
            )
        except Exception as exc:  # noqa: BLE001 — a shadow must never surface
            log.debug("shadow call failed: %s", exc)
            return
        # _call records evidence for this offering exactly once, just as
        # it does for foreground attempts.

    def spawn_shadow(
        self, cand: Candidate, req: ChatRequest, profile: RequestProfile
    ) -> bool:
        """Fire a shadow in the background, within budget."""
        if not self.enable_shadow or self.neighbors is None:
            return False
        done = max(1, self._counters["requests"])
        if self._counters["shadows"] / done >= self.shadow_budget:
            return False
        task = asyncio.create_task(self.shadow(cand, req, profile))
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return True

    async def _run_exploration(
        self, cand: Candidate, req: ChatRequest, profile: RequestProfile, req_id: str
    ) -> None:
        """Background exploration call to record stats without affecting user response."""
        try:
            o = cand.offering
            est = profile.est_total_tokens
            key_index = self.ledger.pick_key(o, est)
            if key_index is None:
                return
            await self._call(
                o,
                req,
                profile,
                key_index,
                routing_source="explore",
                is_exploration=True,
                attempt_no=99,
            )
        except Exception as exc:  # noqa: BLE001
            log.debug("exploration call failed: %s", exc)

    # ------------------------------------------------------------ execute
    async def execute(
        self,
        req: ChatRequest,
        profile: RequestProfile,
        plan: list[Candidate],
        meta: RouterMeta,
    ) -> ChatResponse:
        if not plan:
            raise RouterError(
                "no available candidates: check keys, quotas and the privacy filter",
                503,
                meta,
            )

        started = time.perf_counter()
        self._counters["requests"] += 1
        self._req_times.append(time.monotonic())
        candidates = plan[: self.max_attempts]
        last: ProviderError | None = None
        # One budget for the whole ladder, not per attempt. Descending the
        # ladder must never take longer than the answer is worth.
        budget = self.budget_for(req, float(meta.policy.get("deadline_factor", 1.0)))
        deadline = time.monotonic() + budget
        meta.deadline_s = round(budget, 1)

        out_of_time = False
        for i, cand in enumerate(candidates):
            is_local = cand.offering.is_local
            if not is_local and self._left(deadline) < MIN_SLICE_S:
                if not out_of_time:
                    out_of_time = True
                    self._counters["deadline_exceeded"] += 1
                    log.warning(
                        "DEADLINE %.1fs exhausted after %d attempts (path %s); "
                        "skipping to the local tail",
                        budget,
                        meta.attempts,
                        ">".join(meta.fallback_path),
                    )
                # The deadline bounds the cloud descent, not the answer: the
                # local tail below still runs, or the client gets a 502 that
                # a model on this machine could have prevented.
                continue
            meta.attempts += 1
            meta.fallback_path.append(cand.offering.key)
            step_t0 = time.perf_counter()
            backup = candidates[i + 1] if i + 1 < len(candidates) else None
            # The last candidate may use everything that is left; the ones
            # before it must leave room for it.
            is_last = i == len(candidates) - 1
            res = await self._try_candidate(
                cand,
                req,
                profile,
                None if is_local else backup,
                meta,
                # Last resort: no deadline, only the per-call timeout.
                deadline=None if is_local else deadline,
                share=1.0 if is_last else ATTEMPT_SHARE,
            )

            step_ms = int((time.perf_counter() - step_t0) * 1000)
            if res.ok and res.response is not None:
                o = res.offering or cand.offering
                if o.key != cand.offering.key:
                    add_step(meta, cand.offering.key, False, "slow — backup answered first", 0, step_ms)
                add_step(meta, o.key, True, "", 200, step_ms)
                meta.provider = o.provider
                meta.model = o.model_id
                meta.key_index = res.key_index
                meta.latency_ms = int((time.perf_counter() - started) * 1000)
                got = res.response.router
                meta.cost_usd, meta.billing = got.cost_usd, got.billing
                meta.reasoning_tokens = got.reasoning_tokens
                res.response.router = meta
                res.response.model = o.key

                # Exploration by duplicate call is off by default now: the
                # router samples the bandit posterior when it selects, so
                # exploration happens inside the choice instead of costing a
                # second call. When it is switched back on it must at least
                # not run while the alternative's quota is under pressure.
                if (
                    self.enable_exploration
                    and random.random() < self.explore_rate
                    and len(plan) > 1
                ):
                    alt_candidates = [
                        c
                        for c in plan
                        if c.offering.key != o.key
                        and self.ledger.pressure(c.offering) < 0.5
                    ]
                    if alt_candidates:
                        chosen_alt = random.choice(alt_candidates)
                        self._counters["explorations"] += 1
                        task = asyncio.create_task(
                            self._run_exploration(
                                chosen_alt, req, profile, meta.request_id or ""
                            )
                        )
                        # asyncio keeps only a weak reference to a bare task.
                        self._background.add(task)
                        task.add_done_callback(self._background.discard)

                return res.response

            last = res.error
            add_step(meta, cand.offering.key, False, step_reason(last), last.status if last else 0, step_ms)
            if last is not None and last.verdict is Verdict.FATAL:
                # An invalid request: the ladder will not save it, a body
                # fix will.
                raise RouterError(last.message, last.status, meta)

        raise RouterError(
            f"all candidates refused ({meta.attempts} attempts); "
            f"last error: {last}",
            502,
            meta,
        )

    # ------------------------------------------------------------- stream
    async def draft(self, req: ChatRequest, profile: RequestProfile,
                    candidate: Candidate, meta: RouterMeta) -> str:
        """A draft stays private until complete, so a broken stream can be replaced."""
        tracker = _StreamUsageTracker()
        async for _ in self.stream(req, profile, [candidate], meta, capture=tracker):
            pass
        if tracker.interrupted or tracker.truncated_text or not meta.ladder or not meta.ladder[-1]["ok"]:
            return ""
        return tracker.text

    async def stream(
        self,
        req: ChatRequest,
        profile: RequestProfile,
        plan: list[Candidate],
        meta: RouterMeta,
        *, capture: _StreamUsageTracker | None = None,
    ) -> AsyncIterator[bytes]:
        """Fallback is possible only before the first byte sent to the
        client. After it, the stream belongs to the chosen provider.

        So the switch decision is made by a TTFT timeout: a silent
        provider is dropped before it delivered the first chunk.
        """
        if not plan:
            raise RouterError(
                "no available candidates: check keys, quotas and the privacy filter",
                503,
                meta,
            )

        last: ProviderError | None = None
        for cand in plan[: self.max_attempts]:
            o = cand.offering
            est = profile.est_total_tokens
            key_index = self.ledger.pick_key(o, est)
            if key_index is None:
                continue
            meta.attempts += 1
            meta.fallback_path.append(o.key)
            if not self.ledger.reserve(o, est, key_index):
                add_step(meta, o.key, False, "quota taken by another replica", 429, 0)
                continue  # another replica took the last slot
            first_byte_sent = False
            ttft_budget = self.timeout_s if o.is_local else max(25.0, self._hedge_delay(o) * 5)
            t0 = time.perf_counter()
            ttft_ms = 0
            try:
                usage_tracker = capture or _StreamUsageTracker()
                stream = self.adapter.stream(
                    o,
                    req,
                    self.timeout_s,
                    api_key=o.api_key_at(key_index),
                    idempotency_key=req.idempotency_key,
                )
                agen = stream.__aiter__()
                while True:
                    # Before the first byte, wait no longer than the
                    # TTFT budget: after it switching is impossible, so
                    # decide now.
                    timeout = ttft_budget if not first_byte_sent else None
                    try:
                        chunk = await asyncio.wait_for(agen.__anext__(), timeout)
                    except StopAsyncIteration:
                        break
                    except (asyncio.TimeoutError, TimeoutError) as exc:
                        raise ProviderError(
                            Verdict.RETRY,
                            408,
                            f"no first chunk within {ttft_budget:.1f}s",
                            1.0,
                        ) from exc
                    if not first_byte_sent:
                        first_byte_sent = True
                        meta.provider, meta.model = o.provider, o.model_id
                        meta.key_index = key_index
                        self.breaker.on_success(o.provider)
                        self.rate_governor.on_success(o, key_index)
                        # TTFT measured for real — the streaming path is the
                        # only place where it can be.
                        ttft_ms = int((time.perf_counter() - t0) * 1000)
                        meta.ttft_ms = ttft_ms
                        self.latency.observe(o.key, ttft_ms)
                        log.debug(
                            "stream %s ttft=%.0fms",
                            o.key,
                            (time.perf_counter() - t0) * 1000,
                        )
                    usage_tracker.feed(chunk)
                    yield chunk
                usage_tracker.finish()
                usage_body = usage_tracker.body or {}
                (
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    actual_cost,
                    usage_measured,
                ) = self._usage_details(o, usage_body)
                if usage_body:
                    self._check_billed(o, usage_body)
                details = (usage_body.get("usage") or {}).get("completion_tokens_details") or {}
                meta.reasoning_tokens = details.get("reasoning_tokens")
                meta.cost_usd, meta.billing = actual_cost, o.billing()
                meta.latency_ms = int((time.perf_counter() - t0) * 1000)
                add_step(meta, o.key, True, "", 200, meta.latency_ms)
                self.ledger.commit(
                    o, est, total_tokens if usage_measured else est, key_index
                )
                # A completed stream used to count as a success for merely
                # arriving. The tracker tapped the answer text, so verify
                # it like a regular answer: empty and truncated streams
                # are failures, not quality evidence for anyone.
                stream_body: dict[str, Any] | None = None
                if usage_tracker.saw_chat_shape and self.verifier is not None:
                    stream_body = {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": usage_tracker.text,
                                },
                                "finish_reason": usage_tracker.finish_reason or "stop",
                            }
                        ],
                    }
                    if usage_body:
                        stream_body["usage"] = usage_body
                    v_ok, v_reason = self.verifier.verify(req, profile, stream_body)
                else:
                    v_ok, v_reason = (True, "") if self.verifier is None else (True, "unverified_shape")
                if stream_body is not None:
                    reward, weight = quality_signal(req, stream_body, v_ok, v_reason)
                    if reward is not None:
                        if self.bandit is not None:
                            self.bandit.update(
                                profile.learn_class, o.key, reward, weight=weight
                            )
                        if self.neighbors is not None and profile.embedding is not None:
                            self.neighbors.add(
                                profile.embedding, o.key, reward, weight=weight,
                                embedding_version=profile.embedder_version,
                            )
                else:
                    reward, weight = None, 0.0
                outcome, outcome_source, outcome_detail = map_outcome(
                    v_ok, v_reason if v_reason != "unverified_shape" else "", status="ok"
                )
                outcome_detail["quality_reward"] = reward
                outcome_detail["quality_weight"] = weight
                outcome_detail["stream"] = True
                if usage_tracker.truncated_text:
                    outcome_detail["tap_truncated"] = True
                self.telemetry.log_attempt(
                    o.key,
                    profile,
                    ok=v_ok,
                    verdict="ok_stream" if v_ok else v_reason,
                    tokens=total_tokens,
                    key_index=key_index,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    actual_cost_usd=actual_cost,
                    usage_measured=usage_measured,
                )
                req_id = (meta.request_id if meta and meta.request_id else None) or (
                    f"req_{uuid.uuid4().hex[:12]}"
                )
                if meta and not meta.request_id:
                    meta.request_id = req_id
                modality, img_cnt, aud_dur, vis_bud = _detect_modality(req)
                self.telemetry.log_attempt_row(
                    AttemptLogEntry(
                        request_id=req_id,
                        attempt_no=(meta.attempts if meta else 1) or 1,
                        ts=time.time(),
                        embedding=profile.embedding,
                        embedder_version=profile.embedder_version,
                        l0_labels={
                            "task_type": profile.task_class,
                            "tier": profile.tier.value,
                            "complexity": profile.complexity,
                            "lang": profile.language,
                            "requires": [c.value for c in profile.required_caps],
                        },
                        l1_prediction=getattr(meta, "l1_prediction", None) if meta else None,
                        input_tokens=prompt_tokens or est,
                        modality=modality,
                        image_count=img_cnt,
                        audio_duration_s=aud_dur,
                        vision_token_budget=vis_bud,
                        provider=o.provider,
                        backend=_backend_of(o),
                        model=o.model_id,
                        model_version=getattr(o, "model_version", "") or "",
                        tier=profile.tier.value,
                        thinking_mode=bool(getattr(req, "thinking_mode", False)),
                        routing_source=(
                            meta.routing_source
                            if meta and meta.routing_source
                            else profile.classifier_source
                        ),
                        is_exploration=bool(getattr(meta, "is_exploration", False)),
                        quota_remaining_pct=100.0,
                        quota_window_reset_in_s=0,
                        quota_binding_limit="requests",
                        status="truncated" if v_reason == "truncated" else ("ok" if v_ok else "error"),
                        error_class="",
                        latency_ms=int((time.perf_counter() - t0) * 1000),
                        ttft_ms=ttft_ms,
                        output_tokens=completion_tokens,
                        reasoning_tokens=None,
                        peak_memory_mb=None,
                        is_final=True,
                        outcome=outcome,
                        outcome_source=outcome_source,
                        outcome_detail=outcome_detail,
                        arm=meta.arm if meta else "",
                    )
                )
                return
            except ProviderError as exc:
                last = exc
                add_step(meta, o.key, False, step_reason(exc), exc.status,
                         int((time.perf_counter() - t0) * 1000))
                self.ledger.commit(o, est, 0, key_index)
                if exc.verdict is Verdict.SWITCH:
                    self._refused(o, exc, key_index)
                    if exc.status == 429:
                        self.rate_governor.on_rate_limit(o, key_index)
                else:
                    self.breaker.on_failure(o.provider)
                if exc.status in (408, 504):
                    self.latency.observe(o.key, (time.perf_counter() - t0) * 1000)
                self.telemetry.log_attempt(
                    o.key,
                    profile,
                    ok=False,
                    verdict=exc.verdict.value,
                    key_index=key_index,
                )
                if first_byte_sent:
                    # Too late to switch — honestly break the stream.
                    yield b'data: {"error":"upstream interrupted"}\n\n'
                    return
                if exc.verdict is Verdict.FATAL:
                    raise RouterError(exc.message, exc.status, meta) from exc
                continue

        raise RouterError(f"streaming failed: {last}", 502, meta)

    def snapshot(self) -> dict:
        return {
            "requests": self._counters["requests"],
            "hedges": self._counters["hedges"],
            "billed": self._counters["billed"],
            "deadline_exceeded": self._counters["deadline_exceeded"],
            "explorations": self._counters["explorations"],
            "shadows": self._counters["shadows"],
            "inflight": dict(self.inflight),
            "rate_limits": self.rate_governor.snapshot(),
            # Over the window the budget actually governs, not over uptime.
            "hedge_rate": round(len(self._hedge_times) / len(self._req_times), 3)
            if self._req_times
            else 0.0,
            "hedge_window_s": self.hedge_window_s,
        }
