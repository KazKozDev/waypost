"""Adapter for OpenAI-compatible endpoints.

Covers OpenRouter, Groq, Gemini (openai-compatible mode), together, local
mlx_lm.server and ollama. A custom protocol only makes sense to write for
a provider that requires it.

The adapter's main job is to normalize not the request but the ERRORS.
Each provider has its own 429 and quota-refusal format; without a single
classification, fallback turns into guesswork.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from dataclasses import dataclass
from enum import Enum
from typing import Any, AsyncIterator

import httpx

from ..prefix import build_payload
from ..registry import Offering
from ..schemas import ChatRequest

log = logging.getLogger("waypost.providers")


class Verdict(str, Enum):
    OK = "ok"
    RETRY = "retry"  # 5xx, timeout — the same model once more
    SWITCH = "switch"  # 429, quota — the next candidate at once
    FATAL = "fatal"  # 400, invalid request — the plan cannot save it


@dataclass
class ProviderError(Exception):
    verdict: Verdict
    status: int
    message: str
    retry_after_s: float = 60.0
    # What the refusal covers beyond this offering. "free_tier": the
    # provider's daily allowance for ALL its free models on this key
    # (OpenRouter's free-models-per-day) — the next :free model of the same
    # provider is refused the same way.
    scope: str = ""

    def __str__(self) -> str:
        return f"[{self.verdict}] {self.status}: {self.message}"


def parse_retry_after(value: str | None, default: float = 60.0) -> float:
    """Retry-After is either delta-seconds or an HTTP-date (RFC 9110).

    Only the first form was handled; a date fell through to the default,
    so the router waited a flat minute where the provider had said five
    seconds — or five minutes.
    """
    if not value:
        return default
    raw = value.strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return default
    if when is None:
        return default
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    delta = (when - datetime.now(timezone.utc)).total_seconds()
    # A date in the past means "retry now", not "wait a minute".
    return max(0.0, min(delta, 86_400.0))


_RESET = re.compile(r'x-ratelimit-reset"?\s*[:=]\s*"?(\d+(?:\.\d+)?)', re.IGNORECASE)
_DAILY = ("per-day", "per day", "per_day", "daily", "requests per day", "rpd")
# Google RetryInfo in a 429 body: the exact wait, e.g. "retryDelay": "71486s".
_RETRY_DELAY = re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"')


def quota_reset_s(body: str, headers: httpx.Headers | None = None) -> float | None:
    """Seconds until a quota resets, from X-RateLimit-Reset.

    OpenRouter sends its daily free-tier reset only inside the 429 body
    (metadata.headers, epoch milliseconds) and no Retry-After at all: the
    flat one-minute default then retried an exhausted daily quota on every
    request until midnight UTC. The value is an epoch in ms or s, or a
    delta in seconds; None when absent or already past.
    """
    raw = headers.get("x-ratelimit-reset") if headers else None
    if raw is None:
        m = _RESET.search(body or "")
        raw = m.group(1) if m else None
    try:
        value = float(raw) if raw is not None else None
    except ValueError:
        return None
    if value is None:
        return None
    now = datetime.now(timezone.utc).timestamp()
    if value > 1e12:
        value = value / 1000 - now
    elif value > 1e9:
        value -= now
    return min(value, 86_400.0) if value > 0 else None


def classify_error(
    status: int, body: str, headers: httpx.Headers | None = None
) -> ProviderError:
    retry_after = parse_retry_after(headers.get("retry-after") if headers else None)

    low = body.lower()
    if status == 402:
        # Unpaid model or account (ollama.com: "not included in your free
        # usage"). A property of this offering, not of the request — it
        # used to fall through to FATAL and stop the whole ladder. Checked
        # before the words below: cerebras's 402 body says "quota", which
        # made it a one-minute rate limit retried on every request.
        return ProviderError(Verdict.SWITCH, status, body[:300], 86400.0)
    if status == 429 or "rate limit" in low or "quota" in low:
        reset = quota_reset_s(body, headers)
        zero = headers is not None and any(
            k.lower().startswith("x-ratelimit-limit") and v.strip() == "0"
            for k, v in headers.items()
        )
        if zero:
            # A limit of zero is not a busy minute: the model is not in this
            # key's plan (Mistral answers so for models outside the tier).
            retry_after = 86400.0
        elif reset is not None:
            retry_after = max(retry_after, reset)
        elif (delay := _RETRY_DELAY.search(body)) is not None:
            # Gemini states when its quota comes back. Its exhausted daily
            # quota otherwise cost a refused call every hour until reset.
            retry_after = max(retry_after, min(float(delay.group(1)), 86_400.0))
        elif any(w in low for w in _DAILY):
            # A daily quota with no reset stated: an hour, not a minute.
            retry_after = max(retry_after, 3600.0)
        scope = "free_tier" if "free-models-per" in low else ""
        if status == 429 and "monthly usage limit" in low:
            # Account-wide, not a per-model burst. Recheck after an hour
            # in case credits were added or the plan changed.
            scope = "account"
            retry_after = max(retry_after, 3600.0)
        return ProviderError(Verdict.SWITCH, status, body[:300], retry_after, scope)
    if status in (401, 403):
        return ProviderError(Verdict.SWITCH, status, "auth failed", 3600.0)
    if (
        status in (404, 410)
        or "end of life" in low
        or "no longer available" in low
        or "decommissioned" in low
        or "deprecated" in low
        or "gone" in low
    ):
        return ProviderError(Verdict.SWITCH, status, "model retired or not found", 86400.0)
    # "Model not found" or "tools not supported" also arrives as a 400
    # (xAI, Cerebras, Groq, some hosts). This is not a request defect
    # but an incompatibility with a specific provider/model — move to
    # the next model, do not stop the ladder.
    if re.search(r"model ['\"][^'\"]+['\"] not found", low) or any(
        p in low
        for p in (
            "model not found",
            # Ollama with the model's files gone (external drive unplugged)
            # or its runner crashed: a 400 about this model, not the request.
            "model is required",
            "model does not exist",
            "unknown model",
            "invalid model",
            "no such model",
            "model not supported",
            "tool calling is not supported",
            "tool calling` is not supported",
            "tools are not supported",
            "tool_choice",
            "does not support tools",
            "tools is not supported",
            "function calling is not supported",
            "not support tool",
            # Groq's json mode: the model produced invalid JSON for this
            # request. The model failed, not the request; another may not.
            "json_validate_failed",
            "failed to generate json",
            # Groq's gpt-oss calling a tool the request never offered (the
            # swarm describes its tools in text): the same model failure.
            "tool_use_failed",
            "model called a tool",
            # Gemini rejects multi-turn tool_calls that lack its own
            # thought_signature (e.g. from another model or OpenAI client).
            "thought_signature",
            # Strict OpenAI-compat hosts (e.g. Cloudflare) reject array
            # content parts where a plain string is expected.
            "type mismatch of '/messages",
            "expected a string",
        )
    ):
        return ProviderError(Verdict.SWITCH, status, body[:300], 1.0)
    if status >= 500 or status == 408:
        return ProviderError(Verdict.RETRY, status, body[:300], 1.0)
    if status >= 400:
        return ProviderError(Verdict.FATAL, status, body[:300])
    return ProviderError(Verdict.OK, status, "")


def _connection_error(exc: httpx.RequestError) -> ProviderError:
    """No answer, or one cut off: the provider failed, not the request.
    Anything but a ProviderError would end the whole fallback ladder."""
    return ProviderError(Verdict.RETRY, 408, str(exc) or type(exc).__name__, 1.0)


class OpenAICompatAdapter:
    def __init__(self, client: httpx.AsyncClient):
        self.client = client
        # Called with (offering, api_key, headers) on every provider
        # response: the limits a provider states live in its headers.
        self.on_limits: Any | None = None

    def _report_limits(self, o: Offering, api_key: str | None, headers: Any) -> None:
        if self.on_limits is None:
            return
        try:
            self.on_limits(o, api_key if api_key is not None else o.api_key, headers)
        except Exception:  # noqa: BLE001 - bookkeeping must not fail a call
            log.exception("rate-limit headers from %s not applied", o.key)

    def _headers(
        self,
        o: Offering,
        api_key: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        key = api_key if api_key is not None else o.api_key
        if key:
            h["Authorization"] = f"Bearer {key}"
        if idempotency_key:
            # Providers that understand it will not run the repeat twice;
            # the rest will ignore the unknown header.
            h["Idempotency-Key"] = idempotency_key
        return h

    def _url(self, o: Offering) -> str:
        return o.base_url.rstrip("/") + "/chat/completions"

    async def complete(
        self,
        o: Offering,
        req: ChatRequest,
        timeout: float,
        *,
        api_key: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        payload = build_payload(req, o, stream=False)
        try:
            r = await self.client.post(
                self._url(o),
                json=payload,
                headers=self._headers(o, api_key, idempotency_key),
                timeout=timeout,
            )
        except httpx.RequestError as exc:
            raise _connection_error(exc) from exc

        self._report_limits(o, api_key, r.headers)
        if r.status_code >= 400:
            raise classify_error(r.status_code, r.text, r.headers)
        try:
            return r.json()
        except ValueError as exc:
            raise ProviderError(Verdict.SWITCH, 502, "upstream answer is not JSON") from exc

    async def stream(
        self,
        o: Offering,
        req: ChatRequest,
        timeout: float,
        *,
        api_key: str | None = None,
        idempotency_key: str | None = None,
    ) -> AsyncIterator[bytes]:
        """SSE is proxied as-is.

        An important consequence: after the first chunk sent to the
        client, fallback is impossible. So errors that happen BEFORE the
        first byte are raised as ordinary ones — they can still be
        survived.
        """
        payload = build_payload(req, o, stream=True)
        stream_timeout = httpx.Timeout(connect=30.0, read=300.0, write=60.0, pool=30.0)
        try:
            payloads = [payload]
            if "stream_options" in payload:
                fallback = dict(payload)
                fallback.pop("stream_options", None)
                payloads.append(fallback)
            for index, candidate_payload in enumerate(payloads):
                async with self.client.stream(
                    "POST",
                    self._url(o),
                    json=candidate_payload,
                    headers=self._headers(o, api_key, idempotency_key),
                    timeout=stream_timeout,
                ) as r:
                    self._report_limits(o, api_key, r.headers)
                    if r.status_code >= 400:
                        body = (await r.aread()).decode("utf-8", "replace")
                        # Some compatible APIs reject the optional OpenAI
                        # stream_options field. Retry once without it before
                        # exposing the provider error to the routing ladder.
                        if index == 0 and len(payloads) > 1 and r.status_code == 400:
                            continue
                        raise classify_error(r.status_code, body, r.headers)
                    async for chunk in r.aiter_bytes():
                        yield chunk
                    return
        except httpx.RequestError as exc:
            raise _connection_error(exc) from exc

    async def list_models(
        self, o: Offering, timeout: float = 30.0
    ) -> list[dict[str, Any]]:
        """Source B from the discovery spec."""
        url = o.base_url.rstrip("/") + "/models"
        r = await self.client.get(url, headers=self._headers(o), timeout=timeout)
        if r.status_code >= 400:
            raise classify_error(r.status_code, r.text, r.headers)
        return r.json().get("data", [])


def sse_event(payload: dict[str, Any]) -> bytes:
    return b"data: " + json.dumps(payload, ensure_ascii=False).encode() + b"\n\n"
