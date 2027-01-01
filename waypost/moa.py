"""One parallel MoA layer. The router owns ranking and admission on every attempt."""
import asyncio
import re
from collections.abc import AsyncIterator, Callable

from .executor import Executor, _StreamUsageTracker
from .providers.openai_compat import sse_event
from .router import Candidate
from .schemas import ChatRequest, RequestProfile, RouterError, RouterMeta


def identity(candidate: Candidate) -> str:
    return candidate.offering.model_id.lower().split("/")[-1].removesuffix(":free")


def distinct(plan: list[Candidate], count: int) -> list[Candidate]:
    models = {}
    for candidate in plan:
        models.setdefault(identity(candidate), candidate)
        if len(models) >= count:
            break
    return list(models.values())


async def run_layer(req: ChatRequest, profile: RequestProfile, executor: Executor,
                    initial: list[Candidate], replan: Callable[[], list[Candidate]]) -> AsyncIterator[bytes]:
    # Only the event loop below assigns models. A failed host can be replaced
    # by another serving the same weights, but never by a busy or finished peer.
    claimed, attempted = set(), set()
    pending = {}

    def start(slot, attempt, candidate):
        claimed.add(identity(candidate))
        attempted.add(candidate.offering.key)
        meta = RouterMeta()
        task = asyncio.create_task(executor.draft(req, profile, candidate, meta))
        row = dict(slot=slot, attempt=attempt, model=candidate.offering.key)
        pending[task] = (candidate, meta, row)
        return sse_event({**row, "state": "Writing"})

    try:
        for slot, candidate in enumerate(initial):
            yield start(slot, 0, candidate)
        while pending:
            done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                candidate, meta, row = pending.pop(task)
                try:
                    text = re.sub(r"^\s*<think>.*?(?:</think>|$)", "", task.result(), flags=re.S).strip()
                except RouterError:
                    text = ""
                if text:
                    yield sse_event({**row, "state": "Ready", "text": text})
                    continue
                status = meta.ladder[-1]["status"] if meta.ladder else 0
                reason = {400: "Input rejected", 408: "Timed out", 429: "Quota reached",
                          504: "Timed out", 200: "Empty draft"}.get(status, "Unavailable")
                yield sse_event({**row, "state": reason, "failed": True})
                claimed.remove(identity(candidate))
                if row["attempt"] + 1 >= executor.max_attempts:
                    continue
                # Admission, policy and schema checks precede this loop. A 400
                # here came from a provider, not the Waypost request validator.
                replacement = next((c for c in replan()
                                    if c.offering.key not in attempted and identity(c) not in claimed), None)
                if replacement:
                    yield start(row["slot"], row["attempt"] + 1, replacement)
        yield b"data: [DONE]\n\n"
    finally:
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)


def _answer(text: str) -> str:
    # A provider may split the opening tag across chunks.
    if "<think>".startswith(text.lstrip()):
        return ""
    return re.sub(r"^\s*<think>.*?(?:</think>|$)", "", text, flags=re.S)


async def aggregate(req: ChatRequest, profile: RequestProfile, executor: Executor,
                    first: Candidate, replan: Callable[[], list[Candidate]],
                    budget: int) -> AsyncIterator[bytes]:
    """Retry only the editor. Never append one provider's answer to another's."""
    attempted = set()
    candidate = first
    for attempt in range(executor.max_attempts):
        if attempt:
            candidate = next((c for c in replan() if c.offering.key not in attempted), None)
            if candidate is None:
                break
        o = candidate.offering
        attempted.add(o.key)
        row = {"object": "waypost.aggregator", "slot": 0, "attempt": attempt, "model": o.key}
        yield sse_event({**row, "state": "Writing"})
        limit = min(budget, o.ctx_window - profile.est_input_tokens)
        if o.max_output_declared and o.max_output:
            limit = min(limit, o.max_output)
        while limit > profile.est_output_tokens and not executor.ledger.can_afford(o, profile.est_input_tokens + limit):
            limit = max(profile.est_output_tokens, limit // 2)
        request = req.model_copy(update={"max_tokens": limit})
        estimate = profile.model_copy(update={"est_output_tokens": limit})
        meta = RouterMeta(task_class=profile.task_class, complexity_tier=profile.tier.value)
        tracker = _StreamUsageTracker()
        sent = seen = 0
        try:
            async for _ in executor.stream(request, estimate, [candidate], meta, capture=tracker):
                if tracker.text_chars == seen or tracker.interrupted:
                    continue
                seen = tracker.text_chars
                text = _answer(tracker.text)
                if text.strip() and len(text) > sent:
                    yield sse_event({"choices": [{"delta": {"content": text[sent:]}}]})
                    sent = len(text)
        except RouterError:
            pass
        text = _answer(tracker.text)
        status = meta.ladder[-1]["status"] if meta.ladder else 0
        if tracker.interrupted or status != 200:
            reason = {400: "Input rejected", 408: "Timed out", 429: "Quota reached",
                      504: "Timed out"}.get(status, "Unavailable")
        elif tracker.finish_reason == "length" or tracker.truncated_text:
            reason = "Token limit reached"
        elif not text.strip():
            reason = "No visible answer"
        else:
            if len(text) > sent:
                yield sse_event({"choices": [{"delta": {"content": text[sent:]}}]})
            yield sse_event({"object": "waypost.route", "router": meta.model_dump(),
                             "usage": (tracker.body or {}).get("usage")})
            break
        yield sse_event({**row, "state": reason, "failed": True})
    yield b"data: [DONE]\n\n"
