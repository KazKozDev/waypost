"""Internal and external data schemas.

The external contract is OpenAI-compatible so any existing client works
by changing base_url. The internal one is RequestProfile, passed between
the classifier, router and executor.
"""
from __future__ import annotations

import time
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------
# External contract (OpenAI-compatible)
# --------------------------------------------------------------------------


class ChatMessage(BaseModel):
    role: Literal["system", "developer", "user", "assistant", "tool", "function"]
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    function_call: dict[str, Any] | None = None


class ChatRequest(BaseModel):
    # "auto" — let the router choose. An explicit model id bypasses routing.
    model: str = "auto"
    messages: list[ChatMessage]
    temperature: float = 1.0
    top_p: float | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    stream: bool = False
    stop: list[str] | str | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any | None = None
    functions: list[dict[str, Any]] | None = None
    function_call: Any | None = None
    response_format: dict[str, Any] | None = None
    seed: int | None = None

    # Router extensions (not part of the OpenAI spec, ignored by providers)
    privacy: Literal["default", "strict"] = "default"
    latency_class: Literal["interactive", "batch"] = "interactive"
    profile: Literal[
        "auto", "code_completion", "reasoning", "privacy_only", "balanced"
    ] = "auto"
    session_id: str | None = None
    # What a wrong answer costs here. Moves the quality floor, the time
    # budget and the willingness to escalate — the router cannot know
    # from the text alone whether this is a draft or a migration script.
    stakes: Literal["low", "normal", "high", "critical"] | None = None
    no_cache: bool = False
    thinking_mode: bool = False
    # A retry with the same key must not run twice: a client whose
    # network dropped must not have to know whether the request arrived.
    idempotency_key: str | None = None
    # Router extension: the JSON Schema the caller will validate against.
    # Sent upstream only as json_object (not every provider takes
    # json_schema), but the verifier checks it, so a well-formed answer
    # with the wrong fields escalates to another model instead of passing.
    output_schema: dict[str, Any] | None = None
    # Router extension: how many seconds the caller can wait for this answer
    # (a swarm agent near its task's time limit). Bounds the ladder below
    # the router's own budget for the request's class.
    deadline_s: float | None = Field(default=None, gt=0)
    # Router extension: model families that already answered this question.
    # They move to the end of the ladder — not out of it, so a caller asking
    # for a second opinion still gets an answer when only one family lives.
    avoid_families: list[str] | None = None
    # Router extension: the tier the caller knows it needs. A long prompt
    # reads as "large model" to the classifier; a swarm agent's first try
    # at a routine step does not need one, and a retry after a failure does.
    tier_hint: Literal["S", "M", "L"] | None = None
    # Router extension: the offering (provider/model) that has been doing
    # this caller's work. Put first while it is alive, so an agent keeps one
    # head across its steps instead of a different model every step.
    prefer_model: str | None = None
    # Router extension: how hard to fight a failed verification. "light" —
    # for callers that check and retry on their own (the swarm): one other
    # model at most, no self-consistency sampling, no fan-out. Those turn
    # one bad answer into a dozen calls against free daily quotas.
    escalation: Literal["full", "light"] | None = None
    # Router extension: the kind of work, from a caller that knows it (a
    # swarm agent's role). task_class replaces the classifier's guess, so
    # the manifest's per-class quality applies; work_role keys what the
    # bandit learns, so which model checks well is learned apart from
    # which model builds well.
    task_class: Literal["code", "reasoning", "extraction", "chat"] | None = None
    work_role: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_-]{0,31}$")

    def provider_payload(self, model_id: str) -> dict[str, Any]:
        """Provider request body: router extensions stripped out."""
        drop = {
            "privacy",
            "latency_class",
            "profile",
            "session_id",
            "no_cache",
            "stakes",
            "thinking_mode",
            "idempotency_key",
            "output_schema",
            "deadline_s",
            "avoid_families",
            "tier_hint",
            "prefer_model",
            "escalation",
            "task_class",
            "work_role",
            "model",
            "stream",
            "max_completion_tokens",
        }
        body = self.model_dump(exclude_none=True, exclude=drop)
        body["model"] = model_id
        if "max_tokens" not in body and self.max_completion_tokens is not None:
            body["max_tokens"] = self.max_completion_tokens
        return body


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class RouterMeta(BaseModel):
    """Router decision diagnostics. Returned in the response — without
    it, debugging routing turns into guesswork."""

    provider: str | None = None
    model: str | None = None
    task_class: str | None = None
    complexity_tier: str | None = None
    classifier_source: str | None = None
    task_subtype: str | None = None
    representation_version: str | None = None
    cache: Literal["miss", "exact", "semantic", "semantic_degraded"] = "miss"
    attempts: int = 0
    fallback_path: list[str] = Field(default_factory=list)
    # Which provider key worked — without this it is impossible to
    # understand why the quota ran out "unexpectedly".
    key_index: int = 0
    hedged: bool = False
    escalated: bool = False
    verify_reason: str | None = None
    # The answer is approximate: served from the semantic cache with a
    # lowered threshold because all providers refused. Telling the
    # client this is fresh is not allowed.
    approximate: bool = False
    policy: dict[str, Any] = Field(default_factory=dict)
    latency_ms: int = 0
    # Wall-clock budget the ladder was given for this request. Makes a
    # 504 readable: the client can see it was cut off, not that every
    # provider refused.
    deadline_s: float = 0.0
    # A vision model read the attachment, a text model answered about it.
    decomposed: bool = False
    # Which routing-policy arm this request was assigned to, if any.
    arm: str = ""
    stakes: str | None = None
    stakes_reason: str | None = None
    # Which version of the offering pool produced this decision. After a
    # hot swap it is the only way to tell whether a routing change came
    # from the pool or from the scoring.
    registry_version: int = 0
    routing_profile: str | None = None
    routing_source: str | None = None
    request_id: str | None = None
    l1_prediction: dict[str, Any] | None = None
    is_exploration: bool = False
    saved_usd: float = 0.0
    # What the route looked like to the person who asked. ladder: one step
    # per rung tried — {key, ok, reason, status, ms}; fallback_path keeps
    # its old shape (keys only) for the readers that parse it.
    ladder: list[dict[str, Any]] = Field(default_factory=list)
    # First streamed token; 0 for a non-streamed answer (there is none).
    ttft_ms: int = 0
    reasoning_tokens: int | None = None
    # local | free | paid | coupon (manifest "billing"). cost_usd: the bill
    # when the provider sent one, else tokens × list price; None = unknown.
    billing: str = ""
    cost_usd: float | None = None
    # Web searches made for this answer (the chat's search loop only):
    # {tool, query, ok, ms, count, sources, error, guard}.
    search: list[dict[str, Any]] = Field(default_factory=list)


class ChatResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[dict[str, Any]]
    usage: Usage = Field(default_factory=Usage)
    router: RouterMeta = Field(default_factory=RouterMeta)


# --------------------------------------------------------------------------
# Internal contract
# --------------------------------------------------------------------------


class Tier(str, Enum):
    S = "S"  # extraction, classification, short rewriting
    M = "M"  # summarization, ordinary dialogue, simple code
    L = "L"  # reasoning, long code, analysis


class Capability(str, Enum):
    TOOLS = "tools"
    JSON = "json"
    VISION = "vision"
    STREAM = "stream"


class RequestProfile(BaseModel):
    """What the classifier tells the router.

    Intentionally a distribution, not a hard label: low confidence must
    push the tier up rather than silently pick the argmax.
    """

    task_probs: dict[str, float] = Field(default_factory=dict)
    complexity: float = 0.5  # 0..1
    confidence: float = 0.5  # 0..1
    tier: Tier = Tier.M
    required_caps: set[Capability] = Field(default_factory=set)
    est_input_tokens: int = 0
    est_output_tokens: int = 0
    language: str = "unknown"
    classifier_source: Literal["rules", "L1", "L2"] = "rules"
    task_subtype: str = ""
    routing_text: str = Field(default="", exclude=True, repr=False)
    representation_version: str = ""
    embedder_version: str = ""
    embedding: Any | None = None  # routing only; semantic cache is separate

    # The caller's role for this step (ChatRequest.work_role), or "".
    role: str = ""

    @property
    def task_class(self) -> str:
        if not self.task_probs:
            return "unknown"
        return max(self.task_probs.items(), key=lambda kv: kv[1])[0]

    @property
    def learn_class(self) -> str:
        """The bandit's key: the class, and the role when there is one.
        Priors still come from the plain class."""
        return f"{self.task_class}@{self.role}" if self.role else self.task_class

    @property
    def est_total_tokens(self) -> int:
        return self.est_input_tokens + self.est_output_tokens


class RouterError(Exception):
    """An error the executor can do nothing more about."""

    def __init__(
        self, message: str, status_code: int = 502, meta: RouterMeta | None = None
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.meta = meta or RouterMeta()
