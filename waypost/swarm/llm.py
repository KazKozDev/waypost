"""Swarms custom-LLM adapter. No direct provider fallback is configured here."""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
import httpx

from ..families import model_family
from ..registry import local_models_allowed
from .models import SwarmConfig
from .native import call_to_action, text_to_action
from .store import RunStore


class BudgetExceeded(RuntimeError):
    pass


class TaskTimeLimit(RuntimeError):
    """One task used its own share of the run's time."""


class RunInterrupted(RuntimeError):
    pass


class Budget:
    def __init__(self, config: SwarmConfig, state: dict, store: RunStore,
                 lock: threading.RLock | None = None):
        self.config, self.state, self.store = config, state, store
        # The run state's one lock: every change to tasks, records and the
        # board is made under it, and the checkpoint saves under it.
        self.lock = lock or threading.RLock()
        self.started = time.monotonic()
        self.previous_seconds = state.get("elapsed_seconds", 0)

    def remaining(self):
        if self.config.max_seconds is None:
            return float("inf")
        return self.config.max_seconds - self.previous_seconds - (time.monotonic() - self.started)

    def check(self):
        control = self.store.control()
        if control.get("interrupt"):
            raise RunInterrupted("Interrupted by user")
        if control.get("paused"):
            with self.lock:
                if self.state.get("status") != "paused":
                    self.state["status"] = "paused"
                    self.checkpoint()
                    self.store.event("paused")
            while control.get("paused"):
                time.sleep(0.2)
                control = self.store.control()
                if control.get("interrupt"):
                    raise RunInterrupted("Interrupted by user")
            with self.lock:
                self.state["status"] = "running"
                self.checkpoint()
                self.store.event("resumed")
        if self.remaining() <= 0:
            raise BudgetExceeded("Execution time budget exhausted")

    def reserve(self):
        with self.lock:
            self.check()
            if self.config.max_calls is not None and self.state["calls"] >= self.config.max_calls:
                raise BudgetExceeded("LLM call budget exhausted")
            self.state["calls"] += 1
            self.checkpoint()

    def checkpoint(self):
        with self.lock:
            self.state["elapsed_seconds"] = self.previous_seconds + time.monotonic() - self.started
            self.store.save(self.state)


class EmptyAnswer(ValueError):
    pass


class TruncatedAnswer(ValueError):
    pass


MAX_TOKENS_CEILING = 32768
# How many times one call doubles its room after a cut-off answer. An agent
# writing a whole file in one write_file call needed more than one doubling
# (1536 -> 3072 still cut), and every step after it was cut the same way.
MAX_ROOM_DOUBLINGS = 3


class Answer(str):
    """Model text that remembers which model family wrote it — the
    collective needs that to ask the next member someone else."""
    family: str | None = None
    model_key: str | None = None

    def __new__(cls, text: str, family: str | None = None, model_key: str | None = None):
        value = super().__new__(cls, text)
        value.family = family
        value.model_key = model_key
        return value


class WaypostLLM:
    def __init__(self, config: SwarmConfig, budget: Budget, store: RunStore,
                 session: str, system: str, client: httpx.Client | None = None,
                 schema: dict | None = None, avoid_families: list[str] | None = None,
                 tier_hint: str | None = None, prefer_model: str | None = None,
                 tools: list[dict] | None = None, deadline_s: float | None = None,
                 task_class: str | None = None, work_role: str | None = None,
                 thinking_mode: bool = False, max_tokens: int | None = None):
        self.config, self.budget, self.store = config, budget, store
        # Output room for this call; after a cut-off answer, the room that
        # was needed (the backend starts this agent's next step there).
        self.room = max(config.max_tokens, max_tokens or 0)
        # The agent's role (roles.py): which class the router routes it as,
        # and the key it learns that role's results under.
        self.task_class, self.work_role, self.thinking_mode = task_class, work_role, thinking_mode
        self.tools = tools
        self.deadline_s = deadline_s
        self.session, self.system, self.client = session, system, client
        self.schema = schema
        self.avoid_families = avoid_families
        self.tier_hint = tier_hint
        self.prefer_model = prefer_model
        self.last_family: str | None = None
        self.last_key: str | None = None
        self.last_response: str | None = None
        self.last_error: Exception | None = None

    def run(self, task: str | None = None, **kwargs) -> str:
        self.last_response = None
        self.last_error = None
        try:
            try:
                return self._run(task, kwargs.get("messages"))
            except EmptyAnswer as exc:
                # A 200 with no text is a bad sample, not a routing failure:
                # one fresh draw is cheaper than failing the whole run.
                self.store.event("llm_error", session=self.session, status=200,
                                 error=f"{exc} — retrying")
                return self._run(task, kwargs.get("messages"))
        except Exception as exc:
            self.last_error = exc
            raise

    def _run(self, task: str | None, messages: list[dict] | None = None) -> str:
        # Swarms 15 may call custom LLMs with task=None and messages=[...].
        # Its prompt is in messages; sending None as user content fails Waypost validation.
        conversation = [{"role": "system", "content": self.system}]
        if messages:
            conversation.extend({"role": m["role"], "content": m["content"]}
                                for m in messages if m.get("role") in {"user", "assistant"}
                                and isinstance(m.get("content"), str))
        elif isinstance(task, str):
            conversation.append({"role": "user", "content": task})
        if len(conversation) == 1:
            raise ValueError("Swarms supplied no text prompt")
        self.budget.reserve()
        payload = {
            "model": self.config.model,
            "messages": conversation,
            "max_tokens": self.room, "temperature": 0.2,
            "stream": False, "session_id": self.session,
            "latency_class": "batch", "no_cache": True,
            "idempotency_key": str(uuid.uuid4()),
            # The swarm re-asks on a bad answer itself; the router's
            # sampling and fan-out on top of that only burn quota and time.
            "escalation": "light",
        }
        if self.tools:
            # Native tool calling: no JSON mode (Groq refuses the two
            # together) and no output schema — the call is the structure.
            payload["tools"] = self.tools
            # One function offered means "do this now" (finish after search
            # stalled): with "auto" the models asked for one more search
            # instead, and the task ended unconfirmed.
            only = self.tools[0].get("function", {}).get("name") if len(self.tools) == 1 else None
            payload["tool_choice"] = {"type": "function", "function": {"name": only}} if only else "auto"
        else:
            payload["response_format"] = {"type": "json_object"}
        if self.deadline_s is not None:
            # How long this caller can wait: the router bounds its ladder by
            # it instead of its own batch budget.
            payload["deadline_s"] = round(max(1.0, self.deadline_s), 1)
        if self.schema is not None and not self.tools:
            # Lets Waypost's verifier reject valid JSON with the wrong
            # fields and move to another model, instead of the swarm
            # finding out after the fact.
            payload["output_schema"] = self.schema
        if self.avoid_families:
            payload["avoid_families"] = self.avoid_families
        if self.tier_hint:
            payload["tier_hint"] = self.tier_hint
        if self.prefer_model:
            payload["prefer_model"] = self.prefer_model
        if self.task_class:
            payload["task_class"] = self.task_class
        if self.work_role:
            payload["work_role"] = self.work_role
        if self.thinking_mode:
            payload["thinking_mode"] = True
        if self.config.privacy == "strict":
            payload["privacy"] = "strict"
        doublings = 0
        while True:
            try:
                content = self._exchange(payload)
                break
            except TruncatedAnswer as exc:
                # A cut-off answer is a budget problem, not a model failure:
                # try again with twice the room before the swarm gives up.
                if payload["max_tokens"] >= MAX_TOKENS_CEILING or doublings >= MAX_ROOM_DOUBLINGS:
                    raise
                doublings += 1
                payload["max_tokens"] = self.room = min(MAX_TOKENS_CEILING, payload["max_tokens"] * 2)
                payload["idempotency_key"] = str(uuid.uuid4())
                self.store.event("llm_error", session=self.session, status=200,
                                 error=f"{exc} — retrying with max_tokens={payload['max_tokens']}")
                self.budget.reserve()
        self.last_response = content
        return content

    def _exchange(self, payload: dict) -> str:
        # httpx refuses a timeout of zero or less: near a deadline the last
        # second is still a second.
        timeout = max(1.0, min(self.config.request_timeout, self.budget.remaining(),
                               self.deadline_s if self.deadline_s is not None else float("inf")))
        headers = {"Authorization": "Bearer " + os.getenv("WAYPOST_API_KEY", "unused")}
        # A router call can take minutes while Waypost walks its ladder; say
        # it started, or the UI shows nothing until it ends.
        self.store.event("llm_request", session=self.session)
        started = time.monotonic()
        try:
            # No implicit HTTP retries: Waypost owns upstream retry/quota accounting.
            if self.client is not None:
                response = self.client.post(self.config.base_url.rstrip("/") + "/chat/completions",
                                            json=payload, headers=headers, timeout=timeout)
            else:
                with httpx.Client(trust_env=False) as client:
                    response = client.post(self.config.base_url.rstrip("/") + "/chat/completions",
                                           json=payload, headers=headers, timeout=timeout)
        except httpx.HTTPError as exc:
            self.store.event("llm_error", session=self.session, status=None,
                             error=f"{type(exc).__name__}: {exc}",
                             seconds=round(time.monotonic() - started, 1))
            raise
        if response.is_error:
            try:
                body = response.json()
            except ValueError:
                body = {}
            error = body.get("error") if isinstance(body, dict) else None
            message = error.get("message") if isinstance(error, dict) else None
            self.store.event("llm_error", session=self.session, status=response.status_code,
                             error=message or response.text[:500],
                             router=body.get("router", {}) if isinstance(body, dict) else {},
                             seconds=round(time.monotonic() - started, 1))
        response.raise_for_status()
        data = response.json()
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            router = data.get("router", {})
            raise ValueError(f"Waypost returned no choices (provider={router.get('provider')}, model={router.get('model')})")
        choice = choices[0]
        if choice.get("finish_reason") == "length":
            router = data.get("router") or {}
            by = f" by {router.get('provider')}/{router.get('model')}" if router.get("model") else ""
            raise TruncatedAnswer(f"Waypost response was truncated at max_tokens={payload['max_tokens']}{by}")
        message = choice["message"]
        content = message.get("content")
        calls = message.get("tool_calls") or []
        if self.tools and calls:
            fn = calls[0].get("function") or {}
            try:
                action = call_to_action(str(fn.get("name", "")), fn.get("arguments"))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"tool call with unreadable arguments: {exc}") from exc
            content = json.dumps(action, ensure_ascii=False)
        elif self.tools and isinstance(content, str) and content.strip():
            try:
                content = json.dumps(text_to_action(content), ensure_ascii=False)
            except ValueError:
                pass  # prose: the engine re-asks for a function call
        if not isinstance(content, str) or not content.strip():
            raise EmptyAnswer("Waypost returned no text")
        router = data.get("router", {})
        model = router.get("model")
        self.last_family = model_family(model) if model else None
        self.last_key = f"{router['provider']}/{model}" if model and router.get("provider") else None
        self.store.event("llm_response", session=self.session,
                         router=data.get("router", {}), usage=data.get("usage", {}),
                         seconds=round(time.monotonic() - started, 1))
        return content


class SwarmsBackend:
    # Understands tools= and deadline_s= (test doubles do not).
    native_tools = True

    def __init__(self, config: SwarmConfig, budget: Budget, store: RunStore):
        # Import only when the optional engine is actually run.
        os.environ["SWARMS_TELEMETRY_ON"] = "false"
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        try:
            from swarms import Agent
        except ModuleNotFoundError as exc:
            if exc.name == "swarms":
                raise RuntimeError("Install the optional engine: pip install -e '.[swarm]'") from exc
            raise
        self.agent_class = Agent
        self.config, self.budget, self.store = config, budget, store
        self._capacity: tuple[float, int | None] = (0.0, None)
        # The output room each agent turned out to need. Its next step
        # writes the same kind of thing: starting it at the default room
        # cut it again, and each cut is a whole wasted call.
        self._room: dict[str, int] = {}

    CAPACITY_TTL_S = 15.0

    def report_verdict(self, offering: str, task_class: str, work_role: str, good: bool) -> None:
        """Tell the router how a checker judged this model's work in this
        role: the only quality signal the bandit gets for a swarm step (its
        own verifier sees the shape of a tool call, not whether the work
        held up). In the background, and lost if the router is down."""
        def send():
            try:
                with httpx.Client(trust_env=False) as client:
                    client.post(self.config.base_url.rstrip("/") + "/feedback", timeout=5.0,
                                json={"offering": offering, "task_class": task_class,
                                      "work_role": work_role, "rating": "good" if good else "bad"})
            except httpx.HTTPError:
                pass

        threading.Thread(target=send, name="waypost-swarm-verdict", daemon=True).start()

    def capacity(self, tokens: int = 6000) -> int | None:
        """How many models the router could serve a swarm step on now; None
        when it cannot tell (an older router, or it is down)."""
        at, value = self._capacity
        if time.monotonic() - at < self.CAPACITY_TTL_S:
            return value
        try:
            with httpx.Client(trust_env=False) as client:
                r = client.get(self.config.base_url.rstrip("/") + "/capacity",
                               params={"tokens": tokens, "tools": "true"}, timeout=3.0)
            value = int(r.json()["ready"]) if r.status_code == 200 else None
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            value = None
        self._capacity = (time.monotonic(), value)
        return value

    def families(self, tokens: int = 6000) -> list[str] | None:
        """The model families the router could serve a call of this size on
        now: the pool a cell's document is offered to, one family at a time."""
        try:
            with httpx.Client(trust_env=False) as client:
                r = client.get(self.config.base_url.rstrip("/") + "/capacity",
                               params={"tokens": tokens, "tools": "false"}, timeout=3.0)
            data = r.json() if r.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        keys = list(data.get("cloud") or []) + list(data.get("local") or [])
        return sorted({model_family(k.split("/", 1)[-1]) or k for k in keys})

    def decider(self) -> str | None:
        """The family of the configured decision model, or None: none set, or
        a cloud one under strict privacy (the document would leave the machine),
        or a local one with local models switched off."""
        model = self.config.decision_model
        if not model:
            return None
        if "cloud" in model.lower():
            allowed = self.config.privacy != "strict"
        else:
            allowed = local_models_allowed()
        if not allowed:
            return None
        return model_family(model)

    def decide(self, role: str, state: str, questions: dict) -> dict:
        """One call to the decision model: closed questions about one state.
        Returns its answers by question name; counted as one call of the run."""
        self.budget.reserve()
        with httpx.Client(trust_env=False) as client:
            r = client.post(self.config.decision_url.rstrip("/") + "/v1/systemone",
                            timeout=self.config.request_timeout,
                            json={"model": self.config.decision_model, "state": state, "questions": questions})
        r.raise_for_status()
        answers = r.json().get("answers")
        if not isinstance(answers, dict):
            raise ValueError(f"{role}: the decision model returned no answers")
        self.store.event("decision_call", role=role, model=self.config.decision_model,
                         questions=len(questions))
        return answers

    def ask(self, role: str, system: str, prompt: str, schema: dict | None = None,
            avoid_families: list[str] | None = None, tier_hint: str | None = None,
            prefer_model: str | None = None, tools: list[dict] | None = None,
            deadline_s: float | None = None, task_class: str | None = None,
            work_role: str | None = None, thinking_mode: bool = False) -> str:
        session = f"{self.store.directory.name}:{role}"
        llm = WaypostLLM(self.config, self.budget, self.store, session, system, schema=schema,
                         avoid_families=avoid_families, tier_hint=tier_hint, prefer_model=prefer_model,
                         tools=tools, deadline_s=deadline_s, task_class=task_class,
                         work_role=work_role, thinking_mode=thinking_mode,
                         max_tokens=self._room.get(session))
        try:
            return self._ask(llm, role, system, prompt, tools)
        finally:
            if llm.room > self.config.max_tokens:
                self._room[session] = llm.room

    def _ask(self, llm: WaypostLLM, role: str, system: str, prompt: str, tools) -> str:
        if tools:
            # An agent step is one call; the swarms Agent wrapper adds nothing
            # to it but a warning about the model name.
            llm.run(prompt)
            return Answer(llm.last_response, llm.last_family, llm.last_key)
        agent = self.agent_class(
            agent_name=role, system_prompt=system, llm=llm,
            model_name="openai/auto", max_loops=1, retry_attempts=1,
            output_type="final", autosave=False, print_on=False,
            streaming_on=False, dynamic_temperature_enabled=False,
            context_compression=False, dynamic_context_window=False,
            reasoning_prompt_on=False,
        )
        try:
            agent.run(prompt)
        except Exception:
            if llm.last_error is not None:
                raise llm.last_error
            raise
        # Read the actual adapter response, never an error string swallowed by Agent.
        if llm.last_error is not None:
            raise llm.last_error
        if llm.last_response is None:
            raise RuntimeError("Swarms did not invoke the Waypost adapter")
        return Answer(llm.last_response, llm.last_family, llm.last_key)


def parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("Expected one JSON object")
    return result
