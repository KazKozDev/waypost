"""Quota-aware senior selection, fallback workhorse lookup, and stand-ins for Hive."""
from __future__ import annotations

from typing import Any, Protocol

import httpx

QUOTA_ERROR_MARKERS = (
    "quota",
    "rate limit",
    "rate_limit",
    "too many requests",
    "429",
    "insufficient_quota",
    "credit balance",
    "billing",
)


class QuotaProvider(Protocol):
    """Interface returning quota status for candidate agents/models."""

    def quotas(self, names: list[str], busy: set[str] | None = None) -> dict[str, dict[str, Any]]:
        """Return `{name: {"ok": bool, "reserve": bool, "left": float | None, "line": str}}`."""


class WaypostQuotaProvider:
    """Best-effort quota provider backed by Waypost's `/v1/capacity` endpoint."""

    def __init__(self, base_url: str = "http://127.0.0.1:8080/v1", timeout: float = 5.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _capacity_url(self) -> str:
        root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        return f"{root}/v1/capacity"

    def quotas(self, names: list[str], busy: set[str] | None = None) -> dict[str, dict[str, Any]]:
        """Query Waypost `/v1/capacity` and map availability onto agent names."""
        _ = busy
        cloud: list[str] = []
        local: list[str] = []
        ok_http = False
        try:
            resp = httpx.get(self._capacity_url(), timeout=self.timeout)
            if resp.status_code == 200:
                data = resp.json()
                cloud = [str(x) for x in data.get("cloud") or []]
                local = [str(x) for x in data.get("local") or []]
                ok_http = True
        except (httpx.HTTPError, ValueError):
            ok_http = False

        available = set(cloud) | set(local)
        result: dict[str, dict[str, Any]] = {}
        for idx, name in enumerate(names):
            if not ok_http:
                result[name] = {
                    "ok": True,
                    "reserve": False,
                    "left": None,
                    "line": "unknown (capacity unavailable)",
                }
            elif name in available:
                # Cloud models listed first have priority; preserve order as proxy score.
                left = float(max(1, 100 - idx * 5))
                result[name] = {
                    "ok": True,
                    "reserve": False,
                    "left": left,
                    "line": f"ready ({'local' if name in local else 'cloud'})",
                }
            elif available:
                # Logical role alias (e.g. `architect`, `critic`) with pool headroom.
                left = float(max(1, len(cloud) * 20 + len(local) * 10))
                result[name] = {
                    "ok": True,
                    "reserve": False,
                    "left": left,
                    "line": f"pool ready ({len(cloud)} cloud, {len(local)} local)",
                }
            else:
                result[name] = {
                    "ok": False,
                    "reserve": False,
                    "left": 0.0,
                    "line": "no capacity available",
                }
        return result


def is_quota_error(message: str | None) -> bool:
    """Return True if an error text indicates exhausted quota or rate limiting."""
    if not message:
        return False
    low = message.lower()
    return any(marker in low for marker in QUOTA_ERROR_MARKERS)


def is_senior(agents: dict[str, dict[str, Any]], name: str) -> bool:
    """Return True if an agent is billed against a limited quota (`billing == 'quota'`)."""
    return agents.get(name, {}).get("billing") == "quota"


def stand_in(state: dict[str, Any], name: str) -> str:
    """Resolve who currently stands in for `name` after quota replacement."""
    seen: set[str] = set()
    roster = state.get("roster", {})
    subs = state.get("stand_ins", {})
    while name in subs and name not in seen and roster.get(name, {}).get("status") in (None, "spent"):
        seen.add(name)
        name = subs[name]
    return name


def pick_senior(
    agents: dict[str, dict[str, Any]],
    quota_provider: QuotaProvider,
    state: dict[str, Any],
    wanted: str,
    live_state_fn: Any | None = None,
) -> tuple[str | None, str]:
    """Pick a free quota-billed senior outside the roster with the highest remaining quota.

    Exhausted (`ok=False`) and reserve (`reserve=True`) agents are skipped; unknown
    quotas (`left=None`) are used only if no agent has a known remaining value.
    """
    roster = state.get("roster", {})
    free: list[str] = []
    for name, spec in agents.items():
        if name in roster or spec.get("billing") != "quota":
            continue
        if live_state_fn is not None and live_state_fn(name) != "idle":
            continue
        free.append(name)

    quotas = quota_provider.quotas(free, busy=set(roster))
    report = "; ".join(f"@{n}: {q.get('line', '')}" for n, q in quotas.items()) or "no free seniors"
    usable = [n for n, q in quotas.items() if q.get("ok") and not q.get("reserve")]
    if not usable:
        return None, report
    rank = lambda n: (quotas[n].get("left") is None, -(quotas[n].get("left") or 0), n != wanted)
    return min(usable, key=rank), report


def free_workhorse(
    agents: dict[str, dict[str, Any]],
    state: dict[str, Any],
    live_state_fn: Any | None = None,
) -> str | None:
    """Return a free non-quota agent not currently in the roster."""
    roster = state.get("roster", {})
    for name, spec in agents.items():
        if name in roster or spec.get("billing") == "quota":
            continue
        if live_state_fn is None or live_state_fn(name) == "idle":
            return name
    return None


def fetch_distinct_models(
    base_url: str = "http://127.0.0.1:8080/v1",
    count: int = 4,
    timeout: float = 5.0,
) -> list[str]:
    """Fetch up to `count` distinct ready model keys from Waypost `/v1/capacity`.

    Prefers models from different model families so debating agents have genuine
    diversity instead of echoing the same LLM.
    """
    from ...families import model_family

    root = base_url.rstrip("/")
    root = root[:-3] if root.endswith("/v1") else root
    try:
        resp = httpx.get(f"{root}/v1/capacity", timeout=timeout)
        if resp.status_code != 200:
            return []
        data = resp.json()
    except (httpx.HTTPError, ValueError):
        return []

    candidates: list[str] = []
    for key in [*(data.get("cloud") or []), *(data.get("local") or [])]:
        name = str(key).strip()
        if name and name not in candidates:
            candidates.append(name)

    picked: list[str] = []
    seen_families: set[str] = set()
    # Pass 1: one model per family
    for key in candidates:
        fam = model_family(key)
        if fam not in seen_families:
            picked.append(key)
            seen_families.add(fam)
            if len(picked) >= count:
                return picked
    # Pass 2: fill remaining slots with other distinct models
    for key in candidates:
        if key not in picked:
            picked.append(key)
            if len(picked) >= count:
                break
    return picked
