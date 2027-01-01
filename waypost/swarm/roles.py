"""What each swarm role asks of a model.

Requirements, not model names: the pool changes with quotas and outages,
and the router chooses among what is alive. A role reaches the router as
task_class (the class whose manifest quality and routing rules apply) and
work_role (the bandit learns per class and role, from checkers' verdicts:
which model builds well is not which model checks well).

Thinking and tier L make a paid model lead (router._worth_paying), so
every step of such a role spends the subscription or coupon first. Only
decide asks for that on its first attempt; analyze asks on a retry.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RoleNeeds:
    task_class: str
    first_tier: str = "M"
    retry_tier: str = "L"
    thinking: bool = False
    retry_thinking: bool = False


ROLES: dict[str, RoleNeeds] = {
    "build": RoleNeeds("code"),
    "check": RoleNeeds("reasoning"),
    "research": RoleNeeds("extraction"),
    "analyze": RoleNeeds("reasoning", retry_thinking=True),
    "write": RoleNeeds("chat"),
    "decide": RoleNeeds("reasoning", first_tier="L", thinking=True),
}

# The router's learning key for a checker: one model judging another's
# work is its own skill, apart from doing that work.
VERIFY_ROLE = "verify"


def agent_hints(kind: str, attempt: int) -> dict:
    """Request fields for an agent's attempt at a task of this kind.
    "auto" (and anything unknown) keeps the classifier's guess."""
    retry = attempt > 1
    needs = ROLES.get(kind)
    if needs is None:
        return {"tier_hint": "L" if retry else "M"}
    hints: dict = {"tier_hint": needs.retry_tier if retry else needs.first_tier,
                   "task_class": needs.task_class, "work_role": kind}
    if needs.thinking or (retry and needs.retry_thinking):
        hints["thinking_mode"] = True
    return hints


def checker_hints(kind: str) -> dict:
    """Request fields for an independent checker of a task of this kind."""
    needs = ROLES.get(kind)
    hints: dict = {"tier_hint": "M", "work_role": VERIFY_ROLE}
    if needs is not None:
        hints["task_class"] = needs.task_class
    return hints
