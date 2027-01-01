"""Turning a tool-calling conversation into plain context for its last round."""
from __future__ import annotations


def flatten_tool_history(messages: list[dict], closing: str) -> list[dict]:
    """The last round has no tools: some providers refuse tool messages
    without tool definitions, and tool_choice "none" makes others fail when
    the model calls one anyway. The results become plain context — named
    web_*, which the guard treats as untrusted like a tool message."""
    out: list[dict] = []
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            asked = ", ".join(
                f"{c.get('function', {}).get('name')}({c.get('function', {}).get('arguments', '')})"
                for c in m["tool_calls"]
            )
            out.append({"role": "assistant", "content": (m.get("content") or "") + f"\n[searched: {asked}]"})
        elif m.get("role") == "tool":
            out.append({"role": "user", "name": "web_results",
                        "content": f"Search result ({m.get('name', 'search')}):\n{m.get('content', '')}"})
        else:
            out.append(m)
    out.append({"role": "user", "name": "web_results", "content": closing})
    return out
