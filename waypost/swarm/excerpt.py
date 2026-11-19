"""What an agent reads of a web page: the paragraphs that matter.

A fetched page went into the next prompt as its first 16000 characters —
menus, cookie notices and all — and every step after it carried that again.
A forecast table is rarely in the first screen of a central bank's page, so
agents re-read pages with offsets and the prompts grew to 12k tokens: too big
for Groq's 8K tokens-per-minute, 40 s a step on the local model.

The full page stays in the agent's history (read_observation brings back
any part of it, and evidence is checked against it); only the prompt gets
the excerpt, whole paragraphs in their original order, so a quote copied
from it is still a quote of the page.
"""
from __future__ import annotations

import json
import re

WEB_EXCERPT_LIMIT = 6000
RESEARCH_IDLE_STEPS = 6
_WORD = re.compile(r"[^\W\d_]{4,}", re.UNICODE)
_NUMBER = re.compile(r"\b(?:19|20)\d{2}\b|\d+[.,]\d+\s*%?|\d+\s*%")


def terms_of(*texts: str) -> set[str]:
    """Search terms: word stems of the task and the agent's own queries (the
    page's language is usually the query's, not the task's)."""
    out = set()
    for text in texts:
        for word in _WORD.findall(text or ""):
            out.add(word.casefold()[:6])
    return out


def _score(paragraph: str, terms: set[str]) -> float:
    low = paragraph.casefold()
    words = {w[:6] for w in _WORD.findall(low)}
    return len(words & terms) + 0.5 * len(_NUMBER.findall(paragraph))


def page_excerpt(observation: str, terms: set[str], limit: int = WEB_EXCERPT_LIMIT) -> str | None:
    """The observation with its page content cut to the relevant paragraphs,
    or None when it is not a long page."""
    try:
        data = json.loads(observation)
    except (TypeError, ValueError):
        return None
    content = data.get("content") if isinstance(data, dict) else None
    if not isinstance(content, str) or len(content) <= limit:
        return None
    paragraphs = [p.strip() for p in re.split(r"\n+", content) if p.strip()]
    ranked = sorted(range(len(paragraphs)), key=lambda i: (-_score(paragraphs[i], terms), i))
    keep, used = set(), 0
    for i in ranked:
        size = min(len(paragraphs[i]), 1200) + 6
        if used + size > limit:
            if used:
                continue
        keep.add(i)
        used += size
        if used >= limit:
            break
    parts, last = [], -2
    for i in sorted(keep):
        if i != last + 1 and parts:
            parts.append("[…]")
        parts.append(paragraphs[i][:1200])
        last = i
    data["content"] = "\n".join(parts)
    data["excerpt"] = (f"relevant paragraphs, {len(data['content'])} of {len(content)} chars; "
                       "read_observation with this observation_id and an offset gives the full text")
    return json.dumps(data, ensure_ascii=False)


def stalled_research_sources(history: list, terms: set[str]) -> list | None:
    """Search snippets are leads. Count web steps since the last new source
    passage, even when the agent rephrases its query or revisits another URL.
    Return excerpts for the write-up when the search stops making progress."""
    pages = {}
    read_sections = set()
    extracted = set()
    on_web = False
    idle = 0
    tool = None
    for item in history:
        if "action" in item:
            tool = item["action"].get("tool")
            continue
        if item.get("observation_id", "").startswith("repair-"):
            idle = 0  # keep the sources but give this repair its own turn
            continue
        if "observation" not in item:
            continue
        if tool in ("web_search", "fetch_url"):
            on_web = True
        if not on_web or tool not in ("web_search", "fetch_url", "read_observation", "run_python", "read_file"):
            continue
        idle += 1
        if tool == "web_search":
            continue
        try:
            page = json.loads(item["observation"])
        except (ValueError, TypeError):
            continue
        if not isinstance(page, dict) or page.get("error"):
            continue
        if tool in ("read_file", "run_python"):
            output = page.get("content") if tool == "read_file" else page.get("output")
            if output and not page.get("exit_code") and not page.get("timed_out") and output not in extracted:
                extracted.add(output)
                idle = 0
            continue
        if tool == "read_observation":
            section = page.get("url"), page.get("offset", 0)
            if section[0] and page.get("content") and section not in read_sections:
                read_sections.add(section)
                idle = 0
            continue
        if page.get("status") != 200 or not page.get("content"):
            continue
        key = (page.get("url"), page["content"])
        if key not in pages:
            pages[key] = item["observation"]
            idle = 0
    if idle < RESEARCH_IDLE_STEPS:
        return None
    excerpts = []
    for raw in list(pages.values())[-5:]:
        page = json.loads(page_excerpt(raw, terms, limit=1200) or raw)
        excerpts.append({"url": page.get("url"), "content": page["content"]})
    return excerpts
