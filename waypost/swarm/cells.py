"""Extraction of cell values from stored documents (docs/swarm-target-architecture.md, 3.1).

A research cell used to be an open agent loop: search, fetch, re-read
windows, quote, finish — 109 to 164 calls a run, three of its "answers"
were "placeholder", "Searching…" and a JSON fragment. Here the code finds
and fetches the candidates (Sourcer), and a model makes one choice per
(document part, family): for each cell, the id of the number token that is
its value, or ABSENT. The ids are the only things it can say: anything else
does not fit the call's schema and strikes that pair, never the document.
"""
from __future__ import annotations

import json
from urllib.parse import urlparse

from . import registry as reg
from .documents import span_text
from .llm import parse_json

ABSENT = "ABSENT"


def on_domains(url: str, domains: tuple[str, ...]) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in domains)


def queries(publisher: str, spec: dict, year: int) -> list[str]:
    """The publisher's search templates, filled from the spec (registry data)."""
    entity = reg.ENTITIES.get(spec["entity"], {}).get("names", {})
    out = []
    for template in reg.PUBLISHERS[publisher]["queries"]:
        out.append(template.format(year=year, entity_en=entity.get("en", spec["entity"]),
                                   entity_es=entity.get("es", entity.get("en", spec["entity"]))))
    return out


def doc_date(doc: dict) -> str:
    """For ranking: the publisher's date, else none (undated documents go last)."""
    return str(doc.get("modified_at") or doc.get("published_at") or "")


def _period_ok(cell: dict, span: dict) -> bool:
    # A forecast year stands in the text or in the headers of its span
    # (span["years"] covers both). A "latest" actual value has no year to
    # match: what the code requires is that the span dates it at all.
    if cell["period"] == "latest":
        return bool(span.get("years") or span.get("dates"))
    return int(cell["period"]) in span.get("years", [])


def relevant(doc: dict, cells: list[dict]) -> list[dict]:
    """Spans that hold a number and the period of some cell: what a value of
    these cells can be. Selection by content, not a limit."""
    return [s for s in doc["spans"] if s.get("numbers") and any(_period_ok(c, s) for c in cells)]


def parts(spans: list[dict], budget: int) -> list[list[dict]]:
    """The relevant spans cut to what fits one call (the models' context)."""
    out, current, used = [], [], 0
    for span in spans:
        size = len(span_text(span)) + 40 * (1 + len(span["numbers"]))
        if current and used + size > budget:
            out.append(current)
            current, used = [], 0
        current.append(span)
        used += size
    if current:
        out.append(current)
    return out


def offered(spans: list[dict]) -> dict:
    tokens = {n["id"]: (s["id"], n) for s in spans for n in s["numbers"]}
    return {"spans": {s["id"]: s for s in spans}, "tokens": tokens}


def schema(cells: list[dict], spans: list[dict]) -> dict:
    """A closed choice: this call's cell ids, token ids and span ids."""
    menu = offered(spans)
    return {"type": "object", "additionalProperties": False, "required": ["cells"], "properties": {
        "cells": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["cell_id", "value"],
            "properties": {
                "cell_id": {"enum": [c["id"] for c in cells]},
                "value": {"enum": [*menu["tokens"], ABSENT]},
                "span_ids": {"type": "array", "items": {"enum": list(menu["spans"])}}}}}}}


def prompt(cells: list[dict], spans: list[dict], doc: dict, labels: dict) -> tuple[str, str]:
    system = ("You read one document and pick values for cells. For each cell return its cell_id and, as "
              "value, the token id of the number in the document that is exactly that cell's value "
              "(the indicator, entity, kind and period must all match), or ABSENT when the document does "
              "not give it. In span_ids list the spans that show it (the token's own span and the headers "
              "or text that give its period). Use only ids listed below. Return JSON: "
              '{"cells": [{"cell_id": "...", "value": "<token id>|ABSENT", "span_ids": ["..."]}]}')
    body = {"document": {"url": doc["url"], "published_at": doc.get("published_at"),
                         "modified_at": doc.get("modified_at")},
            "cells": [{"cell_id": c["id"], "what": labels[c["id"]]} for c in cells],
            "spans": [{"span_id": s["id"], "text": span_text(s),
                       "numbers": {n["id"]: n["raw"] for n in s["numbers"]}} for s in spans]}
    return system, json.dumps(body, ensure_ascii=False)


def judge(raw: str, cells: list[dict], spans: list[dict]) -> dict:
    """Each cell of the call: ("proposed", proposal) | ("absent", None) |
    ("invalid", reason). An answer outside the type is invalid for every cell."""
    menu = offered(spans)
    ids = {c["id"]: c for c in cells}
    try:
        data = parse_json(str(raw))
        items = data["cells"] if isinstance(data, dict) else None
        if not isinstance(items, list):
            raise ValueError("no cells list")
    except (ValueError, KeyError, TypeError) as exc:
        return {c["id"]: ("invalid", f"not the call's type: {type(exc).__name__}") for c in cells}
    out = {}
    for item in items:
        if not isinstance(item, dict) or item.get("cell_id") not in ids or item["cell_id"] in out:
            continue
        cell = ids[item["cell_id"]]
        value = item.get("value")
        if value == ABSENT:
            out[cell["id"]] = ("absent", None)
            continue
        if value not in menu["tokens"]:
            out[cell["id"]] = ("invalid", "value is not a token id of this call")
            continue
        support = item.get("span_ids") if isinstance(item.get("span_ids"), list) else []
        if any(s not in menu["spans"] for s in support):
            out[cell["id"]] = ("invalid", "span id not of this call")
            continue
        home, token = menu["tokens"][value]
        support = list(dict.fromkeys([home, *support]))  # the token's own span is always support
        if not any(_period_ok(cell, menu["spans"][s]) for s in support):
            out[cell["id"]] = ("invalid", "the cell's period is not in the support spans")
            continue
        out[cell["id"]] = ("proposed", {"token_id": value, "raw": token["raw"], "value": token["value"],
                                        "span_ids": support[:12]})
    for cell in cells:
        out.setdefault(cell["id"], ("invalid", "cell missing from the answer"))
    return out


# ----- Ledger and Renderer: the report is a fold of the run's journal


def fold(events: list[dict]) -> list[dict]:
    """The cells as the journal (events.jsonl, append-only) says they are."""
    cells: dict = {}
    for e in events:
        kind = e.get("event")
        if kind == "cells_planned" and e.get("all"):
            cells = {c["id"]: dict(c) for c in e["all"]}
        elif kind == "cell_proposed" and e.get("cell") in cells:
            cells[e["cell"]].update(state="PROPOSED", proposal=e["proposal"])
        elif kind == "cell_not_found" and e.get("cell") in cells:
            cells[e["cell"]].update(state="NOT_FOUND", basis=e.get("basis"))
        elif kind == "cell_checked" and e.get("cell") in cells:
            cells[e["cell"]].update(state=e["state"], check=e.get("check") or {})
            if e["state"] == "QUEUED":
                cells[e["cell"]].pop("proposal", None)  # rejected by the check: reads on
    return list(cells.values())


_MARKS = {"ru": {"CONFIRMED": "подтверждено", "SINGLE": "одно извлечение", "DISPUTED": "расхождение",
                 "PROPOSED": "ещё не проверено", "QUEUED": "в работе", "NOT_FOUND": "не найдено"},
          "en": {"CONFIRMED": "confirmed", "SINGLE": "single extraction", "DISPUTED": "disputed",
                 "PROPOSED": "not yet checked", "QUEUED": "in progress", "NOT_FOUND": "not found"}}


def render(cells: list[dict], lang: str, quote_of) -> str:
    """The answer, by code: one row per feasible cell, its value, status,
    quote (the spans' text), URL and date; then what was not found, with why."""
    from . import spec as specs
    marks = _MARKS["ru" if lang == "ru" else "en"]
    ru = lang == "ru"
    head = ("| Издатель | Показатель | Период | Значение | Статус | Цитата | Источник | Дата |" if ru else
            "| Publisher | Indicator | Period | Value | Status | Quote | Source | Date |")
    rows = [head, "|" + "---|" * 8]
    missing = []
    for c in cells:
        if c["state"] == "INFEASIBLE":
            continue
        p = c.get("proposal")
        period = c["period"] if c["period"] != "latest" else ("последнее" if ru else "latest")
        what = f"{specs.label(c, lang).rsplit(',', 1)[0]}"
        if not p:
            if c["state"] == "NOT_FOUND":
                basis = c.get("basis") or {}
                tried = len(basis.get("documents") or [])
                why = (f"нет в {tried} опробованных документах издателя" if ru
                       else f"not in the {tried} publisher documents tried")
                if basis.get("budget"):
                    n = len(basis["budget"])
                    why += (f"; ещё {n} документ(ов) не читались: не вошли в бюджет вызовов" if ru
                            else f"; {n} more document(s) not read: outside the call budget")
                missing.append(f"- {specs.publisher_name(c['publisher'], lang)}: {specs.label(c, lang)} — {why}")
            continue
        value = p["raw"]
        check = c.get("check") or {}
        if c["state"] == "DISPUTED" and check.get("raw"):
            value += f" / {check['raw']}"
        quote = quote_of(p["span_ids"]).replace("|", "/")
        date = p.get("published_at") or p.get("modified_at") or "?"
        rows.append(f"| {specs.publisher_name(c['publisher'], lang)} | {what} | {period} | {value} | "
                    f"{marks.get(c['state'], c['state'])} | «{quote[:300]}» | {p['url']} | {str(date)[:10]} |")
    out = "\n".join(rows)
    if missing:
        out += "\n\n" + ("Не найдено:" if ru else "Not found:") + "\n" + "\n".join(missing)
    return out


# ----- Step 7: the document lattice and the LinkPicker
# A document's level is decided by code from its spans: data (a table cell
# with a number and a cell's period) 0, report (such a paragraph) 1, listing
# (neither) 2. A link is followed only into a document of a strictly lower
# level than the one it came from, so a chain of links is at most two long.

LEVELS = {"data": 0, "report": 1, "listing": 2}


def doc_type(doc: dict, cells: list[dict]) -> str:
    spans = relevant(doc, cells)
    if any(s["kind"] == "cell" for s in spans):
        return "data"
    return "report" if spans else "listing"


def link_menu(doc: dict, cells: list[dict], domains: tuple[str, ...], opened: set[str]) -> list[dict]:
    """Links the code offers: on the publisher's domains, not opened, and
    naming the indicator, an open cell's period, or the kind of value."""
    words = set(reg.INDICATORS[cells[0]["indicator"]]["terms"])
    words |= {str(c["period"]) for c in cells if c["period"] != "latest"}
    words |= set(reg.KIND_TERMS.get(cells[0]["kind"], ()))
    out = []
    for link in doc.get("links") or []:
        if link["url"] in opened or not on_domains(link["url"], domains):
            continue
        # The link's own words: a section heading is shared by every link under it.
        hay = (link["text"] + " " + link["url"]).lower()
        if any(w.lower() in hay for w in words):
            out.append(link)
    return out


def link_schema(links: list[dict], cells: list[dict]) -> dict:
    # At most one document per open cell is needed: that bounds the choice.
    return {"type": "object", "additionalProperties": False, "required": ["links"], "properties": {
        "links": {"type": "array", "maxItems": len(cells), "items": {"enum": [l["id"] for l in links]}}}}


def link_prompt(links: list[dict], cells: list[dict], doc: dict, labels: dict) -> tuple[str, str]:
    system = ("This page does not itself give the values below. Pick the links most likely to lead to a "
              "document (table, report, PDF, data page) that states them. Use only the link ids listed. "
              'Return JSON: {"links": ["<link id>", ...]}; an empty list if none fits.')
    body = {"page": {"url": doc["url"]}, "values_wanted": [labels[c["id"]] for c in cells],
            "links": [{"link_id": l["id"], "text": l["text"], "url": l["url"], "section": l.get("heading", "")}
                      for l in links]}
    return system, json.dumps(body, ensure_ascii=False)


def judge_links(raw: str, links: list[dict], cells: list[dict]) -> list[dict] | None:
    """The picked links, or None when the answer is outside the call's type."""
    ids = {l["id"]: l for l in links}
    try:
        data = parse_json(str(raw))
        picked = data["links"] if isinstance(data, dict) else None
        if not isinstance(picked, list) or len(picked) > len(cells) or any(p not in ids for p in picked):
            return None
    except (ValueError, KeyError, TypeError):
        return None
    return [ids[p] for p in dict.fromkeys(picked)]


# ----- The same closed choices asked of a decision model (/v1/systemone)

# One choice question holds at most 26 options: 25 of the menu and "none".
GROUP = 25


def tournament(decide, state: str, asks: dict) -> dict:
    """asks: {name: (instruction, [(key, text), ...], none_text)}. Each menu
    is cut into groups that fit one question; every group gives its best
    key or "none"; when more than one group gives a key, one more question
    chooses among those. Two calls at most, all names in each.
    Returns {name: ("pick", key) | ("none", None) | ("invalid", reason)}."""
    questions, maps = {}, {}
    for n, (name, (instruction, menu, none)) in enumerate(asks.items()):
        for g in range(0, len(menu), GROUP):
            chunk = menu[g:g + GROUP]
            q = f"q{n}g{g // GROUP}"
            questions[q] = {"type": "choice", "instructions": instruction,
                            "criteria": {**{f"o{i}": text for i, (_, text) in enumerate(chunk)}, "none": none}}
            maps[q] = (name, chunk)
    out = {name: ("none", None) for name in asks}
    winners: dict = {name: [] for name in asks}
    answers = decide(state, questions) if questions else {}
    for q, (name, chunk) in maps.items():
        pick = (answers.get(q) or {}).get("choice")
        if pick == "none":
            continue
        if not (isinstance(pick, str) and pick[1:].isdigit() and pick[0] == "o" and int(pick[1:]) < len(chunk)):
            out[name] = ("invalid", f"not an option of the question: {pick!r}")
            continue
        winners[name].append(chunk[int(pick[1:])])
    final = {}
    for n, (name, picks) in enumerate(winners.items()):
        if out[name][0] == "invalid":
            continue
        if len(picks) == 1:
            out[name] = ("pick", picks[0][0])
        elif picks:
            final[f"f{n}"] = (name, picks)
    if final:
        answers = decide(state, {q: {"type": "choice", "instructions": asks[name][0],
                                     "criteria": {f"o{i}": text for i, (_, text) in enumerate(picks)}}
                                 for q, (name, picks) in final.items()})
        for q, (name, picks) in final.items():
            pick = (answers.get(q) or {}).get("choice")
            if isinstance(pick, str) and pick[1:].isdigit() and pick[0] == "o" and int(pick[1:]) < len(picks):
                out[name] = ("pick", picks[int(pick[1:])][0])
            else:
                out[name] = ("invalid", f"not an option of the question: {pick!r}")
    return out


def spans_state(spans: list[dict]) -> str:
    return "\n".join(f"[{s['id']}] {span_text(s)}" for s in spans)


def value_asks(cells: list[dict], spans: list[dict], labels: dict) -> dict:
    """Per cell: the number tokens of the spans that can hold its period."""
    return {c["id"]: (f"Which number is exactly: {labels[c['id']]}?",
                      [(n["id"], f"{n['raw']} — in: {span_text(s)[:200]}")
                       for s in spans if _period_ok(c, s) for n in s["numbers"]],
                      "None of these numbers is this value") for c in cells}


def value_answer(choices: dict) -> str:
    """The choices as the extraction call's JSON, for judge(): an invalid
    choice leaves its cell out, which judge() strikes for this family."""
    return json.dumps({"cells": [{"cell_id": cid, "value": key if how == "pick" else ABSENT}
                                 for cid, (how, key) in choices.items() if how != "invalid"]})


def link_asks(links: list[dict], cells: list[dict], labels: dict) -> dict:
    return {c["id"]: (f"Which link most likely leads to a document (table, report, PDF, data page) "
                      f"that states: {labels[c['id']]}?",
                      [(l["id"], f"{l['text']} — {l['url']}") for l in links],
                      "None of these links") for c in cells}


def links_answer(choices: dict) -> str:
    """One link per cell at most: as judge_links() reads it; an invalid
    choice makes the whole answer out of type, as a bad JSON one would."""
    if any(how == "invalid" for how, _ in choices.values()):
        return "not a choice"
    return json.dumps({"links": list(dict.fromkeys(k for how, k in choices.values() if how == "pick"))})
