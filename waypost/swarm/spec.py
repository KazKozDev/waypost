"""A request as typed cells, and whether each can be done, before any agent starts.

A cell is one value the user asked for: indicator × entity × period × kind ×
publisher. The code reads the periods, the indicator, the entity and the
kind from the request text; every literal it keeps is found in that text.
Publishers come from the registry (registry.py). A model is asked one thing
only — which organisations the request names that the registry does not
know — because code cannot recognise a name it has never seen.

Feasibility is a lookup, not research: a cell no profile covers gets the
state INFEASIBLE with the profile as its basis. Where the user named a
publisher for something it does not publish, the nearest thing it does
publish (the euro area for a country, actual data for a forecast) is offered
as a substitute cell, marked as such.
"""
from __future__ import annotations

import re

from . import registry as reg

FORECAST_WORDS = ("прогноз", "forecast", "projection", "outlook", "previsi", "proyecc", "projected")
_YEAR = re.compile(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)")
_RANGE = re.compile(r"(?<!\d)(20\d{2})\s*(?:–|—|-|по|to|a|hasta)\s*(20\d{2})(?!\d)")


def _has(text: str, alias: str) -> bool:
    """An alias at the start of a word: stems ('испани') match their forms,
    short names ('ine', 'imf') do not match inside other words."""
    return re.search(r"(?<!\w)" + re.escape(alias), text) is not None


def language(text: str) -> str:
    cyr = len(re.findall(r"[а-яё]", text.lower()))
    lat = len(re.findall(r"[a-z]", text.lower()))
    if cyr > lat:
        return "ru"
    return "es" if re.search(r"[ñ¿¡]|\b(el|la|los|de la|inflación)\b", text.lower()) else "en"


def periods(text: str) -> list[int]:
    """Years the request names: single years and ranges, both written out in it."""
    years = {int(y) for y in _YEAR.findall(text)}
    for a, b in _RANGE.findall(text):
        a, b = int(a), int(b)
        if a <= b:
            years.update(range(a, b + 1))
    return sorted(years)


def parse(text: str) -> dict | None:
    """What code can read from the request. None: not a request for values
    of a known indicator for a known entity, and the cell path does not
    apply (the swarm works on it as before)."""
    low = text.lower()
    indicators = [k for k, v in reg.INDICATORS.items() if any(_has(low, a) for a in v["aliases"])]
    entities = [k for k, v in reg.ENTITIES.items() if any(_has(low, a) for a in v["aliases"])]
    years = periods(text)
    publishers = [k for k, v in reg.PUBLISHERS.items() if any(_has(low, a) for a in v["aliases"])]
    if not indicators or not entities or not years or not publishers:
        return None
    kind = "forecast" if any(w in low for w in FORECAST_WORDS) else "actual"
    # The entity the values are for is the first named that is not only a
    # publisher's scope; the euro area counts only when it is all there is.
    entity = next((e for e in entities if e != "EA"), entities[0])
    return {"indicator": indicators[0], "entity": entity, "periods": years, "kind": kind,
            "publishers": publishers, "language": language(text)}


def _coverage(publisher: str, indicator: str, entity: str, kind: str):
    for indicators, entities, k, horizon, basis in reg.PUBLISHERS[publisher]["coverage"]:
        if indicator in indicators and k == kind and ("*" in entities or entity in entities):
            return horizon, basis
    return None


def _in_horizon(horizon, period: int, year: int) -> bool:
    return horizon != "latest" and year + horizon[0] <= period <= year + horizon[1]


def cells(spec: dict, year: int) -> list[dict]:
    """Every cell of the request, each with its state after the registry:
    QUEUED (it can be looked up) or INFEASIBLE (with the reason), and the
    substitutes a named publisher can offer instead."""
    out: list[dict] = []
    ind, ent, kind = spec["indicator"], spec["entity"], spec["kind"]

    def add(publisher, entity, k, period, state, basis, substitute_for=None):
        cid = f"{publisher}.{entity}.{k}.{period}"
        if any(c["id"] == cid for c in out):
            return
        out.append({"id": cid, "publisher": publisher, "indicator": ind, "entity": entity, "kind": k,
                    "period": period, "state": state, "basis": basis,
                    **({"substitute_for": substitute_for} if substitute_for else {})})

    for publisher in spec["publishers"]:
        found = _coverage(publisher, ind, ent, kind)
        for period in spec["periods"]:
            if found and _in_horizon(found[0], period, year):
                add(publisher, ent, kind, period, "QUEUED", found[1])
            elif found:
                add(publisher, ent, kind, period, "INFEASIBLE",
                    f"outside the publisher's horizon ({found[1]})")
            else:
                add(publisher, ent, kind, period, "INFEASIBLE",
                    f"{publisher} does not publish {kind} {ind} for {ent} (registry)")
        if found:
            continue
        # What the publisher does publish in place of what was asked.
        if ent in reg.EURO_AREA and (area := _coverage(publisher, ind, "EA", kind)):
            for period in spec["periods"]:
                if _in_horizon(area[0], period, year):
                    add(publisher, "EA", kind, period, "QUEUED", area[1], substitute_for=ent)
        elif kind == "forecast" and (actual := _coverage(publisher, ind, ent, "actual")):
            add(publisher, ent, "actual", "latest", "QUEUED", actual[1], substitute_for="forecast")
    return out


def label(cell: dict, lang: str) -> str:
    ind = reg.INDICATORS[cell["indicator"]]["names"].get(lang) or reg.INDICATORS[cell["indicator"]]["names"]["en"]
    ent = reg.ENTITIES[cell["entity"]]["names"].get(lang) or reg.ENTITIES[cell["entity"]]["names"]["en"]
    kind = {"ru": {"forecast": "прогноз", "actual": "факт"}, "es": {"forecast": "previsión", "actual": "dato"}}
    k = kind.get(lang, {}).get(cell["kind"], cell["kind"])
    period = cell["period"] if cell["period"] != "latest" else {"ru": "последнее значение",
                                                                "es": "último dato"}.get(lang, "latest value")
    return f"{ind}, {ent}, {k}, {period}"


def publisher_name(publisher: str, lang: str) -> str:
    names = reg.PUBLISHERS[publisher]["names"]
    return names.get(lang) or names["en"]


def subtask_goal(publisher: str, group: list[dict], lang: str) -> str:
    """What a publisher's subtask must find: exactly its cells, from its domains."""
    domains = ", ".join(reg.PUBLISHERS[publisher]["domains"])
    lines = "\n".join(f"- {label(c, lang)}" for c in group)
    if lang == "ru":
        return (f"Найди в публикациях {publisher_name(publisher, lang)} ({domains}) ровно эти значения и "
                f"дату публикации документа, где каждое из них стоит:\n{lines}")
    return (f"Find in the publications of {publisher_name(publisher, lang)} ({domains}) exactly these values "
            f"and the publication date of the document each appears in:\n{lines}")


def infeasible_report(all_cells: list[dict], lang: str) -> str:
    rows = [c for c in all_cells if c["state"] == "INFEASIBLE"]
    if not rows:
        return ""
    head = "Невыполнимо по реестру издателей:" if lang == "ru" else "Not available from these publishers:"
    return head + "\n" + "\n".join(f"- {publisher_name(c['publisher'], lang)}: {label(c, lang)} — {c['basis']}"
                                   for c in rows)
