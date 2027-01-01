"""HTML views of the JSON endpoints: models, probes, statistics."""
from __future__ import annotations

from typing import Any

from .router_pages import figures, line, router_page, state, table
from .shell import esc

_TIERS = (("S", "small and fast"), ("M", "general"), ("L", "large, reasoning"))
_GOOD = {"healthy", "ok", "online", "closed"}
_BAD = {"dead", "failed", "error", "no_key", "open"}


def _tone(status: str) -> str:
    return "ok" if status in _GOOD else "bad" if status in _BAD else ""


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def models_html(data: dict[str, Any]) -> str:
    counts, backends, models = data.get("counts", {}), data.get("backends", []), data.get("models", [])
    total = counts.get("total", len(models))
    engines = "".join(
        f'<div class="line"><span>{esc(b.get("name"))}<span class="note mono">{esc(b.get("url", ""))}</span></span>'
        f'<span>{state(b.get("status", "offline"), _tone(b.get("status", "offline")))} · {b.get("models_count", 0)} models</span></div>'
        for b in backends)
    rows = []
    for m in models:
        tier = str(m.get("tier", "auto"))
        kind, free = "local" if m.get("is_local") else "cloud", bool(m.get("free"))
        source = m.get("free_source") or ""
        note = " ".join(x for x in (source if source not in ("unknown", "builtin", "—") else "", m.get("free_detail") or "") if x)
        rows.append(
            f'<tr data-kind="{kind}" data-free="{str(free).lower()}" data-tier="{esc(tier.lower())}">'
            f'<td class="id">{esc(m["id"])}<br><span class="soft">{esc(m.get("provider", "—"))}</span></td><td>{esc(tier)}</td>'
            f'<td class="num">{str(m["ctx"] // 1000) + "K" if m.get("ctx") else "—"}</td><td>{"free" if free else "paid"}, {kind}</td>'
            f'<td>{state("active" if m.get("selectable") else "standby", "ok" if m.get("selectable") else "")}</td><td class="soft">{esc(note)}</td></tr>')
    filters = "".join(
        f'<button type="button" data-filter="{key}" aria-pressed="{str(key == "all").lower()}">{label}</button>'
        for key, label in (("all", "All"), ("cloud", "Cloud"), ("local", "Local"), ("free", "Free"),
                           ("tier-s", "S"), ("tier-m", "M"), ("tier-l", "L")))
    engine_sheet = f'<section class="sheet"><h2>Local engines</h2>{engines}</section>' if engines else ""
    # /v1/local and /v1/pricing share this page but do not count everything.
    numbers = [("Models", str(total), "known to the router", False),
               ("Cloud", str(sum(not m.get("is_local") for m in models)), "over the network", False),
               ("Free", str(sum(bool(m.get("free")) for m in models)), "cost nothing", False)] if models else []
    if backends:
        online = sum(b.get("status") == "online" for b in backends)
        numbers = [*numbers, ("Local engines", f"{online} of {len(backends)}", "running now", False)]
    return router_page("Models & Providers".replace("&", "&amp;"), "models", f"""
<p class="lead">Models &amp; Providers the router knows. As JSON: <code>curl http://127.0.0.1:8080/v1/models</code></p>
{figures(numbers)}
{engine_sheet}
<div class="tools"><div class="switch small" id="model-filters" role="group" aria-label="Filter models">{filters}</div>
<input class="input" id="model-search" placeholder="Find a model" aria-label="Find a model"><a class="pill" href="/v1/local?refresh=true">Scan engines</a></div>
<section class="sheet" id="models-table">{table(["Model", "Tier", "Context#", "Cost", "Used", "Notes"], rows, "No models.")}</section>""")


def probe_html(data: dict[str, Any]) -> str:
    summary = data.get("summary", {})
    by_tier, active = summary.get("by_tier", {}), data.get("filters", {}).get("tier") or "ALL"
    cards = []
    for name, about in _TIERS:
        t = by_tier.get(name, {})
        speed = f"{t['avg_ttft_ms']} ms to first token" if t.get("avg_ttft_ms") else "not measured"
        cards.append((f"Tier {name}, {about}", f"{t.get('healthy', 0)} of {t.get('total', 0)}",
                      f"healthy. {speed}. {t.get('degraded', 0)} degraded, {t.get('dead', 0)} dead, {t.get('no_key', 0)} without a key", False))
    circuits = "".join(f'<div class="line"><span>{esc(p)}</span><span>{state(st, _tone(st))}</span></div>'
                       for p, st in sorted(data.get("breakers", {}).items())) or line("Every provider answers normally.", "")
    rows = []
    for r in data.get("probes", []):
        status, ttft = str(r.get("status", "unknown")).lower(), r.get("ttft_p50_ms")
        caps = ", ".join(c for c in r.get("caps", []) if c != "stream") or "—"
        rows.append(f'<tr><td class="id">{esc(r.get("model_id"))}<br><span class="soft">{esc(r.get("provider"))}</span></td><td>{esc(str(r.get("tier", "M")).upper())}</td>'
                    f'<td>{state(status, _tone(status))}</td><td class="num">{"~" if r.get("ttft_estimated") else ""}{f"{round(ttft)} ms" if ttft else "—"}</td>'
                    f'<td class="soft">{esc(caps)}</td><td class="soft">{esc(r.get("error") or r.get("sample") or "OK")}</td></tr>')
    tabs = "".join(
        f'<a href="/v1/probe{"" if key == "ALL" else "?tier=" + key}"{" aria-current=page" if key == active else ""}>{label}</a>'
        for key, label in (("ALL", "All"), *((t, f"Tier {t}") for t, _ in _TIERS)))
    again = "/v1/probe?refresh=true" + (f"&amp;tier={esc(active)}" if active != "ALL" else "")
    return router_page("Health &amp; Probes", "probe", f"""
<p class="lead">Health &amp; Probes: which models answer, and how fast. As JSON: <code>curl http://127.0.0.1:8080/v1/probe</code></p>
{figures(cards)}
<div class="tools"><nav class="switch small" aria-label="Tier">{tabs}</nav><a class="pill" href="{again}">Run live probe</a></div>
<section class="sheet">{table(["Model", "Tier", "Status", "First token#", "Can do", "Details"], rows, "No models match the filter.")}</section>
<section class="sheet"><h2>Provider circuit breakers</h2>{circuits}</section>""")


def stats_html(s: dict[str, Any]) -> str:
    run, cascade, hedging = s.get("executor", {}), s.get("cascade", {}), s.get("hedging", {})
    savings, idem = s.get("savings", {}), s.get("idempotency", {})
    saved = savings.get("total_saved_usd", 0.0)
    rows = [f'<tr><td class="id">{esc(r["offering"])}</td><td class="num">{r.get("attempts", 0):,}</td><td class="num">{_pct(r.get("success_rate", 0))}</td>'
            f'<td class="num">{round(r.get("avg_latency_ms", 0)):,} ms</td><td class="num">{r.get("tokens", 0):,}</td></tr>'
            for r in sorted(s.get("last_24h", []), key=lambda x: x.get("attempts", 0), reverse=True)]
    reasons = ", ".join(f"{k}: {v}" for k, v in cascade.get("reasons", {}).items()) or "—"
    return router_page("Analytics &amp; Stats", "stats", f"""
<p class="lead">Analytics &amp; Telemetry. As JSON: <code>curl http://127.0.0.1:8080/v1/stats</code></p>
{figures([("Saved", f"${saved:,.2f}", "estimate", False), ("Requests", f"{run.get('requests', 0):,}", "this session", False),
          ("Exact cache", _pct(s.get("cache_hit_rate", 0)), "of requests", False), ("Semantic cache", _pct(s.get("semantic_hit_rate", 0)), "of requests", False)])}
<section class="sheet"><h2>Cost Savings vs Paid Commercial APIs</h2>
{line("Saved", f"${saved:,.2f}", f"{savings.get('total_tokens', 0):,} tokens in {savings.get('total_requests', 0):,} requests")}
{line("Compared with", "GPT-4o-mini (S), Claude 3.5 Sonnet (M), OpenAI o1 (L)")}
{line("Paid answers this session", run.get("billed", 0))}</section>
<section class="sheet"><h2>Retries and optimization</h2>
{line("Escalated to a stronger model", f"{cascade.get('escalations', 0):,} of {cascade.get('answers', 0):,} ({_pct(cascade.get('escalation_rate', 0))})", reasons)}
{line("Escalation pays off", "yes" if cascade.get("profitable") else "no")}
{line("Hedged requests", f"{hedging.get('hedged', 0):,} of {hedging.get('attempts', 0):,} ({_pct(hedging.get('rate', 0))})", f"{run.get('hedges', 0)} fired this session")}
{line("Replayed answers", f"{idem.get('replays', 0):,}", f"{idem.get('stored', 0):,} kept")}
{line("Context compression", s.get("compression", {}).get("mode", "—"))}
{line("Embeddings", s.get("embeddings", {}).get("backend", "—"))}</section>
<section class="sheet"><h2>Last 24 hours</h2>{table(["Model", "Attempts#", "Success#", "Average time#", "Tokens#"], rows, "No data.")}</section>""")
