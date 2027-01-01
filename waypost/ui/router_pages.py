"""The Router section: Overview (/dashboard), Providers and Setup."""
from __future__ import annotations

from typing import Any

from .shell import esc, icon, page, router_tabs

CSS = ("router",)
WARN_SPEND_USD = 1
WARN_RETRY_PCT = 25
WARN_SUCCESS_PCT = 90
WARN_QUOTA_PCT = 80
MIN_OUTCOME_COVERAGE = 0.70
TOP_MODELS = 5
LAST_REQUESTS = 15


# ------------------------------------------------------------- shared parts

def figures(items: list[tuple[str, str, str, bool]]) -> str:
    """(label, value, note, warn) as a row of plain numbers."""
    return '<dl class="figures">' + "".join(
        f'<div><dt>{esc(label)}</dt><dd{" class=warn" if warn else ""}>{esc(value)}'
        f'<small>{esc(note)}</small></dd></div>'
        for label, value, note, warn in items) + "</dl>"


def line(label: str, value: object, note: str = "") -> str:
    note_html = f'<span class="note">{esc(note)}</span>' if note else ""
    return f'<div class="line"><span>{esc(label)}{note_html}</span><span>{esc(value)}</span></div>'


def table(head: list[str], rows: list[str], empty: str) -> str:
    """`head` entries ending with "#" are numeric columns."""
    cells = "".join(f'<th{" class=num" if h.endswith("#") else ""}>{esc(h.rstrip("#"))}</th>' for h in head)
    body = "".join(rows) or f'<tr><td class="soft" colspan="{len(head)}">{esc(empty)}</td></tr>'
    return f'<div class="scroll"><table><thead><tr>{cells}</tr></thead><tbody>{body}</tbody></table></div>'


def fold(key: str, title: str, note: str, body: str, *, opened: bool = False) -> str:
    return (f'<details data-key="{esc(key)}"{" open" if opened else ""}><summary><span>{esc(title)}</span>'
            f'<span class="end">{esc(note)}</span>{icon("down", "small")}</summary><div class="fold">{body}</div></details>')


def state(text: str, tone: str) -> str:
    return f'<span class="state"><i class="dot {tone}"></i>{esc(text)}</span>'


def router_page(title: str, active: str, body: str, *, live_seconds: int = 0) -> str:
    live = f' id="live-page" data-every="{live_seconds}"' if live_seconds else ""
    return page(title, active, f"""<div class="router"><div class="router-inner">
<div class="router-head"><h1>Router</h1>{router_tabs(active)}</div>
<div{live}>{body}</div>
</div></div>""", css=CSS)


def duration(ms: float, samples: int = 1) -> str:
    """Zero samples is "no data", not "instant"; a local answer runs into
    tens of seconds, and five-digit milliseconds hide the scale."""
    if not samples or not ms:
        return "no data"
    return f"{ms / 1000:.1f} s" if ms >= 1000 else f"{int(ms)} ms"


def money(usd: float) -> str:
    """A paid answer that cost a fraction of a cent is not "$0.00"."""
    return "<$0.01" if 0 < usd < 0.01 else f"${usd:,.2f}"


# ----------------------------------------------------------------- overview

def _busiest(models: list[dict]) -> str:
    rows = []
    for m in models[:TOP_MODELS]:
        calls, success = m.get("primary_calls", 0), m.get("success_rate_pct", 100.0)
        weak = " warn" if calls and success < WARN_SUCCESS_PCT else ""
        rows.append(f'<tr><td class="id">{esc(m.get("model", "—"))}</td><td class="num">{calls:,}</td>'
                    f'<td class="num{weak}">{success:.0f}%</td><td class="num">{duration(m.get("p50_ms", 0))}</td></tr>')
    return table(["Model", "Requests#", "Answered well#", "Typical time#"], rows, "No answers yet.")


def _model_details(models: list[dict]) -> str:
    rows = [f'<tr><td class="id">{esc(m.get("model", "—"))}</td><td>{esc(m.get("backend", "cloud"))}</td>'
            f'<td>{"yes" if m.get("thinking_supported") else "no"}</td>'
            f'<td class="num">{m.get("escalation_calls", 0):,}</td><td class="num">{duration(m.get("p50_ms", 0))}</td>'
            f'<td class="num">{duration(m.get("p95_ms", 0))}</td><td class="num">{m.get("total_tokens", 0):,}</td></tr>'
            for m in models[:TOP_MODELS]]
    return table(["Model", "Runs on", "Thinking", "Escalated#", "P50#", "P95#", "Tokens#"], rows, "No model execution data.")


def _flow(funnel: dict, total: int) -> str:
    incoming = funnel.get("in", total)
    near = (funnel.get("local", 0) + funnel.get("cache", 0)) / max(1, incoming) * 100
    steps = (("Came in", "in"), ("From cache", "cache"), ("Local models", "local"), ("Cloud models", "cloud"),
             ("Escalated", "escalated"), ("Failed", "failed"))
    return ("".join(line(label, f"{funnel.get(key, incoming if key == 'in' else 0):,}") for label, key in steps)
            + line("Local Hit Rate", f"{near:.0f}%", "Answered from the cache or on this Mac"))


def _quotas(quotas: list[dict]) -> str:
    rows = []
    for q in quotas:
        used = q.get("used_pct", 0)
        tight = used > WARN_QUOTA_PCT or q.get("is_blocked", False)
        tone = " warn" if tight else ""
        usage = (f'<span class="meter{tone}"><i style="width:{min(100, max(2, used)):.0f}%"></i></span>{used:.0f}%'
                 f' <span class="soft">{esc(q.get("used_summary", ""))}</span>' if used > 0
                 else f'Unused, {esc(q.get("remaining_summary", ""))}')
        rows.append(f'<tr><td class="id">{esc(q.get("provider", "—"))}</td><td>{usage}</td><td>{esc(q.get("burn_rate", "0/min"))}</td>'
                    f'<td>{esc(q.get("binding", "—"))}</td><td class="{tone.strip() or "soft"}">{esc(q.get("exhaustion_eta", "—"))}</td></tr>')
    return table(["Provider", "Used", "Rate", "Limit that binds", "Forecast"], rows, "No active quotas configured.")


def _traces(traces: list[dict]) -> str:
    rows = [f'<tr><td class="mono soft">{esc(t.get("time_str", ""))}</td><td class="id">{esc(t.get("path_summary", ""))}'
            f'{" · exploring" if t.get("is_exploration") else ""}<br><span class="mono soft">{esc(t.get("request_id", ""))}</span></td>'
            f'<td class="num">{t.get("duration_s", 0.0):.2f} s</td></tr>' for t in traces[:LAST_REQUESTS]]
    return table(["Time", "Path", "Took#"], rows, "No recent requests.")


def render_dashboard_html(data: dict[str, Any]) -> str:
    """Four numbers, the busiest models, and the rest one click away."""
    summary, lat = data.get("summary", {}), data.get("latencies", {})
    spend, models = data.get("spend_today") or {}, data.get("top_models", [])
    quotas, escalations = data.get("quotas", []), data.get("escalations", {})
    total, retried = summary.get("total_requests", 0), summary.get("escalation_rate_pct", 0.0)
    usd, unpriced = float(spend.get("usd") or 0.0), int(spend.get("unpriced_requests") or 0)
    coverage = data.get("outcome_coverage", 1.0)

    alerts = []
    if warning := data.get("urgent_warning"):
        alerts.append(warning)
    if coverage < MIN_OUTCOME_COVERAGE:
        alerts.append(f"Only {coverage * 100:.0f}% of answers have a known outcome, so the router learns slowly.")
    paid = spend.get("paid_requests", 0)
    head = figures([
        ("Requests", f"{total:,}", "last 24 hours", False),
        ("Spent today", money(usd) + ("+" if unpriced else ""),
         f"{paid} paid answer{'' if paid == 1 else 's'}" + (f", {unpriced} without a price" if unpriced else ""), usd >= WARN_SPEND_USD),
        ("Typical answer time", duration(lat.get("cloud_p50", 0), lat.get("cloud_n", 0)), "half of cloud answers are faster", False),
        ("Retried on a stronger model", f"{retried:.0f}%", "the first answer failed its check", retried >= WARN_RETRY_PCT),
    ])
    latency = "".join(line(f"{name} models", f"{duration(lat.get(key + '_p50', 0), lat.get(key + '_n', 0))} / {duration(lat.get(key + '_p95', 0), lat.get(key + '_n', 0))}",
                           f"{lat.get(key + '_n', 0):,} answers in 24 hours") for name, key in (("Local", "local"), ("Cloud", "cloud")))
    reasons = "".join(line(name, f"{count:,}") for name, count in escalations.items()) or line("No escalations recorded.", "")
    tight = sum(1 for q in quotas if q.get("used_pct", 0) > WARN_QUOTA_PCT or q.get("is_blocked"))
    body = f"""{"".join(f'<p class="alert">{esc(a)}</p>' for a in alerts)}{head}
<section class="sheet"><h2>Busiest models</h2>{_busiest(models)}</section>
<section class="sheet">
{fold("flow", "Request flow", f"{total:,} requests", _flow(summary.get("funnel", {}), total))}
{fold("latency", "Latency (P50 / P95)", duration(lat.get("cloud_p50", 0), lat.get("cloud_n", 0)), latency)}
{fold("reasons", "Escalation reasons", f"{sum(escalations.values()):,}", reasons)}
{fold("models", "Active Models (Top 5)", "", _model_details(models))}
{fold("quotas", "Binding Provider Quotas", f"{tight} nearly used up" if tight else f"{len(quotas)} limits, all fine", _quotas(quotas))}
{fold("traces", "Live Traces", f"last {min(LAST_REQUESTS, len(data.get('recent_traces', [])))}", _traces(data.get("recent_traces", [])))}
</section>
<section class="sheet">
<a class="line" href="/v1/models"><span>All models</span>{icon("right", "small")}</a>
<a class="line" href="/v1/probe"><span>Health and probes</span>{icon("right", "small")}</a>
<a class="line" href="/v1/stats"><span>Statistics and savings</span>{icon("right", "small")}</a>
</section>"""
    return router_page("Dashboard", "dashboard", body, live_seconds=4)


# ---------------------------------------------------------------- providers

def _provider_state(has_key: bool, paused: bool, usable: int | None) -> tuple[str, str]:
    """The word and the dot of a provider row. router.js keeps the same rule."""
    if paused:
        return "Paused", "warn"
    if not has_key:
        return "No key", ""
    if usable == 0:
        return "Key saved, no usable models", "warn"
    return "Connected", "ok"


def _provider_row(p: dict[str, Any]) -> str:
    pid, name, env = esc(p.get("id", "")), esc(p.get("name", "")), esc(p.get("env_var", ""))
    has_key, paused = bool(p.get("has_key")), bool(p.get("paused"))
    word, tone = _provider_state(has_key, paused, p.get("usable_models_count"))
    masked = esc(p.get("masked_key") or "")
    doc = esc(p.get("doc_url", ""))
    about = esc(p.get("description", ""))
    get_key = f' <a href="{doc}" target="_blank" rel="noopener noreferrer">Get a key</a>' if doc else ""
    return f"""<details class="provider" id="row-{pid}" data-key="{pid}" data-id="{pid}" data-name="{name}" data-env="{env}" data-has-key="{int(has_key)}" data-paused="{int(paused)}">
<summary><i class="dot {tone}"></i><span>{name}</span><span class="end">{word}</span>{icon("down", "small")}</summary>
<form class="editor">
  <input class="input mono" type="password" id="input-{pid}" aria-label="{name} API key" placeholder="{masked or "Paste " + env}" autocomplete="off">
  <button class="pill main">Save</button>
  <button class="pill" type="button" data-act="pause" id="pause-{pid}">{"Resume" if paused else "Pause"}</button>
  <button class="pill danger" type="button" data-act="remove" id="remove-{pid}"{"" if has_key else " hidden"}>Remove key</button>
  <p class="aside">{about}{get_key}</p>
</form></details>"""


def render_providers_html(data: dict[str, Any]) -> str:
    """Providers and their keys; the controls live inside the opened row."""
    providers, summary = data.get("providers", []), data.get("summary", {})
    keyless = data.get("keyless", [])
    connected, total = summary.get("configured_keys", 0), summary.get("total_providers", len(providers))
    rows = "".join(_provider_row(p) for p in providers)
    free_rows = "".join(
        '<div class="line"><span>' + state(k["name"], "ok" if k["usable"] else "") + "</span><span>"
        + (f"{k['usable']} of {k['models']} models" if k["usable"] else "Not available") + "</span></div>" for k in keyless)
    others = f'<section class="sheet"><h2>Other providers</h2>{free_rows}</section>' if keyless else ""
    return router_page("Providers", "providers", f"""
<p class="lead">{connected} of {total} keys saved, in .env and the macOS Keychain.</p>
<section class="sheet" aria-label="Providers &amp; API Keys">{rows}</section>{others}""")


# -------------------------------------------------------------------- setup

def _engine(e: dict[str, Any]) -> str:
    used, cap = e.get("mem_used_gb"), e.get("mem_limit_gb")
    # An engine nobody measured must not be dressed up as a zero.
    memory = ("Memory: not reported" if used is None
              else f"Memory: {used:.1f} GB" + (f" of {cap:.0f} GB" if cap else ""))
    return line(e.get("name", ""), e.get("model", ""), f"{e.get('warmup_status', 'ready')}. {memory}")


def render_setup_html(data: dict[str, Any]) -> str:
    """What the router runs with, as one list of disclosures."""
    subsystems, engines, keys = data.get("subsystems", []), data.get("engines", []), data.get("keys_health", [])
    health, beta, pricing = data.get("data_health", {}), data.get("beta_metric", {}), data.get("pricing", {})
    overlap = beta.get("beta", 0.05)

    subsystem_rows = "".join(
        f'<div class="line"><span>{esc(s.get("name", ""))}<span class="note">{esc(s.get("effect", "—"))}</span></span>'
        f'<span>{state(s.get("status", "off"), "ok" if s.get("status") == "on" else "warn")}</span></div>' for s in subsystems)
    tones = {"badge-pass": "ok", "badge-warn": "warn", "badge-fail": "bad"}
    key_rows = [f'<tr><td class="id">{esc(k.get("provider", ""))}</td><td>{state(k.get("key_status", "valid"), tones.get(k.get("key_badge", "badge-pass"), ""))}</td>'
                f'<td class="num">{k.get("model_count", 0)}</td><td class="soft mono">{esc(k.get("base_url", ""))}</td></tr>' for k in keys]
    subs_on = sum(s.get("status") == "on" for s in subsystems)
    keys_ok = sum(k.get("key_badge", "badge-pass") == "badge-pass" for k in keys)
    measured = float(pricing.get("usage_coverage_pct", 0.0) or 0.0)
    savings = (line("Saved against paid APIs", f"${pricing.get('saved_usd', 0.0):,.2f}")
               + line("Tokens routed", f"{pricing.get('total_tokens', 0):,}")
               + line("Requests with exact token counts", f"{measured:.1f}%",
                      f"{pricing.get('measured_requests', 0):,} of {pricing.get('total_requests', 0):,} requests")
               + line("Compared with", pricing.get("baseline", "Waypost commercial baseline v1")))
    learning = (line("Answers with a known outcome", f"{health.get('outcome_coverage', 1.0) * 100:.1f}%")
                + line("Recorded attempts", f"{health.get('attempt_log_count', 0):,}")
                + line("Share of requests used to explore", f"{health.get('exploration_rate_pct', 10.0):.1f}%"))
    ensemble = (line("Best single model is right (P_best)", f"{beta.get('p_best', 0.85):.3f}")
                + line("Models fail together (Beta)", f"{overlap:.3f}")
                + line("Ceiling of an ensemble (1 − Beta)", f"{1.0 - overlap:.3f}")
                + line("Verdict", beta.get("verdict", "Single best model sufficient; ensemble deferred.")))
    body = f"""
<section class="sheet">
<div class="line"><span>OpenAI-compatible API<span class="note">Use this base URL in any client</span></span><button class="quiet mono" type="button" id="copy-base" title="Copy">/v1</button></div>
</section>
<section class="sheet">
{fold("subsystems", "Router Subsystems", f"{subs_on} of {len(subsystems)} on", subsystem_rows, opened=True)}
{fold("engines", "Local Engines", "none" if engines and engines[0].get("model") == "—" else str(len(engines)), "".join(map(_engine, engines)))}
{fold("keys", "Provider Health", f"{keys_ok} of {len(keys)} healthy", table(["Provider", "Key", "Models#", "Base URL"], key_rows, "No providers configured."))}
{fold("learning", "Data Health and Exploration", f"{health.get('outcome_coverage', 1.0) * 100:.0f}% known", learning)}
{fold("ensemble", "Beta Measurement", "", ensemble)}
{fold("savings", "Pricing and Savings", f"${pricing.get('saved_usd', 0.0):,.2f} saved", savings)}
</section>"""
    return router_page("Setup", "setup", body, live_seconds=5)
