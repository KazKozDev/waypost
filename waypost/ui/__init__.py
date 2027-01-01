"""The web interface: Chat, Swarm and the Router section.

`pages/` holds the markup of Chat and Swarm, `static/` the styles, scripts
and images, and the modules here fill in server-side data.
"""
from __future__ import annotations

from .reports import models_html, probe_html, stats_html
from .router_pages import render_dashboard_html, render_providers_html, render_setup_html
from .shell import STATIC_DIR, FreshStaticFiles, body_of, page

__all__ = [
    "STATIC_DIR", "FreshStaticFiles", "models_html", "probe_html", "render_chat_html",
    "render_dashboard_html", "render_providers_html", "render_setup_html", "render_swarm_html", "stats_html",
]


def render_chat_html(*, moa: bool = False) -> str:
    title = "MoA" if moa else "Chat"
    body = body_of("chat").format(
        variant=" data-moa" if moa else "",
        heading="Mixture of Agents" if moa else "What can I help with?",
        subtitle=("<p>Models draft independently, refine each other’s work and combine it "
                  "into one answer.</p>") if moa else "",
        placeholder="Ask the models…" if moa else "Message Waypost…",
        flow='<div id="moa-flow"></div>' if moa else "",
        settings=('<button id="moa-settings" disabled class="quiet" type="button" '
                  'aria-haspopup="dialog">Auto · 7 calls</button>') if moa else "",
        hidden=" hidden" if moa else "",
    )
    styles = ("markdown", "chat", "moa") if moa else ("markdown", "chat")
    return page(title, title.lower(), body, css=styles, js="chat")


def render_swarm_html() -> str:
    return page("Swarm", "swarm", body_of("swarm"), css=("markdown", "swarm"), js="swarm")
