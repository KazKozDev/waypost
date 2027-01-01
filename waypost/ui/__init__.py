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


def render_chat_html() -> str:
    return page("Chat", "chat", body_of("chat"), css=("markdown", "chat"), js="chat")


def render_swarm_html() -> str:
    return page("Swarm", "swarm", body_of("swarm"), css=("markdown", "swarm"), js="swarm")
