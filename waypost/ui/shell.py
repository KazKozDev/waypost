"""The frame every page shares: head, top bar, icons, menus and dialog.

Styles, scripts and images are plain files under ``static/``, served by the
app at ``/static``. Python only fills in the data.
"""
from __future__ import annotations

import html
from functools import lru_cache
from pathlib import Path

from starlette.responses import Response
from starlette.staticfiles import StaticFiles

UI_DIR = Path(__file__).parent
STATIC_DIR = UI_DIR / "static"

_ICONS = {
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "up": '<path d="M12 19V5M6 11l6-6 6 6"/>',
    "stop": '<rect x="7" y="7" width="10" height="10" rx="2" fill="currentColor" stroke="none"/>',
    "down": '<path d="m6 9 6 6 6-6"/>',
    "right": '<path d="m9 6 6 6-6 6"/>',
    "left": '<path d="m15 6-6 6 6 6"/>',
    "close": '<path d="m6 6 12 12M18 6 6 18"/>',
    "check": '<path d="m5 12.5 4.5 4.5L19 7.5"/>',
    "more": '<path d="M5 12h.01M12 12h.01M19 12h.01" stroke-width="2.6"/>',
    "router": '<path d="M3 7h3M11 7h10M3 17h10M18 17h3"/><circle cx="8.5" cy="7" r="2.5"/><circle cx="15.5" cy="17" r="2.5"/>',
    "attach": '<path d="m20.5 11.5-8.6 8.6a5.5 5.5 0 0 1-7.8-7.8l8.6-8.6a3.7 3.7 0 0 1 5.2 5.2l-8.6 8.6a1.8 1.8 0 0 1-2.6-2.6l7.9-7.9"/>',
    "search": '<circle cx="11" cy="11" r="6.5"/><path d="m20 20-4.3-4.3"/>',
    "good": '<path d="M7 11v9H4v-9zM7 11l4-7.5c1.6 0 2.5 1.2 2.2 2.8L12.6 10H18a2 2 0 0 1 2 2.4l-1.2 6A2 2 0 0 1 16.8 20H7"/>',
    "bad": '<path d="M17 13V4h3v9zM17 13l-4 7.5c-1.6 0-2.5-1.2-2.2-2.8L11.4 14H6a2 2 0 0 1-2-2.4l1.2-6A2 2 0 0 1 7.2 4H17"/>',
    "link": '<path d="M8 16 17 7M9.5 7H17v7.5"/>',
}
_SPRITE = ('<svg class="sr" aria-hidden="true">'
           + "".join(f'<symbol id="i-{name}" viewBox="0 0 24 24">{path}</symbol>'
                     for name, path in _ICONS.items()) + "</svg>")

_NATIVE_FLAG = ("<script>if(navigator.userAgent.includes('WaypostApp'))"
                "document.documentElement.classList.add('macos-app')</script>")

_MODES = (("chat", "Chat", "/chat"), ("swarm", "Swarm", "/swarm"), ("moa", "MoA", "/moa"))
_ROUTER_TABS = (("dashboard", "Overview", "/dashboard"),
                ("providers", "Providers", "/providers"),
                ("setup", "Setup", "/setup"))


class FreshStaticFiles(StaticFiles):
    """Static files the browser revalidates on every load, so an updated app
    never runs last week's script. Unchanged files answer 304."""

    async def get_response(self, path, scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def esc(value: object) -> str:
    return html.escape(str(value))


def icon(name: str, cls: str = "") -> str:
    return f'<svg class="icon {cls}" aria-hidden="true"><use href="#i-{name}"/></svg>'


def _tabs(items: tuple, active: str, label: str) -> str:
    links = "".join(
        f'<a href="{href}"{" aria-current=" + chr(34) + "page" + chr(34) if key == active else ""}>{text}</a>'
        for key, text, href in items)
    return f'<nav class="switch" aria-label="{label}">{links}</nav>'


def router_tabs(active: str) -> str:
    return _tabs(_ROUTER_TABS, active, "Router")


def top_bar(active: str) -> str:
    in_router = ' aria-current="page"' if active not in {key for key, _, _ in _MODES} else ""
    return f"""<header class="topbar">
  <a class="brand" href="/chat" aria-label="Waypost"><img src="/static/img/mark.svg" alt="" draggable="false"><span>Waypost</span></a>
  {_tabs(_MODES, active, "Main")}
  <div class="topbar-end">
    <button class="quiet" type="button" data-menu="pool" data-align="end" aria-haspopup="true" aria-expanded="false" title="Provider pool"><i class="dot" id="status-dot"></i><span id="status-count">…</span></button>
    <a class="knob" href="/dashboard" aria-label="Router" title="Router"{in_router}>{icon("router")}</a>
  </div>
</header>"""


_OVERLAYS = """<div class="popover" id="pool" aria-label="Provider pool" data-keep hidden>
  <div class="group" id="pool-title">Reading the pool…</div>
  <div id="pool-list"></div>
  <hr>
  <dl class="pool-foot">
    <dt>Spent today</dt><dd id="pool-spend">—</dd>
    <dt>Policy</dt><dd id="pool-policy">—</dd>
    <dt>Local model</dt><dd id="pool-local">—</dd>
  </dl>
</div>
<dialog id="confirm" aria-labelledby="confirm-title"><h2 id="confirm-title"></h2><p></p>
  <form method="dialog"><button class="pill" value="no">Cancel</button><button class="pill danger" value="yes"></button></form>
</dialog>
<div class="toast" id="toast" role="status" hidden></div>"""


def page(title: str, active: str, body: str, *, css: tuple[str, ...] = (), js: str = "router") -> str:
    """A whole document: the glass casing, the top bar and `body` on the stage."""
    styles = "".join(f'<link rel="stylesheet" href="/static/css/{name}.css">'
                     for name in ("tokens", "base", *css))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Waypost — {title}</title>
<link rel="icon" href="/static/img/mark.svg">
{_NATIVE_FLAG}
{styles}
<script type="module" src="/static/js/status.js"></script>
<script type="module" src="/static/js/{js}.js"></script>
</head><body>{_SPRITE}
<div class="casing">
{top_bar(active)}
<main class="stage">
{body}
</main>
</div>
{_OVERLAYS}
</body></html>"""


@lru_cache(maxsize=None)
def body_of(name: str) -> str:
    return (UI_DIR / "pages" / f"{name}.html").read_text(encoding="utf-8")
