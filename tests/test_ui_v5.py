"""The pages of the web interface, their navigation and their static files."""
import re
import tempfile
import tomllib
from pathlib import Path

from fastapi.testclient import TestClient

from waypost.server import app


def test_ui_v5_three_tabs_rendering(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = str(Path(tmpdir) / "test.db")
        monkeypatch.setenv("ROUTER_DB_PATH", db_path)
        monkeypatch.setenv("ROUTER_MANIFEST_PATH", "config/providers.yaml")
        monkeypatch.setenv("ROUTER_ENABLE_DISCOVERY", "false")
        monkeypatch.setenv("ROUTER_ENABLE_EXPLORATION", "false")
        with TestClient(app) as client:
            # 1. Chat Tab
            r_chat = client.get("/chat")
            assert r_chat.status_code == 200
            assert "text/html" in r_chat.headers["content-type"]
            assert "Waypost — Chat" in r_chat.text
            for url in ("/chat", "/swarm", "/moa", "/dashboard"):
                assert f'href="{url}"' in r_chat.text

            r_moa = client.get("/moa")
            assert r_moa.status_code == 200
            assert 'href="/moa" aria-current="page">MoA</a>' in r_moa.text
            assert "Mixture of Agents" in r_moa.text
            assert 'id="moa-settings"' in r_moa.text
            assert 'id="moa-settings"' not in r_chat.text

            # 2. Dashboard Tab
            r_dash = client.get("/dashboard")
            assert r_dash.status_code == 200
            assert "text/html" in r_dash.headers["content-type"]
            assert "Waypost — Dashboard" in r_dash.text
            assert "Binding Provider Quotas" in r_dash.text
            assert "Local Hit Rate" in r_dash.text
            assert "Latency (P50 / P95)" in r_dash.text
            assert "Active Models (Top 5)" in r_dash.text
            assert "Live Traces" in r_dash.text

            # 3. Setup Tab
            r_setup = client.get("/setup")
            assert r_setup.status_code == 200
            assert "text/html" in r_setup.headers["content-type"]
            assert "Waypost — Setup" in r_setup.text
            assert "Router Subsystems" in r_setup.text
            assert "Local Engines" in r_setup.text
            assert "Provider Health" in r_setup.text
            assert "Data Health and Exploration" in r_setup.text
            assert "Beta Measurement" in r_setup.text


ROUTER_PAGES = ("dashboard", "providers", "setup")


def _nav(page, label):
    return page.split(f'aria-label="{label}"', 1)[1].split("</nav>", 1)[0]


def test_shared_navigation_and_provider_status():
    from waypost import ui

    pages = {
        "chat": ui.render_chat_html(),
        "moa": ui.render_chat_html(moa=True),
        "swarm": ui.render_swarm_html(),
        "dashboard": ui.render_dashboard_html({}),
        "providers": ui.render_providers_html({}),
        "setup": ui.render_setup_html({}),
    }
    for active, page in pages.items():
        header = page.split("<header", 1)[1].split("</header>", 1)[0]
        for url in ("/chat", "/swarm", "/moa", "/dashboard"):
            assert f'href="{url}"' in header
        # The status is a live count that opens the list of providers.
        assert 'id="status-count"' in header and 'data-menu="pool"' in header
        assert 'id="pool"' in page
        here = re.findall(r'href="(/\w+)"[^>]*aria-current="?page"?', page)
        assert f"/{active}" in here, (active, here)
        if active in ROUTER_PAGES:
            for other in ROUTER_PAGES:
                assert f'href="/{other}"' in page.split('class="router-head"', 1)[1].split("</nav>", 1)[0]


def test_swarm_groups_actions_and_views_behind_disclosures():
    from waypost.ui import render_swarm_html

    page = render_swarm_html()
    menu = page.split('id="run-actions"', 1)[1].split("</div>", 1)[0]
    for item in ("new-button", "pause-button", "resume-button", "interrupt-button", "delete-button"):
        assert f'id="{item}"' in menu
    side = page.split('<aside class="side" id="side"', 1)[1]
    assert " hidden" in side.split(">", 1)[0]
    assert 'id="side-nav"' in side and 'id="add-agent"' in side.split("</aside>", 1)[0]


def test_provider_keys_are_collapsed_by_default():
    from waypost.ui import render_providers_html

    page = render_providers_html({"providers": [{"id": "test", "name": "Example"}]})
    row = page.split('<details class="provider"', 1)[1].split("</details>", 1)[0]
    summary, editor = row.split("</summary>")
    assert " open" not in summary and "Example" in summary
    assert 'type="password"' in editor and 'id="pause-test"' in editor
    # Without a key there is nothing to remove.
    assert re.search(r'id="remove-test" hidden', editor)


def test_provider_data_is_escaped():
    from waypost.ui import models_html, render_providers_html

    evil = "<img src=x onerror=alert(1)>"
    assert evil not in render_providers_html({"providers": [{"id": "x", "name": evil, "description": evil}]})
    assert evil not in models_html({"models": [{"id": evil, "provider": evil, "free_detail": evil}]})


def test_a_fraction_of_a_cent_is_not_shown_as_zero():
    from waypost.ui import render_dashboard_html

    page = render_dashboard_html({"spend_today": {"usd": 0.004, "paid_requests": 1}})
    assert "&lt;$0.01" in page and "$0.00" not in page


def test_every_static_file_a_page_needs_is_served_and_packaged():
    from waypost import ui

    client = TestClient(app, client=("127.0.0.1", 5000))
    seen, queue = set(), []
    for page in (ui.render_chat_html(), ui.render_swarm_html(), ui.render_setup_html({})):
        queue += re.findall(r'(?:href|src)="(/static/[^"#?]+)', page)
    while queue:
        url = queue.pop()
        if url in seen:
            continue
        seen.add(url)
        response = client.get(url)
        assert response.status_code == 200, url
        assert response.headers["cache-control"] == "no-cache"
        if url.endswith(".js"):
            queue += ["/static/js/" + name for name in re.findall(r"from '\./([\w-]+\.js)'", response.text)]
    assert {"/static/js/core.js", "/static/js/swarm-journal.js", "/static/css/base.css"} <= seen

    config = tomllib.loads(Path("pyproject.toml").read_text())
    patterns = config["tool"]["setuptools"]["package-data"]["waypost.ui"]
    root = ui.STATIC_DIR.parent
    packaged = {path for pattern in patterns for path in root.glob(pattern) if path.is_file()}
    assert {root / url.lstrip("/") for url in seen} <= packaged
    assert set((root / "pages").glob("*.html")) <= packaged
