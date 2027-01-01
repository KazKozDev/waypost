"""Workspace tools. Python runs only inside an OS sandbox (macOS Seatbelt):
writes only to the agent's own output directory, no reads of the user's
home outside the run workspace, never this machine's own services
(localhost); the internet is allowed unless turned off. No sandbox, no
execution."""
from __future__ import annotations

from html.parser import HTMLParser
from html import unescape
from datetime import datetime, timezone
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
from urllib.parse import parse_qs, unquote, urljoin, urlparse
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import TYPE_CHECKING
import xml.etree.ElementTree as ET

from .evidence import file_hashes

if TYPE_CHECKING:
    import httpx


# What run_artifact runs before the files. A failing test is a failing run:
# pytest.main() returns its code instead of exiting, so a test file ending in
# `pytest.main([...])` printed "5 failed" next to exit code 0 and
# ARTIFACT_EXECUTION_OK, and its agent never fixed the code. Every pytest
# run is counted, and any code but 0 fails the run — 5, no tests collected,
# too. No .pyc, no .pytest_cache: they listed as the agent's files.
_ARTIFACT_PRELUDE = """import runpy, sys, os
sys.dont_write_bytecode = True
_pytest_codes = []
try:
    import pytest as _pytest
except ImportError:
    _pytest = None
else:
    _pytest_main = _pytest.main
    def _counted_main(*args, **kwargs):
        code = _pytest_main(*args, **kwargs)
        _pytest_codes.append(int(code))
        return code
    _pytest.main = _counted_main
def _run_script(path):
    try:
        runpy.run_path(path, run_name='__main__')
    except SystemExit as exc:
        if exc.code not in (None, 0): raise
def _run_tests(path):
    # append: pytest's default puts the test's own directory first on the
    # path, ahead of the deliverable run_artifact was asked to test.
    code = 5 if _pytest is None else int(_pytest_main(
        [path, '-p', 'no:cacheprovider', '--import-mode=append']))
    if code == 5:
        # No test functions: a script of top-level asserts, run as one.
        _run_script(path)
    else:
        _pytest_codes.append(code)
def _check_tests():
    failed = [c for c in _pytest_codes if c != 0]
    if failed:
        why = 'no tests were collected' if failed[0] == 5 else 'tests failed'
        print(f'ARTIFACT_TESTS_FAILED: {why} (pytest exit code {failed[0]})')
        sys.exit(1)
"""


def _is_test_file(path: Path) -> bool:
    """A pytest file: its tests run through pytest, whether or not it has a
    __main__ block. Without one, runpy defined the tests, ran none, and the
    run passed."""
    return path.name.startswith("test_") or path.stem.endswith("_test")


# A path the agent's code could not open, as Python and pytest report it.
_MISSING_PATH = re.compile(r"No such file or directory: '([^']+)'|file or directory not found: (\S+)")


class _TextExtractor(HTMLParser):
    """Readable text of a web page: no scripts, styles or navigation noise."""
    SKIP = {"script", "style", "noscript", "svg", "head", "nav", "footer"}

    def __init__(self):
        super().__init__()
        self.parts, self.depth = [], 0
        self.dates = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "meta":
            key = attrs.get("property", attrs.get("name", "")).lower()
            if key in ("article:published_time", "datepublished", "date"):
                self.dates["published_at"] = attrs.get("content")
            elif key in ("article:modified_time", "datemodified", "last-modified"):
                self.dates["modified_at"] = attrs.get("content")
        if tag in self.SKIP:
            self.depth += 1
        elif tag in ("p", "br", "li", "h1", "h2", "h3", "h4", "tr", "div"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.depth:
            self.depth -= 1

    def handle_data(self, data):
        if not self.depth and data.strip():
            self.parts.append(data.strip() + " ")

    def text(self) -> str:
        return re.sub(r"\n\s*\n+", "\n\n", "".join(self.parts)).strip()


def _public_host(host: str) -> None:
    """Refuse this machine and private networks, after DNS: a public name
    can resolve to 127.0.0.1 or a home router."""
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise ValueError(f"Cannot resolve {host}: {exc}") from exc
    for info in infos:
        address = ipaddress.ip_address(info[4][0].split("%")[0])
        if (address.is_private or address.is_loopback or address.is_link_local or address.is_multicast
                or address.is_reserved or address.is_unspecified):
            raise ValueError(f"{host} resolves to a local/private address ({address}); not allowed")


class WorkspaceTools:
    _write_lock = threading.RLock()
    _cache_locks: dict[str, threading.Lock] = {}
    _cache_guard = threading.Lock()

    def __init__(self, root: Path, output_prefix: str, allow_python: bool = False,
                 allow_network: bool = False, read_only: bool = False,
                 search_url: str | None = None):
        self.root = root.resolve()
        # The router's MCP search (POST {search_url}/search/call): several
        # engines at once and a recency window. None, or a failure, falls
        # back to the built-in search below.
        self.search_url = search_url
        # A checker reads others' files by their workspace paths (as
        # read_file takes them), so its code runs from the workspace root: a
        # live checker got FileNotFoundError on a path read_file had just read.
        self.read_only = read_only
        self.output = self._path(output_prefix)
        self.output.mkdir(parents=True, exist_ok=True)
        # Where code keeps its mess, outside the deliverables: HOME, temp and
        # caches per agent; installed packages once for the whole swarm.
        self.scratch = self.root / ".scratch" / self.output.relative_to(self.root)
        self.lib = self.root / ".lib"
        self.allow_python = allow_python
        self.allow_network = allow_network
        self.request_timeout = 20.0

    def _path(self, name: str) -> Path:
        # "/artifacts/x" means the workspace's artifacts, not the disk root.
        path = (self.root / str(name).lstrip("/")).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Path must stay inside the run workspace")
        return path

    def describe(self, read_only: bool = False) -> str:
        tools = {
            "list_files": {"path": "directory; default: your own output directory ('/' lists the workspace)"},
            "read_file": {"path": "relative UTF-8 file", "offset": "optional character offset"},
            "write_file": {"path": "relative filename inside your output directory", "content": "UTF-8 text"},
        }
        if self.allow_python:
            cwd = ("the workspace root (open files by their workspace paths)" if read_only
                   else "your output directory")
            tools["run_python"] = {"code": f"Python source; cwd is {cwd}; workspace paths are under "
                                           "os.environ['WORKSPACE']. Sandboxed: writes "
                                           "only in your output directory; " + (
                                               "internet allowed (not localhost); `pip install <pkg>` goes "
                                               "to the swarm's shared library and is importable at once by "
                                               "every agent" if self.allow_network
                                               else "no network")}
            tools["run_artifact"] = {"path": "workspace-relative Python deliverable to execute",
                                     "tests_path": "optional Python test script; run after the deliverable"}
        if self.allow_network:
            tools["web_search"] = {"query": "search the web; returns titles, URLs and snippets",
                                   "freshness": "how long a cached result may be reused: live (2 min), "
                                                "news (15 min), reference (default, 1 h), stable (24 h); "
                                                "it does not filter results by date",
                                   "refresh": "true to bypass cache and recheck"}
            if self.search_url:
                tools["web_search"]["window"] = ("optional day, week, month or year: only pages "
                                                 "that recent (news, prices, releases)")
            tools["fetch_url"] = {"url": "http(s) page or PDF (public sites only); stored whole, shown as "
                                         "numbered spans",
                                  "freshness": "live, news, reference (default), or stable"}
        if read_only:
            tools.pop("write_file")
        return json.dumps({"tools": tools, "your_output_directory": str(self.output.relative_to(self.root)),
                           "read_limit_chars": 20000, "write_limit_chars": 200000})

    def _resolve(self, name: str) -> Path:
        """A path as the agent means it. write_file("x.py") lands in the
        agent's own directory, so read_file("x.py") must find it there: a
        live run looped for 20 calls reading and listing a file it had just
        written, because reads resolved from the workspace root."""
        own = (self.output / name).resolve()
        if name not in ("", ".") and own.is_relative_to(self.root) and own.exists():
            return own
        return self._path(name)

    def execute(self, name: str, arguments: dict, timeout: float = 30) -> str:
        self.request_timeout = min(20.0, max(0.01, timeout))
        if self.read_only and name == "write_file":
            raise ValueError("Reviewer only has read access")
        if name == "list_files":
            requested = arguments.get("path")
            # Default: your own directory — that is what you are working in.
            path = (self.output if requested in (None, "", ".") else
                    self.root if requested == "/" else self._resolve(requested))
            if not path.is_dir():
                raise ValueError(f"Not a directory: {requested}")
            entries = [p for p in sorted(path.iterdir()) if not (path == self.root and p.name.startswith("."))]
            return json.dumps({"directory": str(path.relative_to(self.root)) if path != self.root else ".",
                               "entries": [str(p.relative_to(self.root)) + ("/" if p.is_dir() else "")
                                           for p in entries][:500]})
        if name == "read_file":
            path = self._resolve(arguments["path"])
            if not path.exists():
                raise ValueError(f"File not found: {arguments['path']} — call list_files to see what exists")
            if not path.is_file():
                raise ValueError(f"{arguments['path']} is a directory; call list_files on it")
            if path.stat().st_size > 2_000_000:
                raise ValueError("File is larger than 2 MB")
            offset = int(arguments.get("offset", 0))
            if offset < 0:
                raise ValueError("offset must be nonnegative")
            text = path.read_text()
            return json.dumps({"content": text[offset:offset + 20000], "total_chars": len(text),
                               "offset": offset}, ensure_ascii=False)
        if name == "write_file":
            requested = Path(arguments["path"])
            prefix = self.output.relative_to(self.root)
            # Agents sometimes echo the advertised workspace-relative output
            # directory. Accept that spelling as well as a bare filename.
            base = self.root if requested.parts[:len(prefix.parts)] == prefix.parts else self.output
            path = (base / requested).resolve()
            if not path.is_relative_to(self.output):
                raise ValueError("Writes must stay inside your output directory")
            content = arguments["content"]
            if not isinstance(content, str) or len(content) > 200000:
                raise ValueError("content must be text of at most 200000 characters")
            with self._write_lock:
                # Another agent's file of the same name is worth knowing about,
                # not a reason to refuse: the refusal trapped two synthesizers
                # in a read-write loop for 97 calls on a live run.
                others = []
                output_parts = prefix.parts
                if len(output_parts) >= 3 and output_parts[0] == "artifacts" and output_parts[1].startswith("r"):
                    relative_path = path.relative_to(self.output)
                    for sibling in self.output.parent.iterdir():
                        if sibling != self.output and sibling.is_dir() and (sibling / relative_path).is_file():
                            others.append(str((sibling / relative_path).relative_to(self.root)))
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content)
            result = {"written": str(path.relative_to(self.root))}
            if others:
                result["note"] = "other agents have a file with this name: " + ", ".join(others)
            return json.dumps(result)
        if name == "web_search" and self.allow_network:
            window = arguments.get("window") or None
            if window is not None and window not in ("day", "week", "month", "year"):
                raise ValueError("window must be day, week, month or year")
            return self._cached_web("search", arguments,
                                    lambda: self._web_search(str(arguments.get("query", "")), window))
        if name == "fetch_url" and self.allow_network:
            from .documents import DocumentStore, page
            url = str(arguments.get("url", ""))
            store = DocumentStore(self.root)
            # A page is fetched once per run: the stored document is what
            # evidence cites, so opening it again is reading it, not the
            # network, and a page that failed to load has been tried, with
            # the server's answer as the reason. Paging is read_observation's.
            failed = store.failure(url)
            if failed is not None:
                return json.dumps({**failed, "already_tried": True}, ensure_ascii=False)
            doc = store.by_url(url)
            if doc is not None:
                return json.dumps({**page(doc, 0), "already_opened": True, "cache_hit": True,
                                   "note": "already opened in this run; read_observation with its "
                                           "observation_id and offset = a span index pages through it"},
                                  ensure_ascii=False)
            identity = {k: v for k, v in arguments.items() if k in ("url", "freshness")}
            data = json.loads(self._cached_web("fetch", identity, lambda: self._fetch_document(url)))
            doc = store.get(data.get("doc_id")) if not data.get("error") else None
            if doc is None:
                store.fail(url, data)
                return json.dumps(data, ensure_ascii=False)
            return json.dumps({**page(doc, 0), **{k: data[k] for k in ("freshness_class",) if k in data},
                               "cache_hit": bool(data.get("cache_hit"))}, ensure_ascii=False)
        if name == "run_artifact" and self.allow_python:
            return self._run_artifact(arguments, min(timeout, 30))
        if name == "run_python" and self.allow_python:
            return self._python(arguments["code"], min(timeout, 30))
        raise ValueError(f"Unknown or disabled tool: {name}")

    SEARCH_URL = "https://html.duckduckgo.com/html/"
    FALLBACK_SEARCH_URL = "https://www.bing.com/search"
    FETCH_LIMIT = 2_000_000
    _http: "httpx.Client | None" = None

    def _client(self):
        import httpx
        if WorkspaceTools._http is None:
            WorkspaceTools._http = httpx.Client(
                timeout=20, follow_redirects=False, trust_env=False,
                headers={"User-Agent": "Mozilla/5.0 (Macintosh) waypost-swarm/1.0"})
        return WorkspaceTools._http

    def _get(self, url: str):
        """GET with every hop checked: redirects must stay on public hosts."""
        for _ in range(6):
            parsed = urlparse(url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise ValueError("Only http(s) URLs are allowed")
            _public_host(parsed.hostname)
            # Bound bytes while receiving them, not after allocating the body.
            with self._client().stream("GET", url, timeout=self.request_timeout) as streamed:
                body = bytearray()
                for chunk in streamed.iter_bytes():
                    body.extend(chunk[:max(0, self.FETCH_LIMIT + 1 - len(body))])
                    if len(body) > self.FETCH_LIMIT:
                        raise ValueError("Response exceeds the 2 MB fetch limit")
                import httpx
                headers = {k: v for k, v in streamed.headers.items() if k not in ("content-encoding", "content-length")}
                response = httpx.Response(streamed.status_code, headers=headers,
                                          content=bytes(body), request=streamed.request)
            if response.is_redirect and response.headers.get("location"):
                url = urljoin(url, response.headers["location"])
                continue
            return url, response
        raise ValueError("Too many redirects")

    def _router_search(self, query: str, window: str | None) -> list[dict]:
        tool = "web_search_recent" if window else "web_search"
        arguments = {"query": query, "num": 8, **({"freshness": window} if window else {})}
        response = self._client().post(self.search_url.rstrip("/") + "/search/call",
                                       json={"tool": tool, "arguments": arguments, "max_chars": 40000},
                                       timeout=self.request_timeout)
        if response.status_code != 200:
            raise ValueError(f"http_{response.status_code}")
        body = response.json()
        if not body.get("ok"):
            raise ValueError(body.get("error") or "search failed")
        data = json.loads(body.get("text") or "{}")
        return [{"title": r.get("title", ""), "url": r.get("url", ""),
                 "snippet": str(r.get("snippet", ""))[:300],
                 **({"engines": r["engines"]} if r.get("engines") else {}),
                 **({"published_at": r["published_at"]} if r.get("published_at") else {})}
                for r in (data.get("results") or []) if isinstance(r, dict) and r.get("url")]

    def _web_search(self, query: str, window: str | None = None) -> str:
        if not query.strip():
            raise ValueError("web_search needs a query")
        failures = []
        if self.search_url:
            try:
                results = self._router_search(query, window)
                return json.dumps({"query": query, "status": "ok" if results else "empty",
                                   "provider": "footnote", **({"window": window} if window else {}),
                                   "results": results}, ensure_ascii=False)
            except Exception as exc:  # noqa: BLE001 - the built-in search is the fallback
                failures.append({"provider": "footnote", "status": str(exc)[:200]})
        if window:
            # The built-in channels have no honest date filter (see below).
            failures.append({"provider": "built-in", "status": f"window={window} not applied"})
        try:
            _public_host(urlparse(self.SEARCH_URL).hostname)
            # freshness is how long a cached result may be reused, never a
            # date filter: "live" used to send df=d (last 24 hours), and a
            # search for central-bank forecasts returned market news instead
            # of the bank's own page. Dates are checked from the sources.
            params = {"q": query}
            response = self._client().post(self.SEARCH_URL, data=params, timeout=self.request_timeout)
            if response.status_code != 200:
                raise ValueError("rate_limited" if response.status_code == 429 else f"http_{response.status_code}")
            page = response.text
            if any(x in page.lower() for x in ("anomaly.js", "captcha", "challenge-form")):
                raise ValueError("blocked")
            results = self._parse_search(page)
            if results:
                return json.dumps({"query": query, "status": "ok", "provider": "duckduckgo", "results": results})
            failures.append({"provider": "duckduckgo", "status": "empty" if "no results" in page.lower() else "parse_error"})
        except Exception as exc:
            failures.append({"provider": "duckduckgo", "status": str(exc)[:200]})
        # Independent best-effort channel; its failure is never represented as
        # a successful empty search. No credentials or local service required.
        try:
            from urllib.parse import urlencode
            _, response = self._get(self.FALLBACK_SEARCH_URL + "?" + urlencode({"q": query, "format": "rss"}))
            if response.status_code != 200:
                raise ValueError("rate_limited" if response.status_code == 429 else f"http_{response.status_code}")
            root = ET.fromstring(response.content)
            if root.tag != "rss":
                raise ValueError("parse_error")
            results = [{"title": item.findtext("title", ""), "url": item.findtext("link", ""),
                        "snippet": item.findtext("description", "")[:300],
                        "published_at": item.findtext("pubDate")}
                       for item in root.findall("./channel/item")[:8]]
            return json.dumps({"query": query, "status": "ok" if results else "empty", "provider": "bing_rss",
                               "results": results, "fallback_reasons": failures}, ensure_ascii=False)
        except Exception as exc:
            failures.append({"provider": "bing_rss", "status": str(exc)[:200]})
        status = "rate_limited" if any(f["status"] == "rate_limited" for f in failures) else "unavailable"
        return json.dumps({"query": query, "status": status, "results": [], "errors": failures}, ensure_ascii=False)

    def _parse_search(self, page: str) -> list[dict]:
        results = []
        anchors = list(re.finditer(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', page, re.S))
        for i, match in enumerate(anchors[:8]):
            href = match.group(1)
            if "uddg=" in href:
                href = unquote(parse_qs(urlparse(href).query).get("uddg", [href])[0])
            # The snippet belongs to this result: between it and the next one.
            end = anchors[i + 1].start() if i + 1 < len(anchors) else len(page)
            snippet = re.search(r'class="result__snippet"[^>]*>(.*?)</a>', page[match.end():end], re.S)

            def strip(s):
                return unescape(re.sub(r"<[^>]+>", "", s or "")).strip()

            results.append({"title": strip(match.group(2)), "url": href,
                            "snippet": strip(snippet.group(1) if snippet else "")[:300]})
        return results

    def _fetch_document(self, url: str) -> str:
        """Fetch a page or PDF, store it whole as spans, return its doc_id."""
        from .documents import DocumentStore, segment_html, segment_text

        data = json.loads(self._fetch_url(url))
        if data.get("error") or data.get("status") != 200:
            return json.dumps(data, ensure_ascii=False)
        html = data.pop("html", None)
        meta = {k: data.get(k) for k in ("published_at", "modified_at", "date_conflict") if data.get(k)}
        if html:
            spans, found = segment_html(html)
            meta = {**found, **meta}
        else:
            spans = segment_text(str(data.get("content") or ""))
        if not spans:
            return json.dumps({**{k: data.get(k) for k in ("url", "requested_url", "status")},
                               "error": "empty_document"})
        doc = DocumentStore(self.root).put(
            url=data.get("url") or url, requested_url=data.get("requested_url") or url, status=200,
            text="\n".join(s["text"] for s in spans), spans=spans, media_type=data.get("media_type", "text/html"),
            meta=meta, fetched_at=data.get("fetched_at") or datetime.now(timezone.utc).isoformat())
        return json.dumps({"url": doc["url"], "requested_url": doc["requested_url"], "status": 200,
                           "doc_id": doc["doc_id"], "cache_control": data.get("cache_control", "")})

    def _fetch_url(self, url: str, offset: int = 0) -> str:
        final_url, response = self._get(url)
        fetched_at = datetime.now(timezone.utc).isoformat()
        kind = response.headers.get("content-type", "").lower()
        body = response.content[: self.FETCH_LIMIT]
        if response.status_code != 200:
            return json.dumps({"url": final_url, "requested_url": url, "status": response.status_code,
                               "error": "rate_limited" if response.status_code == 429 else "http_error"})
        if "pdf" in kind or final_url.lower().endswith(".pdf") or body[:5] == b"%PDF-":
            # PDF to text by code: what a cell can find must not depend on a
            # model deciding to write a parser.
            from .documents import pdf_text
            try:
                text = pdf_text(body)
            except Exception as exc:  # noqa: BLE001 - an unreadable PDF is a failed fetch
                return json.dumps({"url": final_url, "requested_url": url, "status": response.status_code,
                                   "error": f"pdf_unreadable: {type(exc).__name__}"})
            return json.dumps({"url": final_url, "requested_url": url, "status": 200, "content": text,
                               "total_chars": len(text), "fetched_at": fetched_at, "media_type": "application/pdf",
                               "content_hash": hashlib.sha256(text.encode()).hexdigest()}, ensure_ascii=False)
        text = body.decode(response.encoding or "utf-8", errors="replace")
        raw_html = text
        dates = {}
        if "html" in kind or text.lstrip().lower().startswith(("<!doctype", "<html")):
            parser = _TextExtractor()
            parser.feed(text)
            dates = parser.dates
            # JSON-LD is removed from readable text, but its dates are useful.
            for field, key in (("datePublished", "published_at"), ("dateModified", "modified_at")):
                match = re.search(r'"' + field + r'"\s*:\s*"([^"]+)"', text)
                if match:
                    if key in dates and dates[key] != match.group(1):
                        dates["date_conflict"] = True
                    dates.setdefault(key, match.group(1))
            text = parser.text()
        chunk = text[offset:]
        return json.dumps({"url": final_url, "requested_url": url, "status": response.status_code, "content": chunk,
                           **({"html": raw_html} if raw_html is not text else {}),
                           "total_chars": len(text), "offset": offset, "fetched_at": fetched_at,
                           "published_at": dates.get("published_at"), "modified_at": dates.get("modified_at"),
                           "date_conflict": dates.get("date_conflict", False),
                           "date_basis": "publisher_metadata" if dates else "unknown",
                           "content_hash": hashlib.sha256(text.encode()).hexdigest(),
                           "cache_control": response.headers.get("cache-control", "")}, ensure_ascii=False)

    def _cached_web(self, kind: str, arguments: dict, loader) -> str:
        freshness = arguments.get("freshness", "reference")
        ttl = {"live": 120, "news": 900, "reference": 3600, "stable": 86400}.get(freshness)
        if ttl is None:
            raise ValueError("Unknown freshness class")
        identity = {k: v for k, v in arguments.items() if k != "refresh"}
        key = hashlib.sha256(json.dumps([kind, identity], sort_keys=True).encode()).hexdigest()
        cache = self.root / ".web-cache"
        path = cache / (key + ".json")
        with self._cache_guard:
            lock = self._cache_locks.setdefault(str(path), threading.Lock())
        with lock:
            if not arguments.get("refresh"):
                try:
                    saved = json.loads(path.read_text())
                    if time.time() < saved["expires_at"]:
                        return json.dumps({**saved["data"], "cache_hit": True}, ensure_ascii=False)
                except (OSError, ValueError, KeyError):
                    pass
            data = json.loads(loader())
            data.setdefault("fetched_at", datetime.now(timezone.utc).isoformat())
            data["freshness_class"] = freshness
            data["cache_hit"] = False
            # A refresh that failed or is no longer cacheable must not leave
            # an older successful entry available for the next caller.
            path.unlink(missing_ok=True)
            control = data.get("cache_control", "").lower()
            # Conservative application cache: respect origin restrictions.
            match = re.search(r"(?:s-maxage|max-age)\s*=\s*(\d+)", control)
            if match:
                ttl = min(ttl, int(match.group(1)))
            if data.get("status") in (200, "ok") and not any(x in control for x in ("no-store", "no-cache", "private")):
                cache.mkdir(exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps({"expires_at": time.time() + ttl, "data": data}, ensure_ascii=False))
                tmp.replace(path)
            return json.dumps(data, ensure_ascii=False)

    def _run_artifact(self, arguments: dict, timeout: float) -> str:
        path = self._resolve(arguments["path"])
        test = self._resolve(arguments["tests_path"]) if arguments.get("tests_path") else None
        paths = [path] + ([test] if test else [])
        for item in paths:
            if not item.is_relative_to(self.root) or not item.is_file() or item.suffix != ".py":
                raise ValueError("run_artifact requires an existing Python file in the workspace")
        names = [str(item.relative_to(self.root)) for item in paths]
        before = file_hashes(self.root, names)
        code = _ARTIFACT_PRELUDE
        for index, item in enumerate(paths):
            # The deliverable's directory stays first on the path: tests
            # beside an older copy of the module imported that copy, and
            # passed or failed the wrong code.
            code += (f"os.chdir({str(item.parent)!r})\n"
                     f"sys.path.insert({1 if index else 0}, {str(item.parent)!r})\n"
                     f"sys.argv = [{str(item)!r}]\n")
            code += f"{'_run_tests' if _is_test_file(item) else '_run_script'}({str(item)!r})\n"
        code += "_check_tests()\nprint('ARTIFACT_EXECUTION_OK')\n"
        result = json.loads(self._python(code, timeout))
        if file_hashes(self.root, names) != before:
            result.update(exit_code=1, error="Artifact changed during execution")
        if result.get("exit_code") == 0 and not result.get("timed_out"):
            result["artifact_hashes"] = before
        return json.dumps(result)

    SANDBOX_EXEC = "/usr/bin/sandbox-exec"

    @staticmethod
    def _sb_path(path) -> str:
        return '"' + str(path).replace("\\", "\\\\").replace('"', '\\"') + '"'

    def _sandbox_profile(self) -> str:
        """Allow ordinary work; deny what could hurt the user. Everything the
        code starts inherits the profile. Seatbelt applies the last matching
        rule, so each deny comes before its narrower allow."""
        home = Path.home().resolve()
        readable = {self.root, Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve(),
                    Path(sys.executable).resolve().parent}
        q = self._sb_path
        # The internet when allowed; this machine's own services never — the
        # router, Ollama and anything else listening on localhost stay out.
        network = ('(deny network-outbound (remote ip "localhost:*"))' if self.allow_network
                   else "(deny network*)")
        lines = ["(version 1)", "(allow default)", network,
                 "(deny file-write*)",
                 f"(allow file-write* (subpath {q(self.output)}) (subpath {q(self.scratch)}) "
                 f"(subpath {q(self.lib)}) (literal \"/dev/null\") (literal \"/dev/tty\"))",
                 f"(deny file-read* (subpath {q(home)}))",
                 # Seeing that a path exists (stat/realpath) is not reading it:
                 # a Python in a venv under the home walks its own path on
                 # startup and died of this. Contents and listings stay denied.
                 "(allow file-read-metadata)"]
        lines += [f"(allow file-read* (subpath {q(p)}))" for p in sorted(readable, key=str)]
        return "\n".join(lines)

    def _python(self, code: str, timeout: float) -> str:
        if not isinstance(code, str) or len(code) > 50000:
            raise ValueError("Python code must be text of at most 50000 characters")
        if sys.platform != "darwin" or not os.access(self.SANDBOX_EXEC, os.X_OK):
            # Fail closed: agent-written code never runs unconfined.
            raise ValueError("Python execution is unavailable: no OS sandbox on this machine")
        # No provider keys inherited, and HOME/TMPDIR point into the output dir.
        env = {k: os.environ[k] for k in ("PATH", "LANG") if k in os.environ}
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.lib.mkdir(parents=True, exist_ok=True)
        # pip reads PIP_* from the environment even under -I: installs land in
        # the shared swarm library, caches in scratch — never in the result.
        # Headless: a game or GUI must be runnable to be verified by running.
        env.update(SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", MPLBACKEND="Agg")
        env.update(HOME=str(self.scratch), TMPDIR=str(self.scratch), PIP_TARGET=str(self.lib),
                   PIP_CACHE_DIR=str(self.scratch / "pip-cache"), PIP_DISABLE_PIP_VERSION_CHECK="1",
                   SWARM_LIB=str(self.lib), WORKSPACE=str(self.root),
                   PYTEST_ADDOPTS="-p no:cacheprovider")
        # -I drops the working directory and ignores PYTHONPATH: put the
        # agent's own directory (its modules) and the shared library back.
        # Without the first, `import hello_world` failed on a file the agent
        # had just written, and a hello-world run lost an attempt to it.
        code = (f"import sys as _s; _s.path[:0] = [{str(self.output)!r}, {str(self.lib)!r}]; del _s\n"
                + code)
        command = [self.SANDBOX_EXEC, "-p", self._sandbox_profile(), sys.executable, "-I", "-c", code]
        with tempfile.TemporaryFile() as output:
            proc = subprocess.Popen(command, cwd=self.root if self.read_only else self.output,
                                    env=env, stdout=output, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            timed_out = False
            try:
                proc.wait(timeout=max(0.01, timeout))
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                # Also remove background descendants after the main process exits.
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            output.seek(0)
            result = output.read(20001)
        text = result[:20000].decode(errors="replace")
        out = {"exit_code": proc.returncode, "timed_out": timed_out, "output": text,
               "truncated": len(result) > 20000}
        if hint := self._path_hint(text, cwd=self.root if self.read_only else self.output):
            out["hint"] = hint
        return json.dumps(out)

    def _path_hint(self, output: str, cwd: Path) -> str:
        """Where a path the code could not open really is. read_file takes
        workspace paths ("artifacts/t/x/1/a.py", even "/artifacts/..."), but
        code runs in the agent's own directory: live agents read a file,
        failed to open the same path from Python, and listed and re-read it
        until the stuck check ended them. A line in the tool description did
        not stop it; the exact path at the moment of failure is for that."""
        fixes = []
        for match in _MISSING_PATH.finditer(output):
            missing = (match.group(1) or match.group(2) or "").rstrip(".,;:'\"")
            if not missing or missing in (f for f, _ in fixes):
                continue
            try:
                here = (cwd / missing).resolve()
                there = self._path(missing)
            except (ValueError, OSError):
                continue
            if there.exists() and here != there:
                fixes.append((missing, str(there)))
        if not fixes:
            return ""
        found = "; ".join(f"'{m}' is {p}" for m, p in fixes[:3])
        return (f"Your code runs in {cwd}, not the workspace root. {found}. "
                "Use those absolute paths, or os.path.join(os.environ['WORKSPACE'], <workspace path>).")
