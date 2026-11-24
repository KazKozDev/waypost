"""Documents as the swarm keeps them: whole, content-addressed, cut into spans.

A fetched page used to exist only as the 20000-character windows an agent
had read, each with its own observation id: one Banco de España page became
obs-3, obs-14 and obs-17, and a quote from the first was cited as the third
(docs/swarm-target-architecture.md, fact 4). Here a document is stored once,
under the hash of its text, and every paragraph, heading and table cell is a
span with an id. Evidence names spans; the code copies their text. A table
cell carries its row and column headers, because a forecast's year usually
stands in the column header, not next to the number.
"""
from __future__ import annotations

from html.parser import HTMLParser
import hashlib
import io
import json
from pathlib import Path
import re
import threading

_NUMBER = re.compile(r"(?<![\w.,])[-−–]?\d+(?:[.,]\d+)?(?:\s?%)?(?![\w.,]\d)")
_YEAR = re.compile(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)")
_DATE = re.compile(r"(?<!\d)(\d{1,2})[./](\d{1,2})[./](20\d{2})(?!\d)|(?<!\d)(20\d{2})-(\d{2})-(\d{2})(?!\d)")
# Month names a date is written with, in the requests' and publishers'
# languages: "9 октября 2026", "9 de octubre de 2026", "October 9, 2026".
_MONTHS = {
    1: ("январ", "enero", "january", "jan", "janvier", "januar", "janeiro", "gennaio"),
    2: ("феврал", "febrero", "february", "feb", "février", "februar", "fevereiro", "febbraio"),
    3: ("март", "марта", "marzo", "march", "mar", "mars", "märz", "março"),
    4: ("апрел", "abril", "april", "apr", "avril", "aprile"),
    5: ("мая", "май", "mayo", "may", "mai", "maio", "maggio"),
    6: ("июн", "junio", "june", "jun", "juin", "juni", "junho", "giugno"),
    7: ("июл", "julio", "july", "jul", "juillet", "juli", "julho", "luglio"),
    8: ("август", "agosto", "august", "aug", "août"),
    9: ("сентябр", "septiembre", "setiembre", "september", "sept", "sep", "septembre", "setembro", "settembre"),
    10: ("октябр", "octubre", "october", "oct", "octobre", "oktober", "outubro", "ottobre"),
    11: ("ноябр", "noviembre", "november", "nov", "novembre", "novembro"),
    12: ("декабр", "diciembre", "december", "dec", "décembre", "dezember", "dezembro", "dicembre"),
}
# A stem of five letters or more takes an ending (октябр-я); a shorter one
# is a whole word or an abbreviation ("Oct."), so "3 market" is no date.
_STEMS = sorted({s for v in _MONTHS.values() for s in v}, key=len, reverse=True)
_MONTH_WORD = (r"(?:(?:" + "|".join(re.escape(s) for s in _STEMS if len(s) >= 5) + r")[^\W\d_]*"
               r"|(?:" + "|".join(re.escape(s) for s in _STEMS if len(s) < 5) + r")\b\.?)")
_WORD_DATE = re.compile(
    r"(?<![\w.,])(\d{1,2})(?:-?(?:го|е|th|st|nd|rd|er|º))?\s+(?:de\s+)?(" + _MONTH_WORD + r")(?:\s+(?:de\s+)?(20\d{2}))?(?!\w)"
    r"|(?<!\w)(" + _MONTH_WORD + r")\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(20\d{2})(?!\d)",
    re.IGNORECASE)


def _month(word: str) -> int | None:
    low = word.lower().rstrip(".")
    best = None
    for number, stems in _MONTHS.items():
        for stem in stems:
            if low.startswith(stem) and (best is None or len(stem) > best[1]):
                best = (number, len(stem))
    return best[0] if best else None


_BLOCKS = {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "br", "dd", "dt",
           "caption", "figcaption", "blockquote", "pre"}
_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6", "caption"}
_SKIP = {"script", "style", "noscript", "svg", "head", "nav", "footer", "template"}


def number_value(raw: str) -> float | None:
    text = raw.replace("−", "-").replace("–", "-").replace("%", "").replace(" ", "").replace(" ", "")
    text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return None


def numbers_in(text: str) -> list[dict]:
    """Number tokens of a text, years apart (a year is a period, not a value)."""
    out = []
    dated = [m.span() for m in _DATE.finditer(text)] + [m.span() for m in _WORD_DATE.finditer(text)]
    for match in _NUMBER.finditer(text):
        if any(a <= match.start() < b for a, b in dated):
            continue
        raw = match.group().strip()
        digits = re.sub(r"\D", "", raw)
        if re.fullmatch(r"(19|20)\d{2}", digits) and "," not in raw and "." not in raw:
            continue
        value = number_value(raw)
        if value is not None:
            out.append({"raw": raw, "value": value})
    return out


def dates_in(text: str) -> list[str]:
    out = []
    for m in _DATE.finditer(text):
        if m.group(3):
            day, month, year = int(m.group(1)), int(m.group(2)), m.group(3)
        else:
            year, month, day = m.group(4), int(m.group(5)), int(m.group(6))
        if 1 <= month <= 12 and 1 <= day <= 31:
            out.append(f"{year}-{month:02d}-{day:02d}")
    for m in _WORD_DATE.finditer(text):
        day, word, year = (m.group(1), m.group(2), m.group(3)) if m.group(1) else (m.group(5), m.group(4), m.group(6))
        month = _month(word)
        if month and 1 <= int(day) <= 31:
            out.append(f"{year}-{month:02d}-{int(day):02d}" if year else f"--{month:02d}-{int(day):02d}")
    return out


class _Segmenter(HTMLParser):
    """Paragraphs, headings and table cells of an HTML page, in order."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.spans: list[dict] = []
        self.skip = 0
        self.buffer: list[str] = []
        self.block = "para"
        self.heading = ""
        self.tables: list[dict] = []  # stack: {"rows": [[cell, ...]], "row": [...], "cell": [...]}
        self.dates: dict = {}
        self.links: list[dict] = []  # <a href>: where the page points, with its text and heading
        self.anchor: dict | None = None

    # ----- text blocks
    def _flush(self):
        text = re.sub(r"\s+", " ", "".join(self.buffer)).strip()
        self.buffer = []
        if not text:
            return
        if self.block == "heading":
            self.heading = text[:300]
        self.spans.append({"kind": self.block, "text": text, "ctx": {"heading": self.heading}
                           if self.block != "heading" and self.heading else {}})

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "meta":
            key = (attrs.get("property") or attrs.get("name") or "").lower()
            if key in ("article:published_time", "datepublished", "date", "dc.date", "dcterms.issued"):
                self.dates.setdefault("published_at", attrs.get("content"))
            elif key in ("article:modified_time", "datemodified", "last-modified", "dcterms.modified"):
                self.dates.setdefault("modified_at", attrs.get("content"))
        if tag in _SKIP:
            self.skip += 1
            return
        if self.skip:
            return
        if tag == "a" and attrs.get("href"):
            self.anchor = {"href": attrs["href"], "parts": [], "heading": self.heading}
        if tag == "table":
            if not self.tables:
                self._flush()
            self.tables.append({"rows": [], "row": None, "cell": None})
        elif self.tables and tag == "tr":
            self.tables[-1]["row"] = []
        elif self.tables and tag in ("td", "th"):
            self.tables[-1]["cell"] = {"head": tag == "th", "parts": []}
        elif not self.tables and tag in _BLOCKS:
            self._flush()
            self.block = "heading" if tag in _HEADINGS else "para"

    def handle_endtag(self, tag):
        if tag in _SKIP:
            self.skip = max(0, self.skip - 1)
            return
        if self.skip:
            return
        if tag == "a" and self.anchor is not None:
            text = re.sub(r"\s+", " ", "".join(self.anchor["parts"])).strip()
            self.links.append({"href": self.anchor["href"], "text": text[:200], "heading": self.anchor["heading"]})
            self.anchor = None
        if self.tables:
            table = self.tables[-1]
            if tag in ("td", "th") and table["cell"] is not None and table["row"] is not None:
                cell = table["cell"]
                table["row"].append({"head": cell["head"],
                                     "text": re.sub(r"\s+", " ", "".join(cell["parts"])).strip()})
                table["cell"] = None
            elif tag == "tr" and table["row"] is not None:
                if any(c["text"] for c in table["row"]):
                    table["rows"].append(table["row"])
                table["row"] = None
            elif tag == "table":
                self.tables.pop()
                self._emit_table(table["rows"])
            return
        if tag in _BLOCKS:
            self._flush()
            self.block = "para"

    def handle_data(self, data):
        if self.skip:
            return
        if self.anchor is not None:
            self.anchor["parts"].append(data)
        if self.tables:
            table = self.tables[-1]
            if table["cell"] is not None:
                table["cell"]["parts"].append(data)
            return
        self.buffer.append(data)

    def _emit_table(self, rows: list[list[dict]]):
        if not rows:
            return
        # The column headers: the first row that is all <th>, or the first row.
        header = rows[0]
        body = rows[1:] if (all(c["head"] for c in header) or len(rows) > 1) else rows
        cols = [c["text"] for c in header]
        for row in body:
            row_head = row[0]["text"] if row else ""
            for index, cell in enumerate(row):
                if not cell["text"]:
                    continue
                ctx = {k: v for k, v in (("heading", self.heading), ("row", row_head if index else ""),
                                         ("col", cols[index] if index < len(cols) and body is not rows else ""))
                       if v}
                self.spans.append({"kind": "cell", "text": cell["text"], "ctx": ctx})

    def close(self):
        super().close()
        self._flush()


def segment_html(html: str) -> tuple[list[dict], dict]:
    parser = _Segmenter()
    parser.feed(html)
    parser.close()
    dates = dict(parser.dates)
    dates["links"] = parser.links
    for field, key in (("datePublished", "published_at"), ("dateModified", "modified_at")):
        match = re.search(r'"' + field + r'"\s*:\s*"([^"]+)"', html)
        if match:
            if key in dates and dates[key] and dates[key][:10] != match.group(1)[:10]:
                dates["date_conflict"] = True
            dates.setdefault(key, match.group(1))
    return parser.spans, dates


def segment_text(text: str) -> list[dict]:
    parts = [p.strip() for p in re.split(r"\n\s*\n|\n(?=\S)", text) if p.strip()]
    return [{"kind": "para", "text": re.sub(r"\s+", " ", p), "ctx": {}} for p in parts]


def pdf_text(data: bytes) -> str:
    """PDF to text by code: a cell's feasibility must not depend on a model
    deciding to write a parser."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def _finish(spans: list[dict], doc_id: str) -> list[dict]:
    out, token = [], 0
    for index, span in enumerate(spans):
        text = span["text"]
        scope = " ".join([text] + [str(v) for v in span.get("ctx", {}).values()])
        numbers = []
        for item in numbers_in(text):
            numbers.append({"id": f"{doc_id}:n{token}", **item})
            token += 1
        out.append({"id": f"{doc_id}:s{index}", "kind": span["kind"], "text": text, "ctx": span.get("ctx", {}),
                    "numbers": numbers, "years": sorted({int(y) for y in _YEAR.findall(scope)}),
                    "dates": dates_in(text)})
    return out


def _links(raw: list[dict], base: str, doc_id: str) -> list[dict]:
    """A document's links as candidates: absolute http(s) URLs from its own
    href attributes (never from a model), each once, with an id."""
    from urllib.parse import urldefrag, urljoin
    out, seen = [], set()
    for link in raw:
        url = urldefrag(urljoin(base, link["href"]))[0]
        if not url.startswith(("http://", "https://")) or url in seen or url == base:
            continue
        seen.add(url)
        out.append({"id": f"{doc_id}:l{len(out)}", "url": url, "text": link.get("text", ""),
                    "heading": link.get("heading", "")})
    return out


def doc_id_of(text: str) -> str:
    """A document's id: the hash of its text, so the same page is one document."""
    return "d" + hashlib.sha256(text.encode()).hexdigest()[:10]


class DocumentStore:
    """workspace/.docs: one JSON file per document, an index by URL."""
    _lock = threading.RLock()

    def __init__(self, workspace: Path):
        self.root = Path(workspace) / ".docs"

    def _index(self) -> dict:
        try:
            return json.loads((self.root / "index.json").read_text())
        except (OSError, ValueError):
            return {}

    def put(self, *, url: str, requested_url: str, status: int, text: str, spans: list[dict],
            media_type: str, meta: dict, fetched_at: str) -> dict:
        digest = hashlib.sha256(text.encode()).hexdigest()
        doc_id = doc_id_of(text)
        doc = {"doc_id": doc_id, "url": url, "requested_url": requested_url, "status": status,
               "media_type": media_type, "fetched_at": fetched_at, "content_hash": digest,
               "published_at": meta.get("published_at"), "modified_at": meta.get("modified_at"),
               "date_conflict": bool(meta.get("date_conflict")),
               "date_basis": "publisher_metadata" if meta.get("published_at") or meta.get("modified_at") else "unknown",
               "spans": _finish(spans, doc_id),
               "links": _links(meta.get("links") or [], url, doc_id)}
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            path = self.root / f"{doc_id}.json"
            if not path.exists():
                path.write_text(json.dumps(doc, ensure_ascii=False))
            index = self._index()
            for key in {url, requested_url}:
                index[key] = doc_id
            tmp = self.root / "index.tmp"
            tmp.write_text(json.dumps(index))
            tmp.replace(self.root / "index.json")
        return self.get(doc_id) or doc

    def get(self, doc_id: str) -> dict | None:
        if not isinstance(doc_id, str) or not re.fullmatch(r"d[0-9a-f]{10}", doc_id):
            return None
        try:
            return json.loads((self.root / f"{doc_id}.json").read_text())
        except (OSError, ValueError):
            return None

    def fail(self, url: str, answer: dict) -> None:
        """A page that did not load in this run: it has been tried."""
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            path = self.root / "failed.json"
            try:
                failed = json.loads(path.read_text())
            except (OSError, ValueError):
                failed = {}
            failed[url] = {k: answer.get(k) for k in ("url", "requested_url", "status", "error") if k in answer}
            tmp = self.root / "failed.tmp"
            tmp.write_text(json.dumps(failed))
            tmp.replace(path)

    def failure(self, url: str) -> dict | None:
        try:
            return json.loads((self.root / "failed.json").read_text()).get(url)
        except (OSError, ValueError):
            return None

    def by_url(self, url: str) -> dict | None:
        doc_id = self._index().get(url)
        return self.get(doc_id) if doc_id else None

    def span(self, span_id: str) -> tuple[dict, dict] | None:
        doc_id, _, rest = str(span_id).partition(":")
        doc = self.get(doc_id)
        if not doc or not re.fullmatch(r"s\d+", rest):
            return None
        index = int(rest[1:])
        return (doc, doc["spans"][index]) if index < len(doc["spans"]) else None


def span_text(span: dict) -> str:
    """A span as quoted: its own text, and for a table cell its headers."""
    ctx = span.get("ctx") or {}
    heads = [f"{k}: {ctx[k]}" for k in ("row", "col") if ctx.get(k)]
    return span["text"] + (f" [{'; '.join(heads)}]" if heads else "")


def page(doc: dict, start: int = 0, budget: int = 20000) -> dict:
    """The document as an agent reads it: spans from `start` within budget."""
    shown, used = [], 0
    for span in doc["spans"][start:]:
        line = {"id": span["id"], "text": span_text(span)}
        size = len(line["text"]) + 24
        if shown and used + size > budget:
            break
        shown.append(line)
        used += size
    next_start = start + len(shown)
    return {"doc_id": doc["doc_id"], "url": doc["url"], "requested_url": doc["requested_url"],
            "status": doc["status"], "published_at": doc.get("published_at"), "modified_at": doc.get("modified_at"),
            "date_conflict": doc.get("date_conflict", False), "date_basis": doc.get("date_basis"),
            "fetched_at": doc.get("fetched_at"), "content_hash": doc["content_hash"],
            "total_spans": len(doc["spans"]), "from_span": start,
            **({"next_span": next_start} if next_start < len(doc["spans"]) else {}),
            "spans": shown}
