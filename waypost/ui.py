"""UI Components and 3-Tab HTML Templates for Waypost v5.

Implements Part II of Waypost Spec v5:
- Tab 1: Chat (/chat, /)
- Tab 2: Dashboard (/dashboard, /v1/stats)
- Tab 3: Setup (/setup, /v1/models, /v1/probe, /v1/pricing)
"""
from __future__ import annotations

import base64
import html
import os
from typing import Any

# Load branded Waypost logo PNG (macos/icon-96.png or asesst/waypost.png)
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CANDIDATE_LOGOS = [
    os.path.join(_ROOT, "macos", "icon-96.png"),
    os.path.join(_ROOT, "asesst", "waypost.png"),
    os.path.join(_ROOT, "macos", "icon.png"),
    "macos/icon-96.png",
    "asesst/waypost.png",
]

_LOGO_URI = None
for _p in _CANDIDATE_LOGOS:
    if os.path.exists(_p):
        try:
            with open(_p, "rb") as _f:
                _LOGO_URI = "data:image/png;base64," + base64.b64encode(
                    _f.read()
                ).decode("utf-8")
            break
        except Exception:
            pass

if not _LOGO_URI:
    _LOGO_URI = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='6' fill='%232b2620'/%3E%3Cpath d='M8 10h16M8 16h16M8 22h10' stroke='%23fbfaf7' stroke-width='2.5' stroke-linecap='round'/%3E%3C/svg%3E"

# Pure transparent glyph for large center badge
_GLYPH_PATH = os.path.join(_ROOT, "macos", "glyph.png")
_GLYPH_URI = None
if os.path.exists(_GLYPH_PATH):
    try:
        with open(_GLYPH_PATH, "rb") as _gf:
            _GLYPH_URI = "data:image/png;base64," + base64.b64encode(_gf.read()).decode(
                "utf-8"
            )
    except Exception:
        pass
if not _GLYPH_URI:
    _GLYPH_URI = _LOGO_URI

FAVICON = _LOGO_URI
LOGO = f'<img src="{_LOGO_URI}" width="22" height="22" alt="Waypost" style="border-radius:4px;flex-shrink:0;vertical-align:middle;object-fit:cover;">'
# Chat avatar: the Waypost cross drawn as an outline instead of the app icon.
# The app icon is a dark square — at 22px next to a line of text it reads as
# a black block, and it cannot follow the light/dark theme. This inherits
# currentColor, so one mark serves both themes.
AVATAR_MARK = (
    '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" '
    'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
    'stroke-linejoin="round" aria-label="Waypost" role="img">'
    '<path d="M8.5 2.5h7v6h6v7h-6v6h-7v-6h-6v-7h6z"/>'
    '<path d="M12 5v2M12 17v2M5 12h2M17 12h2" stroke-linecap="butt"/>'
    "</svg>"
)

LOGO_LARGE = f'<img src="{_GLYPH_URI}" width="70" height="70" alt="Waypost" style="object-fit:contain;">'

# Markdown shared by the Chat and Swarm tabs: styles scoped to `.md`, and a
# small GFM renderer. Everything is HTML-escaped first — model output never
# reaches the page as markup; only http(s) links become anchors.
MARKDOWN_CSS = r"""
.md h1, .md h2, .md h3, .md h4, .md h5, .md h6 {
  font-family: var(--font-sans);
  margin: 16px 0 8px;
  font-weight: 600;
  color: var(--text);
  letter-spacing: -0.01em;
  line-height: 1.3;
}
.md > :first-child { margin-top: 0; }
.md h1 { font-size: 19px; }
.md h2 { font-size: 16px; }
.md h3 { font-size: 14px; }
.md h4, .md h5, .md h6 { font-size: 13px; }
.md p { margin: 0 0 12px; }
.md > :last-child { margin-bottom: 0; }
.md ul, .md ol { margin: 6px 0 12px; padding-left: 22px; }
.md li { margin-bottom: 4px; }
.md li > ul, .md li > ol { margin: 4px 0 0; }
.md li.task { list-style: none; margin-left: -20px; }
.md li.task input { margin-right: 6px; vertical-align: -1px; }
.md li.task > p:first-of-type { display: inline; }
.md a { color: var(--brand); text-decoration: underline; text-underline-offset: 2px; text-decoration-color: var(--text-muted); }
.md a:hover { text-decoration-color: currentColor; }
.md hr { border: none; border-top: 1px solid var(--border); margin: 16px 0; }
.md blockquote {
  margin: 12px 0;
  padding: 6px 14px;
  border-left: 3px solid var(--text-muted);
  color: var(--text-secondary);
  background: var(--bg-subtle);
  border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
}
.md blockquote > :last-child { margin-bottom: 0; }
.md code {
  font-family: var(--font-mono);
  font-size: 0.9em;
  background: var(--bg-subtle);
  border: 1px solid var(--border-light);
  padding: 1px 5px;
  border-radius: 4px;
}
.md .md-table { overflow-x: auto; margin: 10px 0 14px; }
.md table { border-collapse: collapse; font-size: 0.95em; }
.md th, .md td { border: 1px solid var(--border); padding: 6px 10px; text-align: left; vertical-align: top; }
.md th { background: var(--bg-subtle); font-weight: 600; }
.code-block-wrap {
  position: relative;
  margin: 14px 0;
  background: #18181b;
  border-radius: var(--radius-md);
  border: 1px solid #27272a;
  overflow: hidden;
}
.code-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 6px 12px;
  background: #27272a;
  font-family: var(--font-mono);
  font-size: 11px;
  color: #a1a1aa;
  border-bottom: 1px solid #3f3f46;
}
.btn-copy {
  background: transparent;
  border: 1px solid #3f3f46;
  border-radius: 4px;
  color: #d4d4d8;
  font-size: 10.5px;
  padding: 2px 8px;
  cursor: pointer;
}
.btn-copy:hover {
  background: #3f3f46;
  color: #fff;
}
.code-block-wrap pre {
  margin: 0;
  padding: 14px 16px;
  overflow-x: auto;
  background: transparent;
}
.code-block-wrap code {
  font-family: var(--font-mono);
  font-size: 13px;
  line-height: 1.55;
  color: #f4f4f5;
  background: transparent;
  padding: 0;
  border: none;
  white-space: pre;
}
"""

MARKDOWN_JS = r"""
const MD_ESC = {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'};
const mdEsc = s => String(s).replace(/[&<>"']/g, c => MD_ESC[c]);
const MD_FENCE = /^\s{0,3}(`{3,}|~{3,})\s*([^`\s]*)/;
const MD_HEADING = /^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/;
const MD_HR = /^\s{0,3}([-*_])(\s*\1){2,}\s*$/;
const MD_QUOTE = /^\s{0,3}>\s?/;
const MD_LIST = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
const MD_TABLE_SEP = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;
const mdIndent = l => l.match(/^\s*/)[0].replace(/\t/g, '    ').length;

function mdInline(s) {
  const stash = [];
  const keep = html => '\u0000' + (stash.push(html) - 1) + '\u0000';
  s = s.replace(/(`+)([^`]|[^`][\s\S]*?[^`])\1(?!`)/g, (m, t, c) => keep('<code>' + mdEsc(c.trim()) + '</code>'));
  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)(?:\s+"[^"]*")?\)/g,
    (m, t, u) => keep('<a href="' + mdEsc(u) + '" target="_blank" rel="noopener noreferrer">' + mdInline(t) + '</a>'));
  s = s.replace(/<(https?:\/\/[^\s>]+)>|\bhttps?:\/\/[^\s<]*[^\s<.,;:!?'")\]]/g, (m, u) => {
    const url = u || m;
    return keep('<a href="' + mdEsc(url) + '" target="_blank" rel="noopener noreferrer">' + mdEsc(url) + '</a>');
  });
  s = mdEsc(s)
    .replace(/\*\*(?=\S)([\s\S]*?\S)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[^\w])__(?=\S)([\s\S]*?\S)__(?!\w)/g, '$1<strong>$2</strong>')
    .replace(/(^|[^\w*])\*(?=[^\s*])([^*]*?[^\s*])\*(?![\w*])/g, '$1<em>$2</em>')
    .replace(/(^|[^\w])_(?=[^\s_])([^_]*?[^\s_])_(?!\w)/g, '$1<em>$2</em>')
    .replace(/~~(?=\S)([\s\S]*?\S)~~/g, '<del>$1</del>');
  return s.replace(/\u0000(\d+)\u0000/g, (m, i) => stash[+i]);
}

function mdCells(line) {
  let s = line.trim();
  if (s.startsWith('|')) s = s.slice(1);
  if (s.endsWith('|') && !s.endsWith('\\|')) s = s.slice(0, -1);
  return s.split(/(?<!\\)\|/).map(c => c.trim().replace(/\\\|/g, '|'));
}

function mdStartsBlock(lines, i) {
  const l = lines[i];
  return MD_FENCE.test(l) || MD_HEADING.test(l) || MD_HR.test(l) || MD_QUOTE.test(l) || MD_LIST.test(l) ||
    (l.includes('|') && i + 1 < lines.length && MD_TABLE_SEP.test(lines[i + 1]) && lines[i + 1].includes('-'));
}

function mdList(lines, i) {
  const first = lines[i].match(MD_LIST);
  const base = mdIndent(first[1]);
  const ordered = /\d/.test(first[2]);
  const items = [];
  let loose = false;
  while (i < lines.length) {
    let j = i;
    while (j < lines.length && !lines[j].trim()) j++;
    const m = j < lines.length && lines[j].match(MD_LIST);
    if (!m || mdIndent(m[1]) !== base || /\d/.test(m[2]) !== ordered) break;
    if (j > i && items.length) loose = true;
    i = j + 1;
    const content = [m[3]];
    const col = mdIndent(m[1]) + m[2].length + 1;
    while (i < lines.length) {
      const l = lines[i];
      if (!l.trim()) {
        let k = i + 1;
        while (k < lines.length && !lines[k].trim()) k++;
        if (k < lines.length && mdIndent(lines[k]) > base) { content.push(''); i++; continue; }
        break;
      }
      const ind = mdIndent(l);
      if (ind > base) { content.push(l.replace(/^\s*/, ' '.repeat(Math.max(0, ind - col)))); i++; continue; }
      if (content[content.length - 1] !== '' && !mdStartsBlock(lines, i)) { content.push(l.trim()); i++; continue; }
      break;
    }
    items.push(content);
  }
  const start = ordered ? parseInt(first[2], 10) : 1;
  const html = items.map(c => {
    const task = c[0].match(/^\[([ xX])\]\s+(.*)$/);
    const box = task ? '<input type="checkbox" disabled' + (task[1] === ' ' ? '' : ' checked') + '> ' : '';
    const body = task ? [task[2]].concat(c.slice(1)) : c;
    let inner;
    if (!loose && !body.includes('')) {
      let k = 1;
      while (k < body.length && !mdStartsBlock(body, k)) k++;
      inner = mdInline(body.slice(0, k).join('\n')).replace(/\n/g, '<br>') + mdBlocks(body.slice(k));
    } else {
      inner = mdBlocks(body);
    }
    return '<li' + (task ? ' class="task"' : '') + '>' + box + inner + '</li>';
  }).join('');
  const tag = ordered ? 'ol' : 'ul';
  return [i, '<' + tag + (ordered && start !== 1 ? ' start="' + start + '"' : '') + '>' + html + '</' + tag + '>'];
}

function mdBlocks(lines) {
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    let m;
    if ((m = line.match(MD_FENCE))) {
      const fence = m[1];
      const code = [];
      i++;
      const close = new RegExp('^\\s{0,3}' + fence[0] + '{' + fence.length + ',}\\s*$');
      while (i < lines.length && !close.test(lines[i])) code.push(lines[i++]);
      i++;
      const lang = mdEsc(m[2] || 'text');
      out.push('<div class="code-block-wrap"><div class="code-header"><span>' + lang +
        '</span><button class="btn-copy" onclick="copyCode(this)">Copy</button></div><pre><code>' +
        mdEsc(code.join('\n')) + '</code></pre></div>');
      continue;
    }
    if ((m = line.match(MD_HEADING))) {
      const n = m[1].length;
      out.push('<h' + n + '>' + mdInline(m[2]) + '</h' + n + '>');
      i++;
      continue;
    }
    if (MD_HR.test(line)) { out.push('<hr>'); i++; continue; }
    if (MD_QUOTE.test(line)) {
      const quote = [];
      while (i < lines.length && lines[i].trim() && (MD_QUOTE.test(lines[i]) || !mdStartsBlock(lines, i))) quote.push(lines[i++].replace(MD_QUOTE, ''));
      out.push('<blockquote>' + mdBlocks(quote) + '</blockquote>');
      continue;
    }
    if (MD_LIST.test(line)) {
      const [next, html] = mdList(lines, i);
      out.push(html);
      i = next;
      continue;
    }
    if (line.includes('|') && i + 1 < lines.length && MD_TABLE_SEP.test(lines[i + 1]) && lines[i + 1].includes('-')) {
      const head = mdCells(line);
      const align = mdCells(lines[i + 1]).map(c => c.endsWith(':') ? (c.startsWith(':') ? 'center' : 'right') : '');
      const cell = (tag, c, k) => '<' + tag + (align[k] ? ' style="text-align:' + align[k] + '"' : '') + '>' + mdInline(c) + '</' + tag + '>';
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].trim() && lines[i].includes('|')) {
        const cells = mdCells(lines[i++]);
        rows.push('<tr>' + head.map((_, k) => cell('td', cells[k] || '', k)).join('') + '</tr>');
      }
      out.push('<div class="md-table"><table><thead><tr>' + head.map((c, k) => cell('th', c, k)).join('') +
        '</tr></thead><tbody>' + rows.join('') + '</tbody></table></div>');
      continue;
    }
    const para = [line.trim()];
    i++;
    while (i < lines.length && lines[i].trim() && !mdStartsBlock(lines, i)) para.push(lines[i++].trim());
    out.push('<p>' + mdInline(para.join('\n')).replace(/\n/g, '<br>') + '</p>');
  }
  return out.join('');
}

function renderMarkdown(md) {
  if (md === null || md === undefined) return '';
  return mdBlocks(String(md).replace(/\r\n?/g, '\n').split('\n'));
}

function copyCode(btn) {
  const pre = btn.parentElement.nextElementSibling;
  if (!pre) return;
  navigator.clipboard.writeText(pre.innerText).then(() => {
    const orig = btn.innerText;
    btn.innerText = 'Copied!';
    setTimeout(() => { btn.innerText = orig; }, 1500);
  });
}
"""


def theme_css() -> str:
    return """
:root {
  color-scheme: light;
  --bg: #fafaf8;
  --bg-subtle: #ececea;
  --card: #ffffff;
  --sidebar: #f3f3f1;
  --border: #dededb;
  --border-light: #e9e9e6;
  --text: #1f1e22;
  --text-secondary: #636267;
  --text-muted: #8f8e94;
  --accent: #0a66d8;
  --accent-soft: rgba(10, 102, 216, 0.10);
  --accent-fg: #ffffff;
  --brand: #0a66d8;
  --green: #1f8a4c;
  --green-bg: rgba(31, 138, 76, 0.11);
  --amber: #b25f00;
  --amber-bg: rgba(178, 95, 0, 0.12);
  --red: #c4302b;
  --red-bg: rgba(196, 48, 43, 0.10);
  --blue: #0a66d8;
  --blue-bg: rgba(10, 102, 216, 0.10);
  --violet: #7a4fd1;
  --violet-bg: rgba(122, 79, 209, 0.12);
  --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.05);
  --shadow-md: 0 4px 14px rgba(0, 0, 0, 0.08);
  --overlay: rgba(250, 250, 248, 0.94);
  --radius-sm: 6px;
  --radius-md: 10px;
  --sb-w: 212px;
  --font-sans: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "Helvetica Neue", Helvetica, Arial, sans-serif;
  --font-mono: "SF Mono", SFMono-Regular, ui-monospace, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --bg: #1b1a1f;
    --bg-subtle: #2a292e;
    --card: #222126;
    --sidebar: #18171c;
    --border: #38373d;
    --border-light: #2d2c31;
    --text: #e8e8e6;
    --text-secondary: #a09fa5;
    --text-muted: #7a7980;
    --accent: #3d8ef5;
    --accent-soft: rgba(61, 142, 245, 0.16);
    --accent-fg: #ffffff;
    --brand: #6aa8ff;
    --green: #3ccb6c;
    --green-bg: rgba(60, 203, 108, 0.14);
    --amber: #f0a33a;
    --amber-bg: rgba(240, 163, 58, 0.15);
    --red: #ff6159;
    --red-bg: rgba(255, 97, 89, 0.14);
    --blue: #6aa8ff;
    --blue-bg: rgba(106, 168, 255, 0.14);
    --violet: #b08cff;
    --violet-bg: rgba(176, 140, 255, 0.16);
    --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.4);
    --shadow-md: 0 4px 14px rgba(0, 0, 0, 0.45);
    --overlay: rgba(27, 26, 31, 0.94);
  }
}

*, *::before, *::after {
  box-sizing: border-box;
  margin: 0;
  padding: 0;
}

html, body {
  background: var(--bg);
  color: var(--text);
  font-family: var(--font-sans);
  font-size: 13px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
}

input, button, select, textarea, optgroup, option {
  font-family: inherit;
  font-size: inherit;
  color: inherit;
}

code, pre, kbd, samp, .mono, .font-mono, .mono-tag, .data-mono {
  font-family: var(--font-mono);
}

h1, h2, h3, h4, h5, h6, .brand-title, .brand-name, .page-title, .section-title {
  font-family: var(--font-sans);
}

/* Sidebar shell — the same on every page. Fixed on the left; the page
   makes room for it through :has, so pages need no wrapper. */
body:has(.app-sidebar) { padding-left: var(--sb-w); }
.app-sidebar {
  position: fixed;
  inset: 0 auto 0 0;
  width: var(--sb-w);
  display: flex;
  flex-direction: column;
  background: var(--sidebar);
  border-right: 1px solid var(--border);
  z-index: 200;
  user-select: none;
}
.sb-top {
  display: flex;
  align-items: center;
  gap: 8px;
  height: 48px;
  padding: 0 16px;
  flex-shrink: 0;
}
/* The macOS window has no title bar: the traffic lights sit over the
   sidebar's top-left, and this strip drags the window. */
.macos-app .sb-top { padding-left: 84px; -webkit-app-region: drag; height: 52px; }
.macos-app .sb-top a { -webkit-app-region: no-drag; }
.sb-brand {
  font-size: 13px;
  font-weight: 700;
  letter-spacing: -0.01em;
  color: var(--text);
  text-decoration: none;
}
.sb-nav { display: flex; flex-direction: column; gap: 1px; padding: 4px 8px 10px; }
.sb-link {
  display: flex;
  align-items: center;
  gap: 9px;
  padding: 6px 10px;
  border-radius: var(--radius-sm);
  color: var(--text-secondary);
  text-decoration: none;
  font-size: 13px;
  font-weight: 500;
}
.sb-link svg { width: 16px; height: 16px; flex-shrink: 0; opacity: 0.85; }
.sb-link:hover { background: var(--bg-subtle); color: var(--text); }
.sb-link.active { background: var(--accent-soft); color: var(--accent); }
.sb-link.sub { padding: 3px 10px 3px 35px; font-size: 12px; }
.sb-link.sub svg { display: none; }
.sb-head {
  padding: 10px 18px 6px;
  font-size: 11px;
  font-weight: 600;
  color: var(--text-muted);
  display: flex;
  justify-content: space-between;
}
.sb-pool { flex: 1; overflow-y: auto; padding: 0 8px; }
.sb-prov {
  display: grid;
  grid-template-columns: 8px 1fr auto;
  align-items: center;
  gap: 8px;
  padding: 4px 10px;
  border-radius: var(--radius-sm);
  font-size: 12px;
  color: var(--text);
  text-decoration: none;
}
.sb-prov:hover { background: var(--bg-subtle); }
.sb-prov .q { color: var(--text-muted); font-size: 11px; font-variant-numeric: tabular-nums; }
.sb-prov .bill { font-size: 10px; color: var(--text-muted); margin-left: 5px; }
.dot { width: 7px; height: 7px; border-radius: 50%; background: var(--text-muted); }
/* Colour is for what needs a look: a working provider is plain. */
.dot.ok { background: var(--text-secondary); }
.dot.warn { background: var(--amber); }
.dot.bad { background: var(--red); }
.dot.off { background: transparent; border: 1px solid var(--text-muted); }
.sb-foot {
  border-top: 1px solid var(--border);
  padding: 10px 18px 14px;
  font-size: 11.5px;
  color: var(--text-secondary);
  line-height: 1.6;
}
.sb-foot b { color: var(--text); font-weight: 600; font-variant-numeric: tabular-nums; }
/* Narrow window: the sidebar becomes an icon rail. */
@media (max-width: 900px) {
  :root { --sb-w: 56px; }
  .sb-brand, .sb-link span, .sb-head, .sb-prov .name, .sb-prov .q, .sb-foot { display: none; }
  .sb-link, .sb-link.sub { justify-content: center; padding: 8px 0; }
  .sb-link.sub svg { display: block; }
  .sb-prov { grid-template-columns: 8px; justify-content: center; padding: 5px 0; }
  .macos-app .sb-top { padding-left: 16px; height: 72px; align-items: flex-end; }
}

/* Legacy top header — no page renders it any more; kept harmless. */
.top-header { display: none; }

/* Common Layout */
.page-container {
  max-width: 1160px;
  margin: 0 auto;
  padding: 24px 20px 60px;
}
.section-title {
  font-size: 12px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--text-secondary);
  margin-bottom: 12px;
}
.card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 18px 20px;
  margin-bottom: 20px;
}
.card-plain {
  padding: 16px 0;
  margin-bottom: 20px;
}

/* Badges & Tables */
.badge {
  display: inline-flex;
  align-items: center;
  padding: 2px 7px;
  border-radius: 4px;
  font-size: 11px;
  font-weight: 600;
}
.badge-pass { background: var(--green-bg); color: var(--green); }
.badge-warn { background: var(--amber-bg); color: var(--amber); }
.badge-fail { background: var(--red-bg); color: var(--red); }
.badge-info { background: var(--blue-bg); color: var(--blue); }
.badge-neutral { background: var(--bg-subtle); color: var(--text-secondary); }
/* Status dots — one style everywhere: green = ready or working,
   amber = paused or stopped, red = needs attention. */
.live-dot, .status-dot, .model-indicator {
  display: inline-block;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  flex-shrink: 0;
  background: var(--green);
  box-shadow: 0 0 0 2px var(--green-bg);
}
.live-dot, .status-dot.running, .status-dot.starting {
  animation: pulse-dot 2s infinite ease-in-out;
}
.status-dot.paused, .status-dot.interrupted {
  background: var(--amber);
  box-shadow: 0 0 0 2px var(--amber-bg);
}
.status-dot.warn {
  background: var(--amber);
  box-shadow: 0 0 0 2px var(--amber-bg);
}
.status-dot.idle {
  background: var(--border);
  box-shadow: none;
}
.status-dot.partial, .status-dot.failed, .status-dot.needs_attention, .status-dot.budget_exhausted {
  background: var(--red);
  box-shadow: 0 0 0 2px var(--red-bg);
}
@keyframes pulse-dot {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.45; transform: scale(0.85); }
}

table.data-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}
table.data-table th {
  text-align: left;
  padding: 8px 12px;
  font-size: 11px;
  font-weight: 600;
  color: var(--text-secondary);
  border-bottom: 1px solid var(--border);
  text-transform: uppercase;
  letter-spacing: 0.03em;
}
table.data-table td {
  padding: 10px 12px;
  border-bottom: 1px solid var(--border-light);
}
table.data-table tr:last-child td {
  border-bottom: none;
}
.mono {
  font-family: var(--font-mono);
  font-size: 12px;
}

/* Accordion Disclosure Cards */
details.accordion-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  margin-bottom: 20px;
  overflow: hidden;
  transition: all 0.15s ease;
}
details.accordion-card summary {
  padding: 16px 20px;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: space-between;
  user-select: none;
  list-style: none;
  font-size: 12px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--text-secondary);
  transition: background 0.15s ease;
}
details.accordion-card summary::-webkit-details-marker {
  display: none;
}
details.accordion-card summary:hover {
  color: var(--text);
  background: var(--bg-subtle);
}
.accordion-arrow {
  display: inline-block;
  transition: transform 0.2s ease;
  font-size: 11px;
}
details[open] .accordion-arrow {
  transform: rotate(180deg);
}
.accordion-content {
  padding: 0 20px 18px;
  border-top: 1px solid var(--border-light);
}

/* Page toolbar — the bar under the tabs, the same on every page:
   context (pills) on the left, status and actions on the right. */
.page-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  padding: 10px 24px;
  min-height: 50px;
  background: var(--bg);
  border-bottom: 1px solid var(--border-light);
}
.toolbar-group {
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
  min-width: 0;
}
.tool-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 5px 12px;
  font-size: 12.5px;
  font-weight: 500;
  color: var(--text-secondary);
  box-shadow: var(--shadow-sm);
  white-space: nowrap;
  line-height: 17px;
}
.tool-pill b {
  color: var(--text);
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}
.tool-status {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-size: 12.5px;
  font-weight: 500;
  color: var(--text-secondary);
  white-space: nowrap;
}
.tool-note {
  font-size: 12px;
  color: var(--text-muted);
}
.btn {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  color: var(--text);
  padding: 5px 14px;
  font-family: var(--font-sans);
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  white-space: nowrap;
  transition: all 0.15s ease;
  box-shadow: var(--shadow-sm);
}
.btn:hover:not(:disabled) { background: var(--bg-subtle); }
.btn:disabled { opacity: 0.45; cursor: default; }
.btn.subtle { color: var(--text-secondary); }
.btn.danger { color: var(--red); }
.btn.danger:hover:not(:disabled) { background: var(--red-bg); border-color: var(--red); }
.field {
  width: 100%;
  padding: 5px 12px;
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  background: var(--bg);
  color: var(--text);
  font-size: 12.5px;
  line-height: 15px;
  outline: none;
  transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
.field:focus {
  border-color: var(--text-muted);
  box-shadow: 0 0 0 2px var(--accent-soft);
}
@media (max-width: 760px) {
  .page-toolbar { padding: 9px 12px; gap: 8px; }
  .toolbar-group { gap: 8px; }
}
/* Reduce motion (System Settings → Accessibility → Display): no pulsing
   status dots, blinking cursors or slides. Every state they show is also
   written out in text. */
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
    scroll-behavior: auto !important;
  }
}
"""


_ICONS = {
    "chat": '<path d="M4 5h16v11H9l-5 4z"/>',
    "swarm": '<circle cx="6" cy="7" r="2.2"/><circle cx="18" cy="7" r="2.2"/><circle cx="12" cy="17" r="2.2"/><path d="M8 8l3 7M16 8l-3 7M8.2 7h7.6"/>',
    "dashboard": '<path d="M4 19V10M10 19V5M16 19v-6M22 19H2"/>',
    "providers": '<rect x="3" y="4" width="18" height="6" rx="1.5"/><rect x="3" y="14" width="18" height="6" rx="1.5"/><path d="M7 7h.01M7 17h.01"/>',
    "setup": '<circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M4.2 4.2l2.1 2.1M17.7 17.7l2.1 2.1M2 12h3M19 12h3M4.2 19.8l2.1-2.1M17.7 6.3l2.1-2.1"/>',
}


def _icon(name: str) -> str:
    return (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{_ICONS[name]}</svg>'
    )


# Sidebar status: one poll of /v1/pricing and /v1/stats feeds the pool list
# and the day's spend on every page. Pages that want the same numbers listen
# for the "waypost:status" event instead of polling again.
SIDEBAR_JS = r"""
(function () {
  const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const money = v => v == null ? '—' : (v === 0 ? '$0' : (v < 0.01 ? '<$0.01' : '$' + v.toFixed(2)));
  function summarize(pricing, stats) {
    const breakers = (stats && stats.breakers) || {};
    const qd = (stats && stats.quota_detail) || {};
    const byProv = {};
    for (const m of (pricing && pricing.models) || []) {
      const p = byProv[m.provider] || (byProv[m.provider] = {
        name: m.provider, models: 0, usable: 0, selectable: 0, local: m.is_local,
        billing: new Set(), rpdLeft: 0, rpdLimit: 0, blocked: 0});
      p.models++;
      if (m.usable) p.usable++;
      if (m.selectable) { p.selectable++; p.billing.add(m.billing || (m.free ? 'free' : 'paid')); }
      const q = qd[m.id];
      if (q && m.selectable) {
        const rpd = q.buckets && q.buckets.rpd;
        if (rpd) { p.rpdLeft += rpd.remaining; p.rpdLimit += rpd.limit; }
        if (q.is_blocked) p.blocked++;
      }
    }
    const provs = Object.values(byProv).map(p => {
      const br = breakers[p.name];
      let state = 'ok', why = 'ready';
      if (!p.selectable) { state = 'off'; why = p.usable ? 'blocked by free-only' : 'no key or offline'; }
      else if (br === 'open') { state = 'bad'; why = 'circuit open'; }
      else if (p.blocked && p.blocked >= p.selectable) { state = 'warn'; why = 'rate limited'; }
      else if (p.rpdLimit && p.rpdLeft / p.rpdLimit < 0.1) { state = 'warn'; why = 'quota low'; }
      const bills = [...p.billing].filter(b => b !== 'free' && b !== 'local');
      return Object.assign(p, {state, why, bill: bills.join(' ')});
    });
    const rank = {ok: 0, warn: 1, bad: 2, off: 3};
    provs.sort((a, b) => rank[a.state] - rank[b.state] || (a.local ? -1 : 0) - (b.local ? -1 : 0) || a.name.localeCompare(b.name));
    return {provs, spend: (stats && stats.spend_today) || null, freeOnly: pricing && pricing.free_only,
            allowed: (pricing && pricing.paid_providers) || []};
  }
  function render(sum) {
    const pool = document.getElementById('sb-pool');
    if (pool) {
      pool.innerHTML = sum.provs.map(p => {
        const q = p.local ? 'local' : (p.rpdLimit ? p.rpdLeft.toLocaleString() + ' left' : (p.state === 'off' ? '' : 'no daily cap'));
        const title = p.name + ' — ' + p.why + (p.rpdLimit ? ' · ' + p.rpdLeft + '/' + p.rpdLimit + ' requests today' : '');
        return '<a class="sb-prov" href="/providers" title="' + esc(title) + '"><span class="dot ' + p.state + '"></span>' +
          '<span class="name">' + esc(p.name) + (p.bill ? '<span class="bill">' + esc(p.bill) + '</span>' : '') + '</span>' +
          '<span class="q">' + esc(q) + '</span></a>';
      }).join('');
      const live = sum.provs.filter(p => p.state === 'ok' || p.state === 'warn').length;
      const head = document.getElementById('sb-pool-count');
      if (head) head.textContent = live + '/' + sum.provs.length;
    }
    const foot = document.getElementById('sb-foot');
    if (foot) {
      const sp = sum.spend;
      const spent = sp ? money(sp.usd) + (sp.unpriced_requests ? '+' : '') : '—';
      const policy = sum.freeOnly ? (sum.allowed.length ? 'free + ' + sum.allowed.join(', ') : 'free only') : 'paid allowed';
      foot.innerHTML = 'Spent today <b>' + esc(spent) + '</b>' +
        (sp && sp.paid_requests ? ' · ' + sp.paid_requests + ' paid' : '') + '<br>Policy <b>' + esc(policy) + '</b>';
      foot.title = sp && sp.unpriced_requests ? sp.unpriced_requests + ' paid answers had no known price' : '';
    }
  }
  async function poll() {
    try {
      const [pricing, stats] = await Promise.all([
        fetch('/v1/pricing').then(r => r.json()),
        fetch('/v1/stats', {headers: {Accept: 'application/json'}}).then(r => r.json()),
      ]);
      const sum = summarize(pricing, stats);
      render(sum);
      window.waypostStatus = {pricing, stats, sum};
      window.dispatchEvent(new CustomEvent('waypost:status', {detail: window.waypostStatus}));
    } catch (e) { /* server restarting — keep the last picture */ }
  }
  window.waypostRefresh = poll;
  poll();
  setInterval(poll, 20000);
})();
"""


def nav_header(active: str = "chat") -> str:
    """The sidebar shell (the name stays: every page calls it)."""

    def link(key: str, label: str, href: str) -> str:
        cls = "sb-link active" if active == key else "sb-link"
        return f'<a href="{href}" class="{cls}" title="{label}">{_icon(key)}<span>{label}</span></a>'

    setup_cls = "sb-link sub active" if active == "setup" else "sb-link sub"
    return f"""<aside class="app-sidebar">
  <div class="sb-top"><a href="/chat" class="sb-brand">Waypost</a></div>
  <nav class="sb-nav">
    {link("chat", "Chat", "/chat")}
    {link("swarm", "Swarm", "/swarm")}
    {link("dashboard", "Dashboard", "/dashboard")}
    {link("providers", "Providers", "/providers")}
    <a href="/setup" class="{setup_cls}" title="Setup">{_icon("setup")}<span>Setup</span></a>
  </nav>
  <div class="sb-head"><span>Pool</span><span id="sb-pool-count"></span></div>
  <div class="sb-pool" id="sb-pool"></div>
  <div class="sb-foot" id="sb-foot"></div>
</aside>
<script>{SIDEBAR_JS}</script>"""


def render_swarm_html() -> str:
    """Live swarm transcript, progress journal, and run controls."""
    page = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Waypost — Swarm</title><link rel="icon" href="__FAVICON__">
<style>
__THEME_CSS__
__MARKDOWN_CSS__
html,body{height:100%;overflow:hidden}
.swarm-app{height:100vh;display:flex;flex-direction:column;background:var(--bg)}
.swarm-left{flex:1 1 280px}.swarm-right{margin-left:auto}
.run-pill{flex:0 1 340px;min-width:0}
.swarm-run-select{width:100%;min-width:0;background:transparent;border:none;outline:none;font-family:var(--font-sans);font-size:12.5px;font-weight:500;color:var(--text);cursor:pointer;text-overflow:ellipsis}
.button-group{display:inline-flex;border-radius:var(--radius-sm);box-shadow:0 1px 2px rgba(0,0,0,.03)}
.button-group .btn{border-radius:0;box-shadow:none}
.button-group .btn+.btn{margin-left:-1px}
.button-group .btn:first-child{border-radius:var(--radius-sm) 0 0 var(--radius-sm)}
.button-group .btn:last-child{border-radius:0 var(--radius-sm) var(--radius-sm) 0}
.swarm-feed{flex:1;overflow:auto;padding:30px 20px 22px}.feed-inner{max-width:850px;margin:0 auto}
.swarm-empty{text-align:center;color:var(--text-secondary);padding:7vh 20px 0}.swarm-empty h1{font-size:25px;color:var(--text);margin:14px 0 5px}.swarm-empty p{font-size:14px;line-height:1.6}
.swarm-mark{display:flex;justify-content:center;margin:24px 0 38px}
.swarm-mark img{width:96px;height:96px;object-fit:contain;filter:drop-shadow(0 6px 14px rgba(0,0,0,.12))}
.feed-item{display:flex;gap:12px;margin:0 0 18px;align-items:flex-start}.feed-item.user{justify-content:flex-end}.feed-body{max-width:85%;min-width:0}
.feed-role{font-size:11px;color:var(--text-muted);font-weight:650;margin:0 0 4px}.feed-item.user .feed-role{text-align:right}
.feed-text{font-size:13px;line-height:1.6;white-space:pre-wrap;overflow-wrap:anywhere}.feed-item.user .feed-text{background:var(--bg-subtle);border:1px solid var(--border-light);border-radius:14px;padding:10px 13px}
.feed-item.monitor .feed-text{border-left:2px solid var(--brand);padding:3px 0 3px 12px}
.feed-item.result .feed-text{border-left:2px solid var(--green);padding:3px 0 3px 12px}
.feed-text.md{white-space:normal;font-size:13.5px}
.feed-log{border-top:1px solid var(--border-light);padding:9px 0;color:var(--text-secondary);font-size:12px;display:flex;gap:12px;align-items:baseline;min-width:0}
.tool-log .tool-summary{color:var(--text)}.tool-log .tool-summary.failed{color:var(--text-muted)}
.tool-links{margin:6px 0 0;padding-left:18px;display:flex;flex-direction:column;gap:6px}.tool-links li{line-height:1.4}
.tool-links a{color:var(--text);text-decoration:underline;text-decoration-color:var(--border);text-underline-offset:2px}.tool-links a:hover{text-decoration-color:currentColor}
.tool-host{margin-left:8px;font-size:11px;color:var(--text-muted)}.tool-note{color:var(--text-muted);font-size:11.5px;margin-top:1px}
.tool-preview{margin-top:6px;padding:6px 9px;border-left:2px solid var(--border);color:var(--text-muted);font-family:var(--font-mono);font-size:11px;white-space:pre-wrap}
.tool-raw{margin-top:6px}.tool-raw summary{cursor:pointer;font-size:11px;color:var(--text-muted)}.tool-raw pre{margin:6px 0 0;max-height:220px;overflow:auto;font-size:11px;white-space:pre-wrap;color:var(--text-muted)}
.feed-log .log-time{font-family:var(--font-mono);font-size:10px;color:var(--text-muted);width:58px;flex:none}.feed-log .log-label{font-weight:650;color:var(--text);min-width:110px}.feed-log .log-detail{white-space:pre-wrap;overflow-wrap:anywhere;min-width:0}
.swarm-board{border-bottom:1px solid var(--border-light);background:var(--bg);padding:0 24px}
.swarm-board summary{cursor:pointer;font-size:12px;font-weight:650;color:var(--text-secondary);padding:8px 0;list-style:none}
.swarm-board summary::-webkit-details-marker{display:none}.swarm-board summary::before{content:"▸ ";color:var(--text-muted)}.swarm-board[open] summary::before{content:"▾ "}
.board-list{max-width:850px;margin:0 auto;max-height:30vh;overflow:auto;padding:0 0 10px}
.board-entry{display:flex;gap:10px;font-size:12px;line-height:1.5;padding:4px 0;border-top:1px solid var(--border-light);min-width:0}
.board-kind{flex:none;width:86px;font-weight:650;color:var(--text)}.board-kind.dead_end{color:var(--red)}.board-kind.assumption{color:var(--amber)}.board-kind.decision{color:var(--green)}
.task-row{display:flex;gap:10px;align-items:baseline;font-size:12px;line-height:1.5;padding:4px 0;border-top:1px solid var(--border-light);min-width:0}
.task-status{flex:none;width:118px;font-weight:650;color:var(--text-muted)}.task-status.working,.task-status.checking{color:var(--amber)}.task-status.done{color:var(--green)}.task-status.failed{color:var(--red)}.task-status[title]{cursor:help;text-decoration:underline dotted;text-underline-offset:3px}
.task-id{flex:none;font-weight:650;color:var(--text)}.task-meta{flex:none;color:var(--text-muted)}.task-goal{color:var(--text-secondary);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0}
.board-text{white-space:pre-wrap;overflow-wrap:anywhere;min-width:0;color:var(--text-secondary)}.board-author{color:var(--text-muted)}
.run-views{display:flex;gap:20px;padding:0 24px;border-bottom:1px solid var(--border-light)}
.run-views a{display:inline-flex;align-items:center;gap:6px;padding:9px 1px;color:var(--text-secondary);font-size:13px;text-decoration:none;border-bottom:2px solid transparent}
.run-views a[aria-current="page"]{color:var(--text);font-weight:650;border-bottom-color:var(--accent)}
#board-count{font-size:11px;font-variant-numeric:tabular-nums;color:var(--text-muted)}
#journal-panel{min-height:0;flex:1;display:flex;flex-direction:column}
#journal-panel[hidden],#board-panel[hidden]{display:none}
#board-panel{flex:1;min-height:0;overflow:auto;padding:16px 20px}
#board-panel .board-entry{padding:12px 0;font-size:13px}
#board-panel .board-entry:first-child{border-top:0}
#board-panel summary{cursor:pointer;color:var(--text);margin:5px 0}
#board-panel blockquote{margin:6px 0;padding-left:12px;border-left:2px solid var(--border)}
.exchange-section{padding:0 0 14px;border-bottom:1px solid var(--border-light);margin-bottom:16px}
.exchange-section h2{font-size:15px;margin:5px 0 10px}
.exchange-empty{font-size:13px;color:var(--text-muted)}
.exchange-row{padding:7px 0;font-size:13px;overflow-wrap:anywhere}
.exchange-row time{color:var(--text-muted);font:11px var(--font-mono);margin-right:8px}
.exchange-row p{margin:4px 0;white-space:pre-wrap;color:var(--text-secondary)}
#board-empty{color:var(--text-muted);text-align:center;margin:8vh 0}
.swarm-composer{padding:12px 20px 15px;background:var(--card);border-top:1px solid var(--border-light)}
.composer-inner{max-width:850px;margin:auto}.composer-box{display:flex;gap:10px;align-items:flex-end;border:1px solid var(--border);border-radius:12px;background:var(--card);box-shadow:0 2px 7px rgba(0,0,0,.035);padding:9px 9px 9px 14px}
.composer-box textarea{width:100%;border:0;outline:0;resize:none;min-height:30px;max-height:145px;font:inherit;font-size:13px;line-height:1.5;color:var(--text);background:transparent}
.composer-send{width:34px;height:34px;flex:none;border:0;border-radius:50%;background:var(--accent);color:var(--accent-fg);font-size:17px;cursor:pointer}.composer-send:disabled{opacity:.5;cursor:default}
.composer-help{font-size:11px;color:var(--text-muted);text-align:center;margin-top:7px}.composer-error{font-size:12px;color:var(--red);max-width:850px;margin:0 auto 7px;display:none}
@media(max-width:760px){.swarm-board{padding:0 12px}.board-kind{width:70px}.task-status{width:92px}.task-meta{display:none}.swarm-right{margin-left:0}.btn{padding:5px 10px}.swarm-feed{padding:18px 13px}.feed-body{max-width:94%}.swarm-composer{padding:10px 12px}}
</style></head><body><div class="swarm-app">
__NAV_HEADER__
<div class="page-toolbar">
  <div class="toolbar-group swarm-left">
    <div class="tool-pill run-pill"><select id="run-select" class="swarm-run-select" aria-label="Swarm runs"><option value="">New task</option></select></div>
    <button id="new-button" class="btn" title="New task (Cmd+K)">New</button>
  </div>
  <div class="toolbar-group swarm-right">
    <span id="run-status" class="tool-status"><span class="status-dot"></span><span>Ready for a task</span></span>
    <div class="button-group" role="group" aria-label="Run controls">
      <button id="pause-button" class="btn" disabled>Pause</button>
      <button id="resume-button" class="btn" disabled>Resume</button>
      <button id="interrupt-button" class="btn" disabled>Interrupt</button>
    </div>
    <button id="delete-button" class="btn danger" title="Delete this task and its files" disabled>Delete</button>
  </div>
</div>
<nav class="run-views" aria-label="Разделы прогона">
  <a id="journal-link" href="#journal" aria-current="page">Оркестратор</a>
  <a id="board-link" href="#board">Доска <span id="board-count"></span></a>
  <span id="agent-tabs" style="display:inline-flex;gap:4px;align-items:center"></span>
  <button id="add-agent-btn" type="button" class="btn" style="margin-left:6px;padding:3px 9px;font-size:12px" hidden title="Добавить агента (до 5)">+ Агент</button>
</nav>
<div id="journal-panel">
<details id="tasks-panel" class="swarm-board" open hidden><summary>Agents <span id="tasks-count"></span></summary><div id="tasks-list" class="board-list"></div></details>
<main id="feed" class="swarm-feed"><div id="feed-inner" class="feed-inner">
  <div id="empty" class="swarm-empty"><div class="swarm-mark"><img src="__GLYPH_URI__" alt=""></div><h1>What should the swarm do?</h1>
    <p>Describe the result you want. Agents will plan the work, show their actions, and verify the outcome.<br>You can refine the task and control the run as it goes.</p></div>
</div></main></div>
<section id="board-panel" aria-labelledby="board-link" hidden>
  <div class="feed-inner">
    <section class="exchange-section"><h2>Между исполнителями</h2>
      <p class="exchange-empty" id="peer-empty">В журнале пока нет обмена между исполнителями.</p>
      <div id="peer-exchanges"></div></section>
    <section class="exchange-section"><h2>Проверка результата</h2>
      <p class="exchange-empty" id="review-empty">В журнале пока нет событий проверки.</p>
      <div id="review-exchanges"></div></section>
    <h2 style="font-size:15px">Публикации на доске</h2>
  </div>
  <div id="board-empty">Агенты пока ничего не опубликовали.</div>
  <div id="board-list" class="feed-inner"></div>
</section>
<section id="agent-panel" aria-label="Вкладка агента" hidden style="flex:1;overflow:auto;padding:16px 24px">
  <div id="agent-detail" class="feed-inner"></div>
</section>
<div class="swarm-composer"><div id="composer-error" class="composer-error"></div><div class="composer-inner">
  <div class="composer-box"><textarea id="message" rows="1" placeholder="A task for the swarm, or a follow-up…" aria-label="Message to the swarm"></textarea><button id="send-button" class="composer-send" aria-label="Send">↑</button></div>
  <div class="composer-help">Enter — send · Shift+Enter — new line · Pause and resume keep the work so far</div>
</div></div></div>
<script>
__MARKDOWN_JS__
const $ = id => document.getElementById(id);
let runId = localStorage.getItem('waypost-swarm-run') || '';
let offset = 0, busy = false, currentStatus = '', pollInFlight = false, initialized = false, newRunMode = false, finalRound = null;
const escapeHtml = text => String(text ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
function showError(message){$('composer-error').textContent=message;$('composer-error').style.display=message?'block':'none'}
function scrollDown(){const feed=$('feed');if(feed.scrollHeight-feed.scrollTop-feed.clientHeight<240)feed.scrollTop=feed.scrollHeight}
function addBubble(role,text,type='agent'){
  $('empty').style.display='none';const row=document.createElement('div');row.className='feed-item '+type;
  row.innerHTML='<div class="feed-body"><div class="feed-role">'+escapeHtml(role)+'</div>'+(type==='user'?'<div class="feed-text">'+escapeHtml(text):'<div class="feed-text md">'+renderMarkdown(text))+'</div></div>';
  $('feed-inner').appendChild(row);scrollDown();
}
// Events are stamped in UTC; show them on the viewer's own clock.
const clock=t=>{const d=new Date(t||'');return isNaN(d)?'':d.toLocaleTimeString([],{hour:'2-digit',minute:'2-digit',second:'2-digit',hour12:false})};
function needsText(n){
  // What the agent's role asked the router for (swarm/roles.py).
  if(!n||!n.tier_hint)return '';
  return ' · needs '+(n.task_class?n.task_class+', ':'')+'tier '+n.tier_hint+(n.thinking_mode?', thinking':'');
}
function addLog(time,label,detail){
  $('empty').style.display='none';const row=document.createElement('div');row.className='feed-log';
  row.innerHTML='<span class="log-time">'+escapeHtml(clock(time))+'</span><span class="log-label">'+escapeHtml(label)+'</span><span class="log-detail">'+escapeHtml(detail)+'</span>';
  $('feed-inner').appendChild(row);scrollDown();
}
// A tool's answer as a person reads it: what happened in one line, the
// pages it found, a short preview; the raw answer stays one click away.
const TOOL_NAMES={web_search:'searched the web',fetch_url:'opened a page',read_file:'read a file',write_file:'wrote a file',
  list_files:'looked at files',run_python:'ran code',run_artifact:'ran the result',read_observation:'re-read a result',
  read_task_result:'read a task result',read_board_source:'read a board source',board_post:'posted to the board'};
function addToolLog(e,agent){
  const v=e.view;$('empty').style.display='none';const row=document.createElement('div');row.className='feed-log tool-log';
  let html='<span class="log-time">'+escapeHtml(clock(e.time))+'</span><span class="log-label">'+escapeHtml(agent+' · '+(TOOL_NAMES[e.tool]||e.tool||'result'))+'</span><div class="log-detail">'
    +'<div class="tool-summary'+(v.failed?' failed':'')+'">'+escapeHtml(v.summary||'')+'</div>';
  if(v.links?.length)html+='<ol class="tool-links">'+v.links.map(l=>'<li><a href="'+escapeHtml(l.url)+'" target="_blank" rel="noopener noreferrer" title="'+escapeHtml(l.url)+'">'+escapeHtml(l.title||l.url)+'</a>'
    +(l.host?'<span class="tool-host">'+escapeHtml(l.host)+'</span>':'')+(l.note?'<div class="tool-note">'+escapeHtml(l.note)+'</div>':'')+'</li>').join('')+'</ol>';
  if(v.preview)html+='<div class="tool-preview">'+escapeHtml(v.preview)+'</div>';
  if(e.observation)html+='<details class="tool-raw"><summary>Raw answer</summary><pre>'+escapeHtml(e.observation)+'</pre></details>';
  row.innerHTML=html+'</div>';$('feed-inner').appendChild(row);scrollDown();
}
// Sessions are <run>:t|v|q:<task>:<attempt>[...]: the agent doing a task,
// its independent checker (#2 = second checker), a quorum voter.
const agentOf=e=>{const id=e.session||'';const s=id.split(':').slice(1);const kind=s[0],task=s[1];
  if(!['t','v','q'].includes(kind)||!task)return s.pop()||'agent';
  const attempt=parseInt(s[2])||1;
  const label=(kind==='v'?'check · ':kind==='q'?'quorum · ':'')+task+(attempt>1?' #'+attempt:'');
  return kind==='q'?label+' · vote '+(parseInt(s[3])||1):label+(id.endsWith('#2')?' · re-check':'')};
const agentKey=key=>agentOf({session:'run:'+(key||'')});
const secs=e=>e.seconds!=null?' · '+e.seconds+' s':'';
const ladder=e=>{const p=e.router?.fallback_path||[];return p.length>1?' · tried: '+p.join(' → '):''};
const BOARD_KINDS={fact:'Fact',decision:'Decision',assumption:'Assumption',dead_end:'Dead end',question:'Question'};
const boardKinds={fact:'Факт',decision:'Решение',assumption:'Допущение',dead_end:'Тупик',question:'Поручение',proposal:'Предложен итог'};
const boardStatuses={resolved:'Разрешено',superseded:'Выбран другой итог',pending:'На проверке',proposed:'Предложен',unverified:'Проверка недоступна',confirmed:'Подтверждено',disputed:'Оспорено',needed:'Открыт',claimed:'В работе',waiting:'Ожидает ответа',done:'Готово',partial:'Частичный ответ',blocked:'Заблокирован',dead_end:'Тупик'};
let boardSnapshot='', lastAgentsDetail=[], maxHiveAgents=5, currentEngine='hive';
const activeAgentTab=()=>{const m=/^#agent:([A-Za-z0-9_-]+)$/.exec(location.hash||'');return m?m[1]:''};
const boardSelected=()=>location.hash==='#board';
function selectView(){
  const board=boardSelected(), agent=activeAgentTab();
  $('journal-panel').hidden=board||Boolean(agent);
  $('board-panel').hidden=!board;
  $('agent-panel').hidden=!agent;
  $('journal-link').toggleAttribute('aria-current',!board&&!agent);
  if(!board&&!agent)$('journal-link').setAttribute('aria-current','page');
  $('board-link').toggleAttribute('aria-current',board);
  if(board)$('board-link').setAttribute('aria-current','page');
  for(const a of $('agent-tabs').querySelectorAll('a')){
    if(a.dataset.agent===agent)a.setAttribute('aria-current','page');
    else a.removeAttribute('aria-current');
  }
  if(agent)renderAgentDetail(agent);
}
function renderAgentTabs(agents=[],maxCount=5,engine=''){
  lastAgentsDetail=agents||[];maxHiveAgents=maxCount||5;currentEngine=engine||'';
  const holder=$('agent-tabs'),addBtn=$('add-agent-btn');
  if(engine!=='hive'){holder.innerHTML='';addBtn.hidden=true;return}
  const active=activeAgentTab();
  holder.innerHTML=lastAgentsDetail.map(a=>{
    const cur=a.name===active?' aria-current="page"':'';
    const dot=a.status==='working'?'● ':a.status==='done'?'✓ ':a.status==='blocked'?'! ':'';
    return '<a href="#agent:'+escapeHtml(a.name)+'" data-agent="'+escapeHtml(a.name)+'" title="'+escapeHtml((a.model||'')+' · '+(a.role||''))+'"'+cur+'>'+dot+'@'+escapeHtml(a.name)+'</a>';
  }).join('');
  addBtn.hidden=false;
  addBtn.disabled=lastAgentsDetail.length>=maxHiveAgents;
  addBtn.textContent='+ Агент ('+lastAgentsDetail.length+'/'+maxHiveAgents+')';
  if(active)renderAgentDetail(active);
}
function renderAgentDetail(name){
  const box=$('agent-detail');
  const a=lastAgentsDetail.find(x=>x.name===name);
  if(!a){box.innerHTML='<p class="exchange-empty">Агент @'+escapeHtml(name)+' не найден.</p>';return}
  const msgs=(a.messages||[]).slice().reverse();
  const q=a.queued?.length?' · в очереди: '+escapeHtml(a.queued.join(', ')):'';
  const head='<div class="board-entry" style="margin-bottom:14px"><span class="board-kind decision">@'+escapeHtml(a.name)+' · '+escapeHtml(a.status||'idle')+'</span><div class="board-text"><div><strong>LLM:</strong> <code>'+escapeHtml(a.model||'auto')+'</code> · <strong>ходов:</strong> '+escapeHtml(a.turns||0)+q+'</div><div><strong>Роль:</strong> '+escapeHtml(a.role||'—')+'</div><div style="opacity:.75;font-size:12px"><strong>Worktree:</strong> <code>'+escapeHtml(a.worktree||'—')+'</code></div></div></div>';
  const body=msgs.length?msgs.map(m=>{
    const to=(m.to||[]).map(t=>'@'+t).join(', ')||'@all';
    return '<div class="board-entry"><span class="board-kind '+escapeHtml(m.kind||'post')+'">'+escapeHtml(m.id||'')+' · '+escapeHtml(m.from||'')+' → '+escapeHtml(to)+(m.auto?' · auto':'')+'</span><div class="board-text md">'+renderMarkdown(m.text||'')+'</div></div>';
  }).join(''):'<p class="exchange-empty">У @'+escapeHtml(a.name)+' пока нет сообщений на доске.</p>';
  box.innerHTML=head+body;
}
function renderBoard(board=[]){
  const list=$('board-list'),snapshot=JSON.stringify(board);
  $('board-empty').hidden=board.length>0;
  if(snapshot===boardSnapshot)return;
  boardSnapshot=snapshot;
  const expanded=new Set(Array.from(list.querySelectorAll('details[open]'),d=>d.dataset.sourceId));
  list.innerHTML=board.slice().reverse().map(b=>{
    const sources=b.sources||(b.source?[b.source]:[]);
    const details=sources.map((src,i)=>{const id=b.id+'-'+i;
      const files=Object.entries(src.artifact_hashes||{}).map(([p,h])=>escapeHtml(p)+' · '+escapeHtml(h)).join('<br>');
      return '<details data-source-id="'+escapeHtml(id)+'"'+(expanded.has(id)?' open':'')+'><summary>'+
        (files?'Результат теста':'Цитата из источника')+' · #'+escapeHtml(b.id)+' ('+(i+1)+')</summary><blockquote>'+
        escapeHtml(src.content)+'</blockquote>'+(files||escapeHtml(src.url||''))+'</details>'}).join('');
    const notes=(b.comments||[]).map(c=>'<div>'+escapeHtml(c.author)+(c.to_task?' → '+escapeHtml(c.to_task):'')+' · '+escapeHtml(c.text)+'</div>').join('');
    const reason=b.receipt?.decision?.reason;
    const reviewer=b.receipt?.checker||b.reviewer;
    const origin=(b.entry_ids||(b.reply_to?[b.reply_to]:[])).map(id=>'<button type="button" data-board-origin="'+escapeHtml(id)+'">К записи №'+escapeHtml(id)+'</button> ').join('');
    const assignment=b.role?'<div>'+escapeHtml(b.author)+' → '+escapeHtml(b.role)+(b.responder?' · '+escapeHtml(b.responder):'')+'</div>':'';
    const rationale=[b.reason,b.coverage,...(b.findings||[])].filter(Boolean).map(x=>'<div>'+escapeHtml(x)+'</div>').join('');
    return '<div class="board-entry" id="board-entry-'+escapeHtml(b.id)+'"><span class="board-kind '+escapeHtml(b.kind)+'">№'+escapeHtml(b.id)+' · '+escapeHtml(boardKinds[b.kind]||b.kind)+'</span><div class="board-text">'+origin+assignment+escapeHtml(b.text)+rationale+' <span class="board-author">— '+escapeHtml(b.author||'')+
      (b.status?' · '+escapeHtml(boardStatuses[b.status]||b.status):'')+(reviewer?' · '+escapeHtml(agentKey(reviewer)):'')+'</span>'+details+notes+(reason?'<div>'+escapeHtml(reason)+'</div>':'')+
      (b.answer?'<blockquote>'+escapeHtml(b.answer)+'</blockquote>':'')+'</div></div>'
  }).join('')}
$('board-list').addEventListener('click',event=>{
  const button=event.target.closest('[data-board-origin]');
  if(button)$('board-entry-'+button.dataset.boardOrigin)?.scrollIntoView({block:'center'});
});
const parents=new Map(),postRequests=new Map(),checkers=new Set();
function resetExchanges(){
  parents.clear();postRequests.clear();checkers.clear();
  for(const group of ['peer','review']){
    $(group+'-exchanges').replaceChildren();$(group+'-empty').hidden=false;
  }
}
function exchange(group,e,title,body=''){
  const row=document.createElement('div');row.className='exchange-row';
  const time=document.createElement('time');time.textContent=clock(e.time);
  const label=document.createElement('strong');label.textContent=title;row.append(time,label);
  if(body){const p=document.createElement('p');p.textContent=body;row.appendChild(p)}
  $(group+'-empty').hidden=true;$(group+'-exchanges').prepend(row);
}
const sameWorker=(a,b)=>a.split(':').slice(0,2).join(':')===b.split(':').slice(0,2).join(':');
function exchangeEvent(e){
  if(e.event==='goal_candidate')return exchange('review',e,agentKey(e.author)+' предложил итог',e.answer);
  if(e.event==='finish_proposed')return exchange('peer',e,agentKey(e.author)+' предложил итог · №'+e.entry_id,e.coverage);
  if(e.event==='finish_reviewed')return exchange('review',e,agentKey(e.reviewer||'')+' → №'+e.entry_id,
    (boardStatuses[e.status]||e.status)+' '+(e.findings||[]).join('\n'));
  if(e.event==='task_posted'&&e.parent){
    const sender=e.requested_by?agentKey(e.requested_by):e.parent;
    parents.set(e.task,sender);
    return exchange('peer',e,sender+' → '+e.task,(e.task.includes('.peer~')?'Вопрос: ':'Подзадача: ')+e.goal);
  }
  if(e.event==='task_claimed'&&parents.has(e.task))
    return exchange('peer',e,e.task+' взял задачу от '+parents.get(e.task));
  if(e.event==='result_delivered')
    return exchange('peer',e,e.sender+' → '+agentKey(e.recipient),'Результат в контексте исполнителя ('+(boardStatuses[e.status]||e.status)+'): '+e.text);
  if(e.event==='llm_request'){
    const key=(e.session||'').split(':').slice(1).join(':');
    if(key.startsWith('v:')&&!checkers.has(key)){
      checkers.add(key);return exchange('review',e,'Началась проверка задачи '+key.split(':')[1],agentKey(key));
    }
  }
  if(e.event==='verified')return exchange('review',e,'Результат задачи '+e.task+' подтверждён');
  if(e.event==='verify_failed')return exchange('review',e,'Результат задачи '+e.task+' отклонён',(e.problems||[]).join('\n'));
  if(e.event==='verification_unavailable')return exchange('review',e,'Проверка задачи '+e.task+' недоступна');
  if(e.event==='tool_started'&&e.tool==='board_post')postRequests.set(e.task,e.arguments||{});
  if(e.event!=='tool_finished')return;
  const group=/^[vq]:/.test(e.task)?'review':'peer',reader=agentKey(e.task),result=e.board_result;
  if(e.tool==='board_post'){
    const args=postRequests.get(e.task);postRequests.delete(e.task);
    if(result?.posted&&args?.to_task)return exchange(group,e,reader+' → '+args.to_task+' · запись №'+args.entry_id,args.text);
    if(result?.posted&&args?.entry_id&&result.target_author&&!sameWorker(result.target_author,e.task))
      return exchange(group,e,reader+' → '+agentKey(result.target_author)+' · комментарий к записи №'+args.entry_id,args.text);
  }
  if(e.tool==='read_board_source'&&result?.author&&!sameWorker(result.author,e.task))
    return exchange(group,e,reader+' прочитал источник от '+agentKey(result.author)+' · №'+result.entry_id,result.content);
  if(e.tool==='read_task_result'&&result?.task_id&&result.task_id!==e.task.split(':')[1])
    return exchange(group,e,reader+' прочитал результат '+result.task_id,result.content);
}
// A task's state as a person reads it: who is on it and what it waits for.
function taskState(t){
  if(t.status==='claimed')return t.phase==='verifying'?['checking','being checked']:['working','working'];
  if(t.status==='needed')return t.attempts?['queued','retry queued']:['queued','queued'];
  if(t.status==='waiting')return ['queued','waits for subtasks'];
  if(t.status==='done')return ['done',t.verified?'accepted ✓':'done'];
  if(t.status==='partial')return t.assessment==='time_limit'?['stopped',/steps are used up/.test(t.why||'')?'out of steps':'out of time']:
    t.assessment==='verification_unavailable'?['stopped','not verified']:t.assessment==='rejected'?['failed','rejected']:['failed','not accepted'];
  if(t.status==='blocked')return ['failed','blocked'];
  if(t.status==='dead_end')return ['failed','dead end'];
  return ['queued',t.status||''];
}
function renderTasks(tasks){const panel=$('tasks-panel');if(!tasks||!tasks.length){panel.hidden=true;return}
  panel.hidden=false;const states=tasks.map(taskState);
  const n=k=>states.filter(s=>s[0]===k).length;
  $('tasks-count').textContent='· '+n('working')+' working · '+n('checking')+' checking · '+tasks.filter(t=>t.status==='done').length+'/'+tasks.length+' done';
  $('tasks-list').innerHTML=tasks.map((t,i)=>'<div class="task-row" style="padding-left:'+(Math.min(t.depth||0,4)*16)+'px"><span class="task-status '+states[i][0]+'"'+(t.why?' title="'+escapeHtml(t.why)+'"':'')+'>'+escapeHtml(states[i][1])+'</span><span class="task-id">'+escapeHtml(t.id)+'</span><span class="task-meta">'+escapeHtml([t.kind,t.attempts>1?'attempt '+t.attempts:'',t.model||'',t.depends_on?.length?'after '+t.depends_on.join(', '):''].filter(Boolean).join(' · '))+'</span><span class="task-goal" title="'+escapeHtml(t.goal)+'">'+escapeHtml(t.goal)+'</span></div>').join('')}
function eventView(e){
  const kind=e.event||'';const task=e.task||e.role||'';
  if(kind==='user_task')return addBubble('You',e.text,'user');
  if(kind==='user_message_queued')return addBubble('You · follow-up',e.text,'user');
  if(kind==='plan')return addBubble('Swarm plan', (e.plan?.tasks||[]).map((t,i)=>(i+1)+'. '+t.role+' — '+t.instruction).join('\n'), 'monitor');
  if(kind==='progress_assessment')return addBubble('Progress agent · '+e.action,e.reason+(e.guidance?'\n'+e.guidance:''),'monitor');
  if(kind==='task_done')return addLog(e.time,'Finished · '+agentKey(task),e.role||'');
  if(kind==='tool_started')return addLog(e.time,agentKey(task)+' · '+e.tool, e.arguments?.path||e.arguments?.code?.slice(0,100)||'');
  if(kind==='tool_finished')return e.view?addToolLog(e,agentKey(task)):addLog(e.time,agentKey(task)+' · result',e.observation||'');
  if(kind==='llm_request')return addLog(e.time,'Request · '+agentOf(e),'waiting for the model…');
  if(kind==='llm_response')return addLog(e.time,'Response · '+agentOf(e),(e.router?.provider||'')+' / '+(e.router?.model||'')+secs(e)+ladder(e));
  if(kind==='llm_error')return addLog(e.time,'Error · '+agentOf(e),(e.status?e.status+' · ':'')+(e.error||'')+secs(e)+ladder(e));
  if(kind==='invalid_output')return addLog(e.time,'Fixing the response · '+agentKey(task),e.error||'Invalid format');
  if(kind==='task_posted')return addLog(e.time,'Board · needed '+e.task,(e.goal||'')+(e.depends_on?.length?' · after: '+e.depends_on.join(', '):''));
  if(kind==='task_claimed')return addLog(e.time,'Claimed · '+e.task,(e.work_kind||'')+(e.attempt>1?' · attempt '+e.attempt:'')+needsText(e.needs));
  if(kind==='mark_done')return addLog(e.time,'Done · '+e.task,(e.verified?'✓ verified'+(e.work_kind==='build'?' by running':''):'')+(e.files?.length?' · '+e.files.join(', '):''));
  if(kind==='task_split')return addLog(e.time,'Split · '+e.task,'subtasks: '+(e.children||[]).join(', '));
  if(kind==='task_dead_end')return addLog(e.time,'Dead end · '+e.task,e.reason||'');
  if(kind==='verified')return addLog(e.time,'Verified · '+e.task,'confirmed by an independent agent ('+(e.work_kind||'')+')');
  if(kind==='verify_failed')return addBubble('Verification failed · '+e.task,(e.problems||[]).map(p=>'- '+p).join('\n'),'monitor');
  if(kind==='checker_stuck')return addLog(e.time,'Checker stuck · '+task,'not a verdict — '+(e.round===1?'another checker takes over':'verification unavailable'));
  if(kind==='verdict_without_evidence')return addLog(e.time,'Verdict without evidence · '+e.task,'discarded — re-verifying');
  if(kind==='answer_cut_off')return addLog(e.time,'Answer cut off · '+e.task,'sent back: a complete answer is needed');
  if(kind==='answer_not_readable')return addLog(e.time,'Answer in JSON · '+e.task,'sent back: readable text is needed');
  if(kind==='verify_unavailable'||kind==='verification_unavailable')return addLog(e.time,'Verification unavailable · '+e.task,e.error||'');
  if(kind==='dead_end_suspected')return addLog(e.time,'Suspected dead end · '+e.task,(e.reason||'')+' — another agent will check');
  if(kind==='task_reused')return addLog(e.time,'Already done · '+e.task,'reused result of '+e.twin);
  if(kind==='task_unverified')return addLog(e.time,'Not verified · '+e.task,'the code was never run — back to the board');
  if(kind==='task_retry')return addLog(e.time,'Retry · '+e.task,e.why||'');
  if(kind==='task_ready_to_integrate')return addLog(e.time,'Integrate · '+e.task,'all subtasks are ready');
  if(kind==='quorum')return addBubble('Quorum · '+e.task,'Dispute: '+(e.between||[]).join(' vs ')+'\nVotes: '+(e.votes||[]).join(', ')+(e.winner?'\nWinner: '+e.winner:'\nUnresolved: no evidence-backed majority'),'monitor');
  if(kind==='swarm_result'){finalRound=e.round;return addBubble('Swarm result',e.text,'result')}
  if(kind==='swarm_done')return addLog(e.time,'Swarm',e.goal_status==='done'&&e.verified?'goal accepted after verification':'partial result — goal not accepted');
  if(kind==='coordinator_plan')return addBubble('Council · plan (round '+e.round+')','Team: '+(e.team||[]).join(', ')+(e.council?' · decided by '+e.council+' models':'')+'\n'+(e.plan||[]).map((x,i)=>(i+1)+'. '+x).join('\n')+(e.facts?.length?'\nFacts: '+e.facts.join('; '):''),'monitor');
  if(kind==='coordinator_step'){const ACT={post:'post requests',deliberate:'debate',review:'review',finish:'deliver',replan:'replan'};
    return addBubble('Council · '+(ACT[e.action]||e.action)+(e.width>1?' · '+e.width+' votes':''),(e.progress?'✓ progress made':'✗ no progress')+(e.looping?' · looping':'')+(e.done?' · done':'')+'\n'+(e.reasoning||'')+(e.question?'\nQuestion: '+e.question:'')+(e.requests?.length?'\nRequests: '+e.requests.join(', '):''),'monitor')}
  if(kind==='request_posted')return addLog(e.time,'Board · request '+e.request,e.need||'');
  if(kind==='volunteers')return addLog(e.time,'Volunteers · '+e.request,(e.offers||[]).length?e.offers.map(o=>o.role+(o.family?' ['+o.family+']':'')+': '+o.approach).join(' | ')+(e.why?' → '+e.why:''):'no one volunteered');
  if(kind==='council'){const SUBJ={'coordinator-plan':'plan','coordinator':'next step',deliberate:'fork'};
    return addLog(e.time,'Council · '+(SUBJ[e.subject]||e.subject),(e.families||[]).filter(Boolean).join(', ')+' → №'+((e.chosen||0)+1)+' · '+({consensus:'consensus','agreed independently':'agreed independently','only one family answered':'only one model alive'}[e.why]||e.why||''))}
  if(kind==='council_vote')return addLog(e.time,'Council · vote '+e.round,'support: '+(e.support||[]).map(n=>'№'+(n+1)).join(', ')+(e.persuaded?.length?' · persuaded by: '+e.persuaded.join('; '):''));
  if(kind==='request_done')return addLog(e.time,(e.status==='failed'?'Stuck · ':'Done · ')+e.request,(e.by||'')+(e.files?.length?' · files: '+e.files.join(', '):''));
  if(kind==='worker_stuck')return addLog(e.time,'Stuck · '+(e.task||''),'6 steps with nothing new — handing back to the lead');
  if(kind==='build_wrap_up')return addLog(e.time,'Deliver · '+(e.task||''),'its run passed and nothing changed since — finish now');
  if(kind==='deliberation')return e.positions?addBubble('Debate · round 1',e.positions.map((p,i)=>'№'+(i+1)+' ['+(p.family||'model')+'] '+p.stance+' — '+p.argument).join('\n'),'monitor'):addLog(e.time,'Debate · round '+e.round,'support: '+(e.support||[]).map(n=>'№'+(n+1)).join(', ')+(e.persuaded?.length?' · persuaded by: '+e.persuaded.join('; '):''));
  if(kind==='ruling')return addBubble('Debate ruling · '+(e.why==='consensus'?'consensus':'by argument'),(e.question?e.question+'\n→ ':'')+e.stance+'\nArgument: '+e.argument+(e.why&&e.why!=='consensus'?'\nWhy: '+e.why:''),'result');
  if(kind==='coordinator_finish')return addLog(e.time,'Lead','work delivered and passed verification');
  if(kind==='collective')return addLog(e.time,'Collective · '+(e.role||''),(e.size||0)+' of '+(e.width||e.size||0)+(e.families?.length?': '+e.families.filter(Boolean).join(', '):'')+(e.reason?' · narrowed: '+e.reason:''));
  if(kind==='collective_narrowed')return;
  if(kind==='review_panel')return addBubble('Review panel · '+(e.passed?'passed':'failed'),(e.votes||[]).map(v=>(v.passed?'✓ ':'✗ ')+(v.family||'model')+(v.findings?.length?': '+v.findings.join('; '):'')).join('\n')+(e.confirmed?.length?'\nConfirmed by ≥2: '+e.confirmed.join('; '):''),'monitor');
  if(kind==='proposals_judged')return addBubble('Judge · '+(e.subject==='plan'?'plan':'result'),'Proposals from: '+(e.families||[]).map(f=>f||'model').join(', ')+'\n'+(e.merged?'Decision: merge the strengths':'Chose proposal #'+((e.chosen||0)+1))+(e.judge_family?' · judge: '+e.judge_family:'')+(e.critiques||[]).map(c=>'\n#'+(c.proposal+1)+': + '+(c.strengths||[]).join('; ')+(c.flaws?.length?' / − '+c.flaws.join('; '):'')).join(''),'monitor');
  if(kind==='judge_failed')return addLog(e.time,'Judge unavailable',(e.error||'')+' · took the first proposal');
  if(kind==='debate')return e.contradictions?.length?addBubble('Debate · round '+e.round,'Contradictions:\n'+e.contradictions.map(c=>'- '+c).join('\n'),'monitor'):addLog(e.time,'Debate · round '+e.round,'no contradictions');
  if(kind==='debate_speaker_failed')return addLog(e.time,'Debate · skipped',e.task+' · '+(e.error||''));
  if(kind==='board_post')return addLog(e.time,'Board · '+(BOARD_KINDS[e.entry_kind]||e.entry_kind),e.text+' — '+(e.author||''));
  if(kind==='lesson_saved')return addLog(e.time,'Memory',(e.passed?'success lesson':'failure lesson')+' saved'+(e.dead_ends?' · dead ends: '+e.dead_ends:''));
  if(kind==='autonomous_finish')return addLog(e.time,e.delivered===false?'Finished without a result':'Finished autonomously',e.reason||'');
  if(kind==='model_call_failed')return addLog(e.time,'Retry · '+agentKey(e.role),'attempt '+e.failure+' · '+(e.error||''));
  if(kind==='router_unreachable')return addLog(e.time,'Router unreachable',(e.role||'')+' · retrying in '+e.next_try_s+' s ('+e.waited+' s elapsed)');
  if(kind==='waiting_for_models')return addLog(e.time,'No live models','pausing '+e.seconds+' s, then retrying the same step · '+(e.reason||''));
  if(kind==='run_stopped')return addLog(e.time,'Status',(e.status||'')+(e.error?' · '+e.error:''));
  if(kind==='paused'||kind==='resumed'||kind==='replan'||kind==='interrupt_requested'||kind==='pause_requested'||kind==='resume_requested')return addLog(e.time,'Control',kind+(e.reason?' · '+e.reason:''));
}
async function api(path,options={}){const response=await fetch(path,options);const raw=await response.text();let data={};try{data=raw?JSON.parse(raw):{}}catch{data={detail:raw||response.statusText||'Request failed'}}if(!response.ok)throw new Error(data.detail||response.statusText||'Request failed');return data}
function setStatus(s,fullBoard){currentStatus=s.status;const labels={starting:'Starting',running:'Running',paused:'Paused',interrupted:'Interrupted',completed:'Completed',partial:'Partial result',failed:'Failed',needs_attention:'Needs input',budget_exhausted:'Budget exhausted'};
  const c=s.collective;const coll=(s.tasks_total?' · tasks '+s.tasks_done+'/'+s.tasks_total:'')+(c?' · collective '+c.size+'/'+c.width:'');
  const collTitle=c?('Last collective: '+c.role+' — '+(c.families||[]).filter(Boolean).join(', ')+(c.reason?'\nNarrowed: '+c.reason:'')):'';
  $('run-status').innerHTML='<span class="status-dot '+escapeHtml(s.status)+'"></span><span title="'+escapeHtml(collTitle)+'">'+escapeHtml(labels[s.status]||s.status)+' · '+escapeHtml(s.phase||'')+' · calls '+escapeHtml(s.calls||0)+escapeHtml(coll)+'</span>';
  $('board-count').textContent=s.board_total??s.board?.length??0;
  if(fullBoard)renderBoard(s.board);
  renderTasks(s.tasks);
  renderAgentTabs(s.agents_detail||[],s.max_agents||5,s.engine||'');
  $('pause-button').disabled=!s.running||s.paused;$('resume-button').disabled=!(s.paused||['interrupted','failed','needs_attention'].includes(s.status));$('interrupt-button').disabled=!s.running;$('delete-button').disabled=false;
  if(['completed','partial'].includes(s.status)&&s.draft&&finalRound!==s.round){finalRound=s.round;addBubble('Swarm result',s.draft,'result')}
  if(['failed','partial','needs_attention','budget_exhausted'].includes(s.status)&&s.error)showError(s.error);
  else if(s.status!=='starting')showError('');
}
async function refreshRuns(){const data=await api('/v1/swarm/runs');const select=$('run-select');const old=runId;
  select.innerHTML='<option value="">New task</option>'+data.runs.map(r=>'<option value="'+escapeHtml(r.id)+'">'+escapeHtml((r.task||'').slice(0,65))+'</option>').join('');
  if(!initialized&&!runId&&!newRunMode&&data.runs.length)runId=data.runs[0].id;
  initialized=true;select.value=runId||'';if(runId!==old)resetFeed();
}
function resetFeed(){resetExchanges();offset=0;finalRound=null;$('feed-inner').innerHTML='<div id="empty" class="swarm-empty"><div class="swarm-mark"><img src="__GLYPH_URI__" alt=""></div><h1>What should the swarm do?</h1><p>Describe the result you want. The Orchestrator manages the Hive, assigns roles across up to 5 pinned LLM agents, and relays their debate on the shared board.</p></div>';showError('');renderBoard([]);$('board-count').textContent='';$('board-panel').scrollTop=0;renderTasks([]);renderAgentTabs([],5,'')}
async function poll(){if(pollInFlight||!runId)return;pollInFlight=true;
  const id=runId,fullBoard=boardSelected(),path='/v1/swarm/runs/'+id;
  try{
    const [status,events]=await Promise.all([api(path+(fullBoard?'?full_board=true':'')),api(path+'/events?offset='+offset)]);
    if(id!==runId)return;
    for(const e of events.events){exchangeEvent(e);eventView(e)}
    offset=events.next_offset;setStatus(status,fullBoard);
  }catch(err){if(id===runId)showError(err.message)}finally{pollInFlight=false;
    if(id!==runId||fullBoard!==boardSelected())poll()}}
window.addEventListener('hashchange',()=>{selectView();poll()});selectView();
async function send(){const text=$('message').value.trim();if(!text||busy)return;busy=true;$('send-button').disabled=true;showError('');try{
  if(!runId){const state=await api('/v1/swarm/runs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({task:text,engine:'hive'})});runId=state.id;newRunMode=false;localStorage.setItem('waypost-swarm-run',runId);resetFeed();await refreshRuns()}
  else await api('/v1/swarm/runs/'+runId+'/messages',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text})});
  $('message').value='';await poll();
}catch(err){showError(err.message)}finally{busy=false;$('send-button').disabled=false}}
async function control(action){if(!runId)return;try{await api('/v1/swarm/runs/'+runId+'/'+action,{method:'POST'});await poll()}catch(err){showError(err.message)}}
$('send-button').onclick=send;$('message').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send()}});
$('pause-button').onclick=()=>control('pause');$('resume-button').onclick=()=>control('resume');$('interrupt-button').onclick=()=>control('interrupt');
$('add-agent-btn').onclick=async()=>{
  if(!runId||lastAgentsDetail.length>=maxHiveAgents)return;
  const role=prompt('Роль нового агента (Enter — выбрать автоматически):','');
  if(role===null)return;
  try{
    const st=await api('/v1/swarm/runs/'+runId+'/agents',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({role:role.trim()||undefined})});
    renderAgentTabs(st.agents_detail||[],st.max_agents||5,st.engine||'');
    const added=(st.agents_detail||[]).slice(-1)[0];
    if(added)location.hash='#agent:'+added.name;
    await poll();
  }catch(err){showError(err.message)}
};
function startNew(){runId='';newRunMode=true;localStorage.removeItem('waypost-swarm-run');$('run-select').value='';resetFeed();$('run-status').innerHTML='<span class="status-dot"></span><span>Ready for a task</span>';currentStatus='';for(const id of ['pause-button','resume-button','interrupt-button','delete-button'])$(id).disabled=true;$('message').focus()}
$('new-button').onclick=startNew;
async function deleteRun(){if(!runId)return;const title=$('run-select').selectedOptions[0]?.text||'this task';
  if(!confirm('Delete "'+title+'"? The task, its history and its files will be removed.'))return;
  try{await api('/v1/swarm/runs/'+runId,{method:'DELETE'});startNew();await refreshRuns()}catch(err){showError(err.message)}}
$('delete-button').onclick=deleteRun;
// ⌘K is the New button: a new task, the running one goes on (it stays in
// the list). It used to stop the running task too — one keystroke, no
// undo, and not what the button it names does.
document.addEventListener('keydown',e=>{if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==='k'){e.preventDefault();startNew()}});
$('run-select').onchange=e=>{runId=e.target.value;newRunMode=!runId;if(runId)localStorage.setItem('waypost-swarm-run',runId);else localStorage.removeItem('waypost-swarm-run');resetFeed();poll()};
refreshRuns().then(poll).catch(err=>showError(err.message));setInterval(poll,1500);setInterval(()=>refreshRuns().catch(()=>{}),12000);
</script></body></html>"""
    return (page.replace("__THEME_CSS__", theme_css())
            .replace("__NAV_HEADER__", nav_header("swarm"))
            .replace("__FAVICON__", FAVICON)
            .replace("__GLYPH_URI__", _GLYPH_URI)
            .replace("__MARKDOWN_CSS__", MARKDOWN_CSS)
            .replace("__MARKDOWN_JS__", MARKDOWN_JS))


def render_dashboard_html(data: dict[str, Any]) -> str:
    """Renders 6-block operational Dashboard per Spec v5 Section 2.1."""
    summary = data.get("summary", {})
    quotas = data.get("quotas", [])
    latencies = data.get("latencies", {})
    escalations = data.get("escalations", {})
    top_models = data.get("top_models", [])
    recent_traces = data.get("recent_traces", [])
    coverage = data.get("outcome_coverage", 1.0)

    # Block 1: Status Bar
    total_reqs = summary.get("total_requests", 0)
    esc_rate = summary.get("escalation_rate_pct", 0.0)
    urgent_warning = data.get("urgent_warning", "All systems operational")

    coverage_alert = ""
    if coverage < 0.70:
        coverage_alert = f'<span class="badge badge-warn">outcome coverage low: {coverage * 100:.0f}%</span>'

    operational = "operational" in urgent_warning.lower()
    toolbar = f"""
<div class="page-toolbar" id="dashboard-toolbar">
  <div class="toolbar-group">
    {coverage_alert}
  </div>
  <div class="toolbar-group">
    <span class="tool-status"><span class="status-dot{'' if operational else ' warn'}"></span>{html.escape(urgent_warning)}</span>
    <span class="tool-note">Live · updates every 4 s</span>
  </div>
</div>"""

    # Block 2: Funnel
    funnel = summary.get("funnel", {})
    in_cnt = funnel.get("in", total_reqs)
    cache_cnt = funnel.get("cache", 0)
    local_cnt = funnel.get("local", 0)
    cloud_cnt = funnel.get("cloud", 0)
    esc_cnt = funnel.get("escalated", 0)
    fail_cnt = funnel.get("failed", 0)
    local_hit_rate = (local_cnt + cache_cnt) / max(1, in_cnt) * 100

    funnel_block = f"""
    <div class="card" style="display:flex;justify-content:space-between;align-items:center;padding:18px 24px;">
      <div style="font-size:14px;display:flex;flex-wrap:wrap;gap:12px;align-items:center;">
        <b>IN</b> <span class="mono">{in_cnt}</span>
        <span style="color:var(--text-muted)">→</span>
        <b>CACHE</b> <span class="mono">{cache_cnt}</span>
        <span style="color:var(--text-muted)">→</span>
        <b>LOCAL</b> <span class="mono">{local_cnt}</span>
        <span style="color:var(--text-muted)">→</span>
        <b>CLOUD</b> <span class="mono">{cloud_cnt}</span>
        <span style="color:var(--text-muted)">→</span>
        <b>ESCALATED</b> <span class="mono">{esc_cnt}</span>
        <span style="color:var(--text-muted)">→</span>
        <b>FAILED</b> <span class="mono">{fail_cnt}</span>
      </div>
      <div style="text-align:right;border-left:1px solid var(--border);padding-left:24px;">
        <div style="font-size:11px;text-transform:uppercase;color:var(--text-secondary);font-weight:600;">Local Hit Rate</div>
        <div style="font-size:24px;font-weight:800;">{local_hit_rate:.0f}%</div>
      </div>
    </div>
    """

    # Block 3: Quota rows
    quota_rows_html = []
    for q in quotas:
        name = q.get("provider", "—")
        pct = q.get("used_pct", 0)
        burn_rate = q.get("burn_rate", "0/min")
        binding = q.get("binding", "—")
        eta = q.get("exhaustion_eta", "100% capacity available")
        rem_summary = q.get("remaining_summary", "")
        used_summary = q.get("used_summary", "")
        is_warn = pct > 80 or q.get("is_blocked", False)

        if pct > 0:
            bar_fill = max(1, min(10, int(pct / 10)))
            bar_str = "█" * bar_fill + "░" * (10 - bar_fill)
            usage_html = f'<span class="mono" style="font-weight:600">{bar_str} {pct:.0f}%</span> <span class="mono" style="color:var(--text-secondary);font-size:11px">({html.escape(used_summary)})</span>'
        else:
            usage_html = f'<span class="badge badge-success">100% free</span> <span class="mono" style="color:var(--text-secondary);font-size:11px">({html.escape(rem_summary)})</span>'

        quota_rows_html.append(
            f"""
        <tr>
          <td style="font-weight:600">{html.escape(name)}</td>
          <td>{usage_html}</td>
          <td class="mono">{html.escape(burn_rate)}</td>
          <td><span class="badge badge-neutral">{html.escape(binding)}</span></td>
          <td style="color:{'var(--amber)' if is_warn else 'var(--text-secondary)'};font-weight:{'600' if is_warn else 'normal'}">
            → {html.escape(eta)}
          </td>
        </tr>
        """
        )
    quota_table = f"""
    <details class="accordion-card">
      <summary>
        <span>Binding Provider Quotas ({len(quotas)})</span>
        <span class="accordion-arrow">▼</span>
      </summary>
      <div class="accordion-content">
        <table class="data-table" style="margin-top:8px;">
          <thead>
            <tr>
              <th>Provider</th><th>Usage</th><th>Burn Rate</th><th>Binding Limit</th><th>Exhaustion Forecast</th>
            </tr>
          </thead>
          <tbody>
            {''.join(quota_rows_html) if quota_rows_html else '<tr><td colspan="5" style="color:var(--text-muted)">No active quotas configured.</td></tr>'}
          </tbody>
        </table>
      </div>
    </details>
    """

    # Block 4: Latency & Escalations
    loc_p50 = latencies.get("local_p50", 0)
    loc_p95 = latencies.get("local_p95", 0)
    cld_p50 = latencies.get("cloud_p50", 0)
    cld_p95 = latencies.get("cloud_p95", 0)
    loc_n = latencies.get("local_n", 0)
    cld_n = latencies.get("cloud_n", 0)

    def _lat(ms: float, n: int) -> str:
        """A local answer runs into tens of seconds — printing that as a
        five-digit ms number hides the scale. And zero samples is "no
        data", not "instant"."""
        if not n:
            return "no data"
        return f"{ms / 1000:.1f}s" if ms >= 1000 else f"{int(ms)}ms"

    esc_reasons_html = []
    for r_name, r_cnt in escalations.items():
        esc_reasons_html.append(
            f"""
        <div style="display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid var(--border-light)">
          <span>{html.escape(r_name)}</span>
          <span class="mono" style="font-weight:600">{r_cnt}</span>
        </div>
        """
        )

    lat_esc_block = f"""
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-bottom:20px;">
      <div class="card">
        <div class="section-title">Latency (P50 / P95)</div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:10px;">
          <div style="background:var(--bg-subtle);padding:12px;border-radius:var(--radius-sm);">
            <div style="font-size:11px;color:var(--text-secondary)">Local P50 / P95</div>
            <div class="mono" style="font-size:16px;font-weight:700">{_lat(loc_p50, loc_n)} / {_lat(loc_p95, loc_n)}</div>
            <div style="font-size:10px;color:var(--text-muted)">{loc_n} samples · 24h</div>
          </div>
          <div style="background:var(--bg-subtle);padding:12px;border-radius:var(--radius-sm);">
            <div style="font-size:11px;color:var(--text-secondary)">Cloud P50 / P95</div>
            <div class="mono" style="font-size:16px;font-weight:700">{_lat(cld_p50, cld_n)} / {_lat(cld_p95, cld_n)}</div>
            <div style="font-size:10px;color:var(--text-muted)">{cld_n} samples · 24h</div>
          </div>
        </div>
      </div>
      <div class="card">
        <div class="section-title">Escalation Reasons</div>
        <div style="margin-top:8px;">
          {''.join(esc_reasons_html) if esc_reasons_html else '<div style="color:var(--text-muted)">No escalations recorded.</div>'}
        </div>
      </div>
    </div>
    """

    # Block 5: Top-5 Models Table
    model_rows_html = []
    for m in top_models[:5]:
        m_name = m.get("model", "—")
        backend = m.get("backend", "cloud")
        thk = "yes" if m.get("thinking_supported") else "no"
        primary = m.get("primary_calls", 0)
        esc = m.get("escalation_calls", 0)
        success = m.get("success_rate_pct", 100.0)
        p50 = m.get("p50_ms", 0)
        p95 = m.get("p95_ms", 0)
        tokens = m.get("total_tokens", 0)

        model_rows_html.append(
            f"""
        <tr>
          <td style="font-weight:600">{html.escape(m_name)}</td>
          <td><span class="badge badge-neutral">{html.escape(backend)}</span></td>
          <td>{thk}</td>
          <td class="mono">{primary}</td>
          <td class="mono">{esc}</td>
          <td class="mono">{success:.0f}%</td>
          <td class="mono">{p50}ms</td>
          <td class="mono">{p95}ms</td>
          <td class="mono">{tokens:,}</td>
        </tr>
        """
        )

    models_block = f"""
    <div class="card">
      <div style="margin-bottom:12px;">
        <div class="section-title" style="margin:0">Active Models (Top 5)</div>
      </div>
      <table class="data-table">
        <thead>
          <tr>
            <th>Model</th><th>Backend</th><th>Thinking</th><th>Primary</th><th>Escalated</th><th>Success</th><th>P50</th><th>P95</th><th>Tokens</th>
          </tr>
        </thead>
        <tbody>
          {''.join(model_rows_html) if model_rows_html else '<tr><td colspan="9" style="color:var(--text-muted)">No model execution data.</td></tr>'}
        </tbody>
      </table>
    </div>
    """

    # Block 6: Live Trace (15 rows)
    trace_rows_html = []
    for t in recent_traces[:15]:
        ts_str = t.get("time_str", "")
        req_id = t.get("request_id", "")
        path_str = t.get("path_summary", "cache miss → local → accepted")
        duration = t.get("duration_s", 0.0)
        is_explore = t.get("is_exploration", False)

        trace_rows_html.append(
            f"""
        <div style="display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px solid var(--border-light);font-size:12px;">
          <div style="display:flex;gap:12px;align-items:center;">
            <span class="mono" style="color:var(--text-muted)">{ts_str}</span>
            <span class="mono" style="font-weight:600">{req_id}</span>
            <span>{html.escape(path_str)}</span>
            {'<span class="badge badge-info">explore</span>' if is_explore else ''}
          </div>
          <div class="mono">{duration:.2f}s</div>
        </div>
        """
        )

    traces_block = f"""
    <div class="card">
      <div class="section-title">Live Traces (Last 15)</div>
      <div style="margin-top:6px;">
        {''.join(trace_rows_html) if trace_rows_html else '<div style="color:var(--text-muted)">No recent traces.</div>'}
      </div>
    </div>
    """

    # The four numbers worth a glance; everything above goes under
    # "More details". A page of a dozen equal blocks answered nothing at
    # a glance.
    spend = data.get("spend_today") or {}
    usd = float(spend.get("usd") or 0.0)
    unpriced = int(spend.get("unpriced_requests") or 0)
    spend_note = (f"{spend.get('paid_requests', 0)} paid answers"
                  + (f" · {unpriced} without a price" if unpriced else ""))
    hero_cells = [
        ("Requests", f"{total_reqs:,}", "last 24 hours", ""),
        ("Spent today", f"${usd:.2f}" + ("+" if unpriced else ""), spend_note,
         "warn" if usd >= 1 else ""),
        ("Typical answer time", _lat(cld_p50, cld_n), "half of cloud answers are faster", ""),
        ("Retried on a stronger model", f"{esc_rate:.0f}%", "the first answer failed its check",
         "warn" if esc_rate >= 25 else ""),
    ]
    hero = '<div class="dash-hero">' + "".join(
        f'<div class="dash-num{" " + tone if tone else ""}"><div class="dash-label">{html.escape(label)}</div>'
        f'<div class="dash-value">{html.escape(value)}</div><div class="dash-note">{html.escape(note)}</div></div>'
        for label, value, note, tone in hero_cells) + "</div>"

    simple_rows = "".join(
        f"""<tr><td>{html.escape(m.get("model", "—"))}</td>
          <td class="mono">{m.get("primary_calls", 0):,}</td>
          <td class="mono{' dash-warn' if m.get('primary_calls') and m.get('success_rate_pct', 100) < 90 else ''}">{m.get("success_rate_pct", 100.0):.0f}%</td>
          <td class="mono">{_lat(m.get("p50_ms", 0), 1 if m.get("p50_ms") else 0)}</td></tr>"""
        for m in top_models[:5])
    simple_models = f"""
    <div class="card">
      <div class="section-title" style="margin:0 0 10px">Busiest models · 24 h</div>
      <table class="data-table">
        <thead><tr><th>Model</th><th>Requests</th><th>Answered well</th><th>Typical time</th></tr></thead>
        <tbody>{simple_rows or '<tr><td colspan="4" style="color:var(--text-muted)">No answers yet.</td></tr>'}</tbody>
      </table>
    </div>"""

    details_block = f"""
    <details class="accordion-card">
      <summary>
        <span>More details: request flow, latency, retry reasons, all model columns, recent requests</span>
        <span class="accordion-arrow">▼</span>
      </summary>
      <div class="accordion-content">
        {funnel_block}
        {lat_esc_block}
        {models_block}
        {traces_block}
      </div>
    </details>"""

    return f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Waypost — Dashboard</title>
<link rel=icon href="{FAVICON}">
<style>{theme_css()}
.dash-hero {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; margin-bottom: 20px; }}
.dash-num {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius-md); padding: 18px 20px; }}
.dash-label {{ font-size: 12px; color: var(--text-secondary); }}
.dash-value {{ font-size: 34px; font-weight: 700; line-height: 1.15; margin: 6px 0 4px; font-variant-numeric: tabular-nums; letter-spacing: -0.01em; }}
.dash-note {{ font-size: 11px; color: var(--text-muted); }}
.dash-num.warn .dash-value, .dash-warn {{ color: var(--amber); }}
@media (max-width: 900px) {{ .dash-hero {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
</style>
</head>
<body>
{nav_header('dashboard')}
{toolbar}
<div class="page-container" id="dashboard-container">
  {hero}
  {simple_models}
  {details_block}
  {quota_table}
</div>
<script>
(function() {{
  let isPolling = false;
  async function refreshDashboard() {{
    if (document.hidden || isPolling) return;
    isPolling = true;
    try {{
      const res = await fetch(window.location.href, {{
        headers: {{ 'X-Requested-With': 'WaypostLivePoll' }}
      }});
      if (!res.ok) return;
      const htmlText = await res.text();
      const parser = new DOMParser();
      const doc = parser.parseFromString(htmlText, 'text/html');
      const newContainer = doc.getElementById('dashboard-container');
      const currentContainer = document.getElementById('dashboard-container');
      if (newContainer && currentContainer) {{
        // Preserve accordion open state
        const openSet = new Set();
        currentContainer.querySelectorAll('details[open]').forEach(d => {{
          const sumText = d.querySelector('summary') ? d.querySelector('summary').textContent.trim() : '';
          if (sumText) openSet.add(sumText);
        }});
        newContainer.querySelectorAll('details').forEach(d => {{
          const sumText = d.querySelector('summary') ? d.querySelector('summary').textContent.trim() : '';
          if (sumText && openSet.has(sumText)) {{
            d.open = true;
          }}
        }});
        currentContainer.innerHTML = newContainer.innerHTML;
      }}
      const newBar = doc.getElementById('dashboard-toolbar');
      const bar = document.getElementById('dashboard-toolbar');
      if (newBar && bar) bar.innerHTML = newBar.innerHTML;
    }} catch (e) {{
      // Ignore background fetch errors
    }} finally {{
      isPolling = false;
    }}
  }}
  // Auto-poll every 4 seconds
  setInterval(refreshDashboard, 4000);
}})();
</script>
</body></html>"""


def render_setup_html(data: dict[str, Any]) -> str:
    """Renders comprehensive Setup tab per Spec v5 Section 2.2."""
    subsystems = data.get("subsystems", [])
    engines = data.get("engines", [])
    keys_health = data.get("keys_health", [])
    data_health = data.get("data_health", {})
    beta_metric = data.get("beta_metric", {})
    pricing = data.get("pricing", {})
    pricing_coverage = float(pricing.get("usage_coverage_pct", 0.0) or 0.0)

    # Subsystems table
    sub_rows = []
    for s in subsystems:
        st = s.get("status", "off")
        eff = s.get("effect", "—")
        badge = (
            "badge-pass"
            if st == "on"
            else ("badge-warn" if "0" in st else "badge-neutral")
        )
        sub_rows.append(
            f"""
        <tr>
          <td style="font-weight:600">{html.escape(s.get('name', ''))}</td>
          <td><span class="badge {badge}">{html.escape(st)}</span></td>
          <td style="color:var(--text-secondary)">{html.escape(eff)}</td>
        </tr>
        """
        )

    # Local engines & memory
    engine_cards = []
    for e in engines:
        used, cap = e.get("mem_used_gb"), e.get("mem_limit_gb")
        # Physical footprint, not RSS — see waypost/sysmem.py. Still
        # "not reported" when nothing could be measured: an engine nobody
        # measured must not be dressed up as a zero.
        if used is None:
            mem = "Memory: not reported"
        elif cap:
            mem = f"Memory: {used:.1f} GB of {cap:.0f} GB RAM"
        else:
            mem = f"Memory: {used:.1f} GB"
        engine_cards.append(
            f"""
        <div style="background:var(--bg-subtle);padding:14px;border-radius:var(--radius-sm)">
          <div style="font-weight:700;margin-bottom:4px">{html.escape(e.get('name', ''))}</div>
          <div style="font-size:12px;color:var(--text-secondary);margin-bottom:2px">Model: <b>{html.escape(e.get('model', ''))}</b></div>
          <div class="mono" style="font-size:12px">{html.escape(mem)}</div>
          <div style="font-size:11px;color:var(--text-muted);margin-top:4px">Status: {html.escape(e.get('warmup_status', 'ready'))}</div>
        </div>
        """
        )

    # Data health
    cov = data_health.get("outcome_coverage", 1.0)
    attempts_cnt = data_health.get("attempt_log_count", 0)
    exp_rate = data_health.get("exploration_rate_pct", 10.0)

    # Beta
    p_best = beta_metric.get("p_best", 0.85)
    beta = beta_metric.get("beta", 0.05)
    ceil_beta = 1.0 - beta
    ensemble_verdict = beta_metric.get(
        "verdict", "Single best model sufficient; ensemble deferred."
    )

    subs_on = sum(1 for s in subsystems if s.get("status") == "on")
    keys_ok = sum(1 for k in keys_health if k.get("key_badge", "badge-pass") == "badge-pass")
    all_ok = subs_on == len(subsystems) and keys_ok == len(keys_health)
    toolbar = f"""
<div class="page-toolbar" id="setup-toolbar">
  <div class="toolbar-group">
    <span class="tool-pill">Subsystems on <b>{subs_on} / {len(subsystems)}</b></span>
    <span class="tool-pill">Local engines <b>{len(engines)}</b></span>
    <span class="tool-pill">Healthy keys <b>{keys_ok} / {len(keys_health)}</b></span>
  </div>
  <div class="toolbar-group">
    <span class="tool-status"><span class="status-dot{'' if all_ok else ' warn'}"></span>{'Everything configured' if all_ok else 'Needs attention'}</span>
    <span class="tool-note">Live · updates every 5 s</span>
  </div>
</div>"""

    return f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Waypost — Setup</title>
<link rel=icon href="{FAVICON}">
<style>{theme_css()}</style>
</head>
<body>
{nav_header('setup')}
{toolbar}
<div class="page-container" id="setup-container">

  <!-- Section 1: Subsystems -->
  <div class="card">
    <div class="section-title">Router Subsystems & Effects</div>
    <table class="data-table">
      <thead><tr><th>Subsystem</th><th>Status</th><th>Effect / Diagnostics</th></tr></thead>
      <tbody>{''.join(sub_rows)}</tbody>
    </table>
  </div>

  <!-- Section 2: Local Engines & Memory -->
  <div class="card">
    <div class="section-title">Local Engines</div>
    <div style="display:grid;grid-template-columns:repeat(auto-fit, minmax(280px, 1fr));gap:16px;margin-top:10px;">
      {''.join(engine_cards)}
    </div>
  </div>

  <!-- Section 3: Keys & Providers -->
  <div class="card">
    <div class="section-title">Keys & Provider Health</div>
    <table class="data-table">
      <thead><tr><th>Provider</th><th>Base URL</th><th>Key Status</th><th>Active Models</th></tr></thead>
      <tbody>
        {''.join(f'<tr><td style="font-weight:600">{html.escape(k.get("provider", ""))}</td><td class="mono">{html.escape(k.get("base_url", ""))}</td><td><span class="badge {k.get("key_badge", "badge-pass")}">{html.escape(k.get("key_status", "valid"))}</span></td><td class="mono">{k.get("model_count", 0)}</td></tr>' for k in keys_health)}
      </tbody>
    </table>
  </div>

  <!-- Section 4: Data Health & Beta Measurement -->
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-bottom:20px;">
    <div class="card">
      <div class="section-title">Data Health & Exploration</div>
      <div style="display:flex;flex-direction:column;gap:8px;margin-top:8px;">
        <div style="display:flex;justify-content:space-between"><span>Outcome Coverage:</span><b class="mono">{cov * 100:.1f}%</b></div>
        <div style="display:flex;justify-content:space-between"><span>Attempt Log Rows:</span><b class="mono">{attempts_cnt:,}</b></div>
        <div style="display:flex;justify-content:space-between"><span>Exploration Target Rate:</span><b class="mono">{exp_rate:.1f}%</b></div>
      </div>
    </div>
    <div class="card">
      <div class="section-title">Beta Measurement & Ensemble Assessment</div>
      <div style="display:flex;flex-direction:column;gap:8px;margin-top:8px;">
        <div style="display:flex;justify-content:space-between"><span>P_best:</span><b class="mono">{p_best:.3f}</b></div>
        <div style="display:flex;justify-content:space-between"><span>Beta (Error Overlap):</span><b class="mono">{beta:.3f}</b></div>
        <div style="display:flex;justify-content:space-between"><span>Ensemble Ceiling (1 - Beta):</span><b class="mono">{ceil_beta:.3f}</b></div>
        <div style="font-size:12px;color:var(--text-secondary);margin-top:4px;border-top:1px solid var(--border-light);padding-top:6px;">
          Verdict: <b>{html.escape(ensemble_verdict)}</b>
        </div>
      </div>
    </div>
  </div>

  <!-- Section 5: Pricing & Savings -->
  <div class="card">
    <div class="section-title">Pricing & Financial Savings</div>
    <div style="display:flex;justify-content:space-around;padding:12px 0;">
      <div style="text-align:center">
        <div style="font-size:11px;color:var(--text-secondary);text-transform:uppercase">Estimated Saved USD</div>
        <div style="font-size:24px;font-weight:800;color:var(--green)">${pricing.get('saved_usd', 0.0):.2f}</div>
      </div>
      <div style="text-align:center">
        <div style="font-size:11px;color:var(--text-secondary);text-transform:uppercase">Total Routed Tokens</div>
        <div style="font-size:24px;font-weight:800">{pricing.get('total_tokens', 0):,}</div>
      </div>
    </div>
    <div style="text-align:center;font-size:12px;color:var(--text-secondary);border-top:1px solid var(--border-light);padding-top:10px;">
      Exact token usage coverage: <b>{pricing_coverage:.1f}%</b>
      ({pricing.get('measured_requests', 0):,}/{pricing.get('total_requests', 0):,} requests)
      · baseline: <b>{html.escape(str(pricing.get('baseline', 'Waypost commercial baseline v1')))}</b>
    </div>
  </div>

</div>
<script>
(function() {{
  let isPolling = false;
  async function refreshSetup() {{
    if (document.hidden || isPolling) return;
    isPolling = true;
    try {{
      const res = await fetch(window.location.href, {{
        headers: {{ 'X-Requested-With': 'WaypostLivePoll' }}
      }});
      if (!res.ok) return;
      const htmlText = await res.text();
      const parser = new DOMParser();
      const doc = parser.parseFromString(htmlText, 'text/html');
      const newContainer = doc.getElementById('setup-container');
      const currentContainer = document.getElementById('setup-container');
      if (newContainer && currentContainer) {{
        currentContainer.innerHTML = newContainer.innerHTML;
      }}
      const newBar = doc.getElementById('setup-toolbar');
      const bar = document.getElementById('setup-toolbar');
      if (newBar && bar) bar.innerHTML = newBar.innerHTML;
    }} catch (e) {{
      // Ignore background fetch errors
    }} finally {{
      isPolling = false;
    }}
  }}
  // Auto-poll every 5 seconds
  setInterval(refreshSetup, 5000);
}})();
</script>
</body></html>"""


def render_providers_html(data: dict[str, Any]) -> str:
    """Renders an ultra-minimalist Providers & Keys interface."""
    providers = data.get("providers", [])
    summary = data.get("summary", {})
    total_provs = summary.get("total_providers", len(providers))
    configured_keys = summary.get("configured_keys", 0)

    rows = []
    for p in providers:
        p_id = html.escape(p.get("id", ""))
        name = html.escape(p.get("name", ""))
        env_var = html.escape(p.get("env_var", ""))
        doc_url = html.escape(p.get("doc_url", ""))
        has_key = p.get("has_key", False)
        masked = html.escape(p.get("masked_key", ""))
        is_paused = bool(p.get("paused"))
        dot_cls = " paused" if is_paused else ("" if has_key else " idle")

        remove_style = "" if has_key else "display:none;"

        link_html = (
            f"""<a href="{doc_url}" target="_blank" rel="noopener noreferrer" class="provider-link-arrow" title="Get API key for {name} &rarr;" style="color:var(--text-muted);display:inline-flex;align-items:center;text-decoration:none;transition:all 0.15s ease;padding:2px;"><svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M7 17l9.2-9.2M17 17V7H7"/></svg></a>"""
            if doc_url
            else ""
        )

        rows.append(
            f"""
      <div class="prov-row{' is-paused' if is_paused else ''}" id="row-{p_id}" data-has-key="{'1' if has_key else '0'}" style="display:flex;align-items:center;justify-content:space-between;padding:12px 24px;border-bottom:1px solid var(--border-light);gap:20px;">
        <div style="display:flex;align-items:center;gap:10px;width:190px;min-width:190px;flex-shrink:0;">
          <span class="status-dot{dot_cls}" id="dot-{p_id}"></span>
          <span class="prov-name" style="font-size:14px;font-weight:600;color:var(--text);white-space:nowrap;">{name}</span>
          {link_html}
          <span class="paused-tag" id="tag-{p_id}">Paused</span>
        </div>

        <div style="display:flex;align-items:center;gap:10px;flex:1;">
          <input type="password" id="input-{p_id}" class="field mono" placeholder="{masked or 'Paste ' + env_var + '...'}" autocomplete="off" onkeydown="if(event.key==='Enter') saveKey('{p_id}', '{env_var}')" />
          <button type="button" class="btn" onclick="saveKey('{p_id}', '{env_var}')">Save</button>
          <button type="button" class="btn subtle" id="remove-{p_id}" style="{remove_style}" onclick="removeKey('{p_id}', '{env_var}', '{name}')">Remove</button>
          <button type="button" class="btn subtle pause-btn" id="pause-{p_id}" aria-pressed="{'true' if is_paused else 'false'}" title="{'Resume: let its models take traffic again' if is_paused else 'Pause: keep the key, send no traffic'}" onclick="togglePause('{p_id}', '{name}')">{'Resume' if is_paused else 'Pause'}</button>
        </div>
      </div>
"""
        )

    rows_html = "\n".join(rows)

    return f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Waypost — Providers</title>
<link rel=icon href="{FAVICON}">
<style>
{theme_css()}
.prov-row:last-child {{
  border-bottom: none !important;
}}
.paused-tag {{
  display: none;
  font-size: 11px;
  font-weight: 600;
  color: var(--amber);
  background: var(--amber-bg);
  border-radius: 6px;
  padding: 1px 7px;
}}
.prov-row.is-paused .paused-tag {{ display: inline-block; }}
.prov-row.is-paused .prov-name {{ color: var(--text-secondary) !important; }}
.pause-btn {{ min-width: 72px; }}
.provider-link-arrow:hover {{
  color: var(--brand) !important;
  transform: translate(1px, -1px);
}}
</style>
</head>
<body>
{nav_header('providers')}
<div class="page-toolbar">
  <div class="toolbar-group">
    <span class="tool-pill"><span class="status-dot{'' if configured_keys else ' idle'}"></span>Connected <b>{configured_keys} / {total_provs}</b></span>
  </div>
  <div class="toolbar-group">
    <span class="tool-note">Keys are stored in .env and the macOS Keychain</span>
  </div>
</div>
<div class="page-container" id="providers-container">

  <div class="card" style="padding:0;overflow:hidden;">
    <div class="section-title" style="padding:16px 24px 0;margin-bottom:4px;">Providers & API Keys</div>
    <div>
      {rows_html}
    </div>
  </div>

</div>

<div id="toast" style="position:fixed;bottom:24px;right:24px;background:var(--card);border:1px solid var(--border);box-shadow:0 8px 24px rgba(0,0,0,0.15);border-radius:var(--radius-md);padding:12px 18px;font-size:13px;font-weight:500;color:var(--text);transform:translateY(100px);opacity:0;transition:all 0.25s cubic-bezier(0.16, 1, 0.3, 1);z-index:1000;"></div>

<script>
function showToast(msg, isErr) {{
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.style.borderColor = isErr ? 'var(--red)' : 'var(--accent)';
  t.style.transform = 'translateY(0)';
  t.style.opacity = '1';
  setTimeout(() => {{
    t.style.transform = 'translateY(100px)';
    t.style.opacity = '0';
  }}, 3500);
}}

async function saveKey(pId, envVar) {{
  const inp = document.getElementById('input-' + pId);
  const val = inp ? inp.value.trim() : '';
  // The field is cleared after every save, so an empty one is the normal
  // resting state — it must never be read as "delete this key".
  if (!val) {{
    showToast('Nothing to save — paste a key first', true);
    return;
  }}
  try {{
    const res = await fetch('/v1/providers/keys', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ env_var: envVar, api_key: val, provider: pId }})
    }});
    const d = await res.json();
    if (res.ok) {{
      showToast(d.message || 'Key saved successfully');
      inp.value = '';
      if (d.masked_key) inp.placeholder = d.masked_key;
      const dotEl = document.getElementById('dot-' + pId);
      if (dotEl) dotEl.classList.remove('idle');
      document.getElementById('row-' + pId).dataset.hasKey = '1';
      const rmEl = document.getElementById('remove-' + pId);
      if (rmEl) rmEl.style.display = '';
    }} else {{
      showToast(d.detail || 'Failed to update key', true);
    }}
  }} catch (err) {{
    showToast('Error: ' + err.message, true);
  }}
}}

async function togglePause(pId, name) {{
  const row = document.getElementById('row-' + pId);
  const btn = document.getElementById('pause-' + pId);
  const want = !row.classList.contains('is-paused');
  btn.disabled = true;
  try {{
    const res = await fetch('/v1/providers/pause', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ provider: pId, paused: want }})
    }});
    const d = await res.json();
    if (!res.ok) {{ showToast(d.detail || 'Failed to change pause', true); return; }}
    row.classList.toggle('is-paused', d.paused);
    btn.textContent = d.paused ? 'Resume' : 'Pause';
    btn.setAttribute('aria-pressed', d.paused ? 'true' : 'false');
    btn.title = d.paused ? 'Resume: let its models take traffic again' : 'Pause: keep the key, send no traffic';
    const dotEl = document.getElementById('dot-' + pId);
    if (dotEl) {{
      dotEl.classList.toggle('paused', d.paused);
      dotEl.classList.toggle('idle', !d.paused && row.dataset.hasKey !== '1');
    }}
    showToast(d.paused ? name + ' paused — its models take no traffic'
                       : name + ' resumed — ' + d.usable_count + ' models usable');
  }} catch (err) {{
    showToast('Error: ' + err.message, true);
  }} finally {{
    btn.disabled = false;
  }}
}}

async function removeKey(pId, envVar, name) {{
  // Deleting a key wipes it from .env, the Keychain and the running
  // process at once. It is not recoverable from here — ask first.
  if (!confirm('Remove the ' + name + ' key (' + envVar + ')? '
      + 'It will be deleted from .env and the macOS Keychain, '
      + 'and you will have to paste it again to restore it.')) return;
  try {{
    const res = await fetch('/v1/providers/keys', {{
      method: 'DELETE',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ env_var: envVar }})
    }});
    const d = await res.json();
    if (res.ok) {{
      showToast(d.message || 'Key removed');
      const inp = document.getElementById('input-' + pId);
      if (inp) {{ inp.value = ''; inp.placeholder = 'Paste ' + envVar + '...'; }}
      const dotEl = document.getElementById('dot-' + pId);
      const rowEl = document.getElementById('row-' + pId);
      rowEl.dataset.hasKey = '0';
      if (dotEl && !rowEl.classList.contains('is-paused')) dotEl.classList.add('idle');
      const rmEl = document.getElementById('remove-' + pId);
      if (rmEl) rmEl.style.display = 'none';
    }} else {{
      showToast(d.detail || 'Failed to remove key', true);
    }}
  }} catch (err) {{
    showToast('Error: ' + err.message, true);
  }}
}}
</script>
</body></html>"""


def render_chat_html() -> str:
    """Renders the Anthropic Claude / Waypost-styled interactive web chat interface."""
    tmpl = r"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Waypost — Chat</title>
<link rel=icon href="__FAVICON__">
<style>
__THEME_CSS__

html, body {
  height: 100%;
  overflow: hidden;
}
.chat-app {
  display: flex;
  flex-direction: column;
  height: 100vh;
  background: var(--bg);
  position: relative;
}
/* Message stream */
.chat-messages {
  flex: 1;
  overflow-y: auto;
  padding: 24px 20px;
  scroll-behavior: smooth;
}
.messages-inner {
  max-width: 820px;
  margin: 0 auto;
  display: flex;
  flex-direction: column;
  gap: 24px;
}

/* Empty state: the router's state, not a hero */
.overview { padding: 28px 0 40px; margin: auto 0; }
.overview h2 { font-size: 15px; font-weight: 600; margin-bottom: 4px; }
.overview .lead { color: var(--text-secondary); font-size: 12.5px; margin-bottom: 18px; }
.ov-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; }
.ov-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 12px 14px;
  min-height: 92px;
}
.ov-label { font-size: 11px; font-weight: 600; color: var(--text-muted); margin-bottom: 6px; }
.ov-value { font-size: 20px; font-weight: 600; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }
.ov-sub { font-size: 11.5px; color: var(--text-secondary); margin-top: 3px; line-height: 1.45; }
.ov-bars { display: flex; flex-direction: column; gap: 6px; margin-top: 2px; }
.ov-bar { display: grid; grid-template-columns: 70px 1fr 54px; align-items: center; gap: 8px; font-size: 11.5px; }
.ov-bar .track { display: block; height: 5px; background: var(--bg-subtle); border-radius: 3px; overflow: hidden; }
.ov-bar .fill { display: block; height: 100%; background: var(--text-muted); border-radius: 3px; }
.ov-bar .fill.warn { background: var(--amber); }
.ov-bar .fill.bad { background: var(--red); }
.ov-bar .n { text-align: right; color: var(--text-muted); font-variant-numeric: tabular-nums; }
.ov-wide { grid-column: span 2; }
@media (max-width: 640px) { .ov-wide { grid-column: auto; } }

/* Message items */
.message-row {
  display: flex;
  gap: 14px;
  width: 100%;
}
.message-row.user {
  justify-content: flex-end;
}
.message-bubble {
  max-width: 85%;
  font-size: 14px;
  line-height: 1.6;
}
.message-row.user .message-bubble {
  background: var(--card);
  border: 1px solid var(--border);
  padding: 12px 18px;
  border-radius: 16px 16px 4px 16px;
  box-shadow: 0 1px 2px rgba(0,0,0,0.04);
  color: var(--text);
  white-space: pre-wrap;
  font-weight: 450;
}
.message-row.assistant {
  justify-content: flex-start;
  align-items: flex-start;
}
.assistant-avatar {
  /* The first line of the reply is 14px * 1.6 = 22.4px tall. A 22px mark
     with no top offset puts its centre on that line's centre; the old
     32px box sat ~7px below the text it belongs to. No background or
     border: the mark is a bare outline that inherits this colour. */
  width: 22px;
  height: 22px;
  color: var(--text);
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.message-row.assistant .message-bubble {
  flex: 1;
  color: var(--text);
}
/* Route strip: how this answer was routed */
.route {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px 10px;
  margin-top: 10px;
  font-size: 11.5px;
  color: var(--text-secondary);
  font-variant-numeric: tabular-nums;
}
.route .who { color: var(--text); font-weight: 500; display: inline-flex; align-items: center; gap: 6px; }
.route .who .prov { color: var(--text-muted); font-weight: 400; }
.route .sep { color: var(--border); }
.tag {
  display: inline-block;
  padding: 0 6px;
  border-radius: 4px;
  font-size: 10.5px;
  font-weight: 600;
  line-height: 17px;
}
.tag.free, .tag.local, .tag.coupon, .tag.subscription { background: var(--bg-subtle); color: var(--text-secondary); }
/* Real money is the one billing worth colour. */
.tag.paid { background: var(--amber-bg); color: var(--amber); }
.tag.warn { background: var(--amber-bg); color: var(--amber); }
.tag.muted { background: var(--bg-subtle); color: var(--text-secondary); }
.route-toggle {
  background: none;
  border: none;
  color: var(--accent);
  cursor: pointer;
  font-size: 11.5px;
  padding: 0;
}
.route-toggle:hover { text-decoration: underline; }
.rate { display: inline-flex; gap: 2px; margin-left: auto; }
.rate-btn {
  background: none;
  border: 1px solid transparent;
  border-radius: 4px;
  cursor: pointer;
  font-size: 12px;
  line-height: 18px;
  padding: 0 4px;
  opacity: .55;
  filter: grayscale(1);
}
.rate-btn:hover:not(:disabled) { opacity: 1; filter: none; border-color: var(--border); }
.rate-btn:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; opacity: 1; }
.rate-btn.chosen { opacity: 1; filter: none; border-color: var(--border); background: var(--bg-subtle); }
.rate-btn:disabled:not(.chosen) { opacity: .25; cursor: default; }
.ladder {
  margin-top: 8px;
  border: 1px solid var(--border-light);
  border-radius: var(--radius-sm);
  background: var(--card);
  font-size: 11.5px;
  overflow: hidden;
}
.ladder-row {
  display: grid;
  grid-template-columns: 18px minmax(0, 1fr) auto 52px;
  gap: 8px;
  padding: 5px 10px;
  border-top: 1px solid var(--border-light);
  align-items: center;
}
.ladder-row:first-child { border-top: none; }
.ladder-row .k { font-family: var(--font-mono); font-size: 11px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ladder-row .why { color: var(--text-secondary); }
.ladder-row .ms { text-align: right; color: var(--text-muted); }
.ladder-row .mark.ok { color: var(--text-muted); }
.ladder-row .mark.no { color: var(--red); }
.search-row { grid-template-columns: 18px minmax(0, 1fr) auto 52px; }
.search-row .q { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.search-row .tool { color: var(--text-muted); font-family: var(--font-mono); font-size: 10.5px; margin-right: 6px; }
.search-src { grid-column: 2 / -1; display: flex; flex-wrap: wrap; gap: 4px 10px; font-size: 11px; }
.search-src a { color: var(--accent); text-decoration: none; }
.search-src a:hover { text-decoration: underline; }
.search-live { display: flex; flex-direction: column; gap: 4px; font-size: 12.5px; color: var(--text-secondary); margin-bottom: 6px; }
.search-live .row { display: flex; gap: 6px; align-items: baseline; min-width: 0; }
.search-live .row .q { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.search-live .row .n { color: var(--text-muted); white-space: nowrap; }
.search-live .row.fail { color: var(--red); }

/* Markdown */
__MARKDOWN_CSS__

/* Thinking accordion */
/* Reasoning is quieter than the answer: muted, smaller, set off by a rule. */
.thinking-box {
  margin-bottom: 14px;
}
.thinking-box summary {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  font-weight: 500;
  color: var(--text-muted);
  cursor: pointer;
  user-select: none;
  list-style: none;
}
.thinking-box summary::-webkit-details-marker { display: none; }
.thinking-box summary::before {
  content: "›";
  display: inline-block;
  transition: transform 0.15s ease;
}
.thinking-box[open] summary::before { transform: rotate(90deg); }
.thinking-box summary:hover { color: var(--text-secondary); }
.thinking-content {
  margin-top: 8px;
  padding: 2px 0 2px 12px;
  border-left: 2px solid var(--border);
  white-space: pre-wrap;
  font-size: 13px;
  line-height: 1.55;
  color: var(--text-muted);
  max-height: 260px;
  overflow-y: auto;
}

/* Attachments & input bar */
.chat-bottom {
  padding: 12px 20px 24px;
  background: var(--bg);
  position: relative;
}
.attachments-tray {
  max-width: 820px;
  margin: 0 auto 10px;
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  padding: 0 4px;
}
.attachment-chip {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 4px 10px;
  font-size: 12px;
  color: var(--text);
  box-shadow: var(--shadow-sm);
  max-width: 260px;
}
.att-ext-tag {
  font-family: var(--font-mono);
  font-size: 9.5px;
  font-weight: 700;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  color: var(--text-secondary);
  padding: 1px 4px;
  border-radius: 3px;
  letter-spacing: 0.02em;
  line-height: 1.2;
  flex-shrink: 0;
}
.attachment-chip .att-img-thumb {
  width: 22px;
  height: 22px;
  border-radius: 4px;
  object-fit: cover;
  flex-shrink: 0;
}
.attachment-chip .att-name {
  font-weight: 500;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.attachment-chip .att-size {
  color: var(--text-muted);
  font-size: 11px;
  flex-shrink: 0;
}
.attachment-chip .btn-remove-att {
  background: transparent;
  border: none;
  color: var(--text-muted);
  font-size: 14px;
  cursor: pointer;
  padding: 0 2px;
  line-height: 1;
  display: flex;
  align-items: center;
  justify-content: center;
}
.attachment-chip .btn-remove-att:hover {
  color: var(--red);
}
.btn-attach {
  width: 32px;
  height: 32px;
  border-radius: var(--radius-sm);
  background: transparent;
  border: none;
  color: var(--text-secondary);
  display: flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  transition: all 0.15s ease;
  flex-shrink: 0;
  margin-bottom: 1px;
  user-select: none;
}
.btn-attach:hover {
  background: var(--bg-subtle);
  color: var(--text);
}
.btn-attach svg {
  width: 17px;
  height: 17px;
}
.drag-drop-overlay {
  position: absolute;
  top: 8px;
  left: 8px;
  right: 8px;
  bottom: 8px;
  background: var(--overlay);
  backdrop-filter: blur(4px);
  border: 2px dashed var(--border);
  border-radius: var(--radius-md);
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 10px;
  z-index: 500;
  pointer-events: none;
  color: var(--text);
  font-size: 13.5px;
  font-weight: 600;
}
.user-attachments {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 8px;
}
.user-att-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 3px 8px;
  font-size: 11.5px;
  font-family: var(--font-mono);
  color: var(--text-secondary);
}
.user-att-thumb {
  max-width: 220px;
  max-height: 160px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border);
  display: block;
  margin-top: 6px;
}
.input-container {
  max-width: 820px;
  margin: 0 auto;
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 14px 12px 10px 16px;
  box-shadow: var(--shadow-sm);
  transition: border-color 0.15s ease, box-shadow 0.15s ease;
  position: relative;
}
.input-container:focus-within {
  border-color: var(--text-muted);
}
#chat-input {
  width: 100%;
  display: block;
  background: transparent;
  border: none;
  outline: none;
  font-size: 14px;
  font-family: var(--font-sans);
  color: var(--text);
  resize: none;
  max-height: 200px;
  min-height: 44px;
  font-size: 15px;
  line-height: 1.5;
  padding: 0 0 10px;
}
#chat-input::placeholder { color: var(--text-muted); }
.composer-bar {
  display: flex;
  align-items: center;
  gap: 6px;
}
.composer-bar .grow { flex: 1; }
.chip-select {
  appearance: none;
  -webkit-appearance: none;
  background-color: var(--sidebar);
  border: 1px solid var(--border-light);
  border-radius: 10px;
  padding: 5px 26px 5px 12px;
  font-size: 12px;
  font-weight: 500;
  color: var(--text);
  cursor: pointer;
  max-width: 220px;
  text-overflow: ellipsis;
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='10' height='10' viewBox='0 0 24 24' fill='none' stroke='%238e8e93' stroke-width='3' stroke-linecap='round'%3E%3Cpath d='M6 9l6 6 6-6'/%3E%3C/svg%3E");
  background-repeat: no-repeat;
  background-position: right 8px center;
  outline: none;
}
.chip-select:hover { border-color: var(--border); background-color: var(--bg-subtle); }
.chip-select:focus-visible { border-color: var(--text-muted); }
.chip-toggle {
  display: inline-flex; align-items: center; gap: 5px;
  background: var(--sidebar); border: 1px solid var(--border-light); border-radius: 10px;
  padding: 5px 12px; font-size: 12px; font-weight: 500; color: var(--text-secondary);
  cursor: pointer; font-family: inherit; white-space: nowrap;
}
.chip-toggle svg { width: 13px; height: 13px; }
.chip-toggle:hover:not(:disabled) { border-color: var(--border); color: var(--text); }
.chip-toggle:focus-visible { outline: none; border-color: var(--text-muted); }
.chip-toggle[aria-pressed="true"] { color: var(--text); background: var(--bg-subtle); border-color: var(--border); }
.chip-toggle:disabled { opacity: .45; cursor: default; }
.mode-note { font-size: 11px; color: var(--text-muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.icon-btn {
  width: 32px;
  height: 32px;
  border-radius: 8px;
  background: transparent;
  border: none;
  color: var(--text-secondary);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  flex-shrink: 0;
}
.icon-btn:hover { background: var(--bg-subtle); color: var(--text); }
.icon-btn svg { width: 16px; height: 16px; }
.btn-send {
  width: 34px;
  height: 34px;
  border-radius: 50%;
  background: var(--text);
  color: var(--bg);
  border: none;
  display: flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  font-size: 14px;
  font-weight: 700;
  flex-shrink: 0;
}
.btn-send:hover { opacity: 0.88; }
@media (max-width: 700px) { .mode-note { display: none; } }
.cursor-blink {
  display: inline-block;
  width: 6px;
  height: 14px;
  background: var(--text);
  margin-left: 2px;
  vertical-align: -2px;
  animation: blink 0.9s infinite;
}
@keyframes blink {
  0%, 100% { opacity: 1; }
  50% { opacity: 0; }
}
</style></head><body>
<div class="chat-app" id="chat-app">
  __NAV_HEADER__

  <div class="chat-messages" id="messages-container">
    <div class="messages-inner" id="messages-list">
      <section class="overview" id="welcome-hero">
        <h2>Router status</h2>
        <p class="lead" id="ov-lead">Reading the pool…</p>
        <div class="ov-grid">
          <div class="ov-card">
            <div class="ov-label">Providers ready</div>
            <div class="ov-value" id="ov-providers">—</div>
            <div class="ov-sub" id="ov-providers-sub"></div>
          </div>
          <div class="ov-card">
            <div class="ov-label">Spent today</div>
            <div class="ov-value" id="ov-spend">—</div>
            <div class="ov-sub" id="ov-spend-sub"></div>
          </div>
          <div class="ov-card">
            <div class="ov-label">Local model</div>
            <div class="ov-value" id="ov-local" style="font-size:15px">—</div>
            <div class="ov-sub" id="ov-local-sub"></div>
          </div>
          <div class="ov-card ov-wide">
            <div class="ov-label">Daily quota left</div>
            <div class="ov-bars" id="ov-quota"><div class="ov-sub">—</div></div>
          </div>
        </div>
      </section>
    </div>
  </div>

  <div class="chat-bottom" id="chat-bottom">
    <div class="attachments-tray" id="attachments-tray" style="display:none"></div>
    <div class="input-container">
      <textarea id="chat-input" placeholder="Message Waypost — drop files to attach" rows="1"></textarea>
      <div class="composer-bar">
        <label for="file-input" class="icon-btn" id="btn-attach" title="Attach files">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m21.44 11.05-9.19 9.19a6 6 0 0 1-8.49-8.49l8.49-8.49a4 4 0 0 1 5.66 5.66l-8.49 8.49a2 2 0 0 1-2.83-2.83l7.78-7.78"/></svg>
        </label>
        <input type="file" id="file-input" multiple style="position:absolute;left:-9999px;opacity:0;width:1px;height:1px;">
        <select id="mode-select" class="chip-select" title="How the router should choose">
          <option value="auto">Auto</option>
          <option value="fast">Fast</option>
          <option value="smart">Smart</option>
          <option value="local">Local only</option>
          <option value="private">Private</option>
        </select>
        <button type="button" class="chip-toggle" id="search-toggle" aria-pressed="false" disabled title="Checking web search…">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>
          <span>Search</span>
        </button>
        <select id="model-select" class="chip-select" title="Pin one model instead of routing">
          <option value="auto">Any model</option>
          <optgroup label="Local" id="group-local"></optgroup>
          <optgroup label="Cloud" id="group-cloud"></optgroup>
        </select>
        <span class="mode-note" id="mode-note"></span>
        <span class="grow"></span>
        <button class="icon-btn" id="btn-clear" title="New chat (⌘K)">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/></svg>
        </button>
        <button class="btn-send" id="btn-send" title="Send (Enter)">↑</button>
      </div>
    </div>
  </div>
  <div id="drag-drop-overlay" class="drag-drop-overlay" style="display:none">
    <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" style="color:var(--text-secondary)"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" x2="12" y1="3" y2="15"/></svg>
    <span>Drop files to attach</span>
  </div>
</div>

<script>
window.onerror = function(msg, url, line, col, error) {
  const div = document.createElement("div");
  div.style = "position:fixed;top:10px;left:10px;z-index:9999;background:rgba(255,0,0,0.8);color:white;padding:10px;font-family:monospace;border-radius:4px;max-width:80%;word-break:break-all;";
  div.innerText = "Error: " + msg + " at " + line + ":" + col;
  document.body.appendChild(div);
};
window.addEventListener("unhandledrejection", function(e) {
  const div = document.createElement("div");
  div.style = "position:fixed;top:60px;left:10px;z-index:9999;background:rgba(255,0,0,0.8);color:white;padding:10px;font-family:monospace;border-radius:4px;max-width:80%;word-break:break-all;";
  div.innerText = "Unhandled Rejection: " + (e.reason && e.reason.message ? e.reason.message : e.reason);
  document.body.appendChild(div);
});
const messagesList = document.getElementById('messages-list');
const messagesContainer = document.getElementById('messages-container');
const chatInput = document.getElementById('chat-input');
const btnSend = document.getElementById('btn-send');
const btnClear = document.getElementById('btn-clear');
const modelSelect = document.getElementById('model-select');
const groupLocal = document.getElementById('group-local');
const groupCloud = document.getElementById('group-cloud');
const modeSelect = document.getElementById('mode-select');
const modeNote = document.getElementById('mode-note');

// Each mode is a real request field, so the label never promises what the
// router does not do. Smart also lifts reasoning models off their minimal
// effort (thinking_mode).
const MODES = {
  auto:    {note: 'router picks by task', fields: {}},
  fast:    {note: 'small, quick models', fields: {tier_hint: 'S'}},
  smart:   {note: 'large models, thinking on', fields: {tier_hint: 'L', thinking_mode: true}},
  local:   {note: 'never leaves this Mac', fields: {profile: 'privacy_only'}},
  private: {note: 'no providers that train on data', fields: {privacy: 'strict'}},
};
const MODE_KEY = 'waypost.chat.mode';
try { const m = localStorage.getItem(MODE_KEY); if (m && MODES[m]) modeSelect.value = m; } catch (e) {}
function syncMode() {
  modeNote.textContent = MODES[modeSelect.value].note;
  try { localStorage.setItem(MODE_KEY, modeSelect.value); } catch (e) {}
}
modeSelect.addEventListener('change', () => { syncMode(); syncSearch(); });
syncMode();

// Web search (MCP, server side). The toggle says why it cannot be used
// rather than hiding: a mode that keeps the question here, a server that
// is not configured, or one that failed to start.
const searchToggle = document.getElementById('search-toggle');
const SEARCH_KEY = 'waypost.chat.search';
let searchWanted = false;
let searchStatus = null;
try { searchWanted = localStorage.getItem(SEARCH_KEY) === '1'; } catch (e) {}
function searchBlockedReason() {
  const mode = modeSelect.value;
  if (mode === 'local') return 'Search is off in Local only mode: the query would leave this Mac';
  if (mode === 'private') return 'Search is off in Private mode: the query would go to a search engine';
  if (!searchStatus) return 'Checking web search…';
  if (searchStatus.available) return '';
  if (searchStatus.state === 'starting' || searchStatus.state === 'restarting') return 'Search server is starting…';
  return 'Search unavailable: ' + (searchStatus.detail || searchStatus.state);
}
function searchActive() { return searchWanted && !searchBlockedReason(); }
function syncSearch() {
  const why = searchBlockedReason();
  searchToggle.disabled = !!why;
  searchToggle.setAttribute('aria-pressed', searchActive() ? 'true' : 'false');
  const n = (searchStatus && searchStatus.max_calls) || 3;
  searchToggle.title = why || (searchActive()
    ? 'Web search on: the model may search up to ' + n + ' times per answer'
    : 'Web search off — click to let the model search the web');
}
searchToggle.addEventListener('click', () => {
  if (searchToggle.disabled) return;
  searchWanted = !searchWanted;
  try { localStorage.setItem(SEARCH_KEY, searchWanted ? '1' : '0'); } catch (e) {}
  syncSearch();
});
async function refreshSearchStatus() {
  try {
    const r = await fetch('/v1/search/status');
    searchStatus = r.ok ? await r.json() : {state: 'off', available: false, detail: 'status ' + r.status};
  } catch (e) { searchStatus = {state: 'off', available: false, detail: 'router unreachable'}; }
  syncSearch();
  // A server still starting gets looked at again soon.
  const soon = searchStatus && !searchStatus.available && /start/.test(searchStatus.state || '');
  setTimeout(refreshSearchStatus, soon ? 2000 : 30000);
}
syncSearch();
refreshSearchStatus();
function hostOf(u) { try { return new URL(u).hostname.replace(/^www\./, ''); } catch (e) { return u; } }
function searchLiveHtml(steps) {
  return '<div class="search-live">' + steps.map(st => {
    const q = escapeHtml(st.query || '');
    const verb = st.tool === 'web_read' ? 'Reading' : (st.tool === 'web_search_recent' ? 'Searching recent' : 'Searching');
    if (st.state === 'running') return '<div class="row"><span>' + verb + ':</span><span class="q">' + q + '</span><span class="n">…</span></div>';
    if (!st.ok) return '<div class="row fail"><span>✕</span><span class="q">' + q + '</span><span class="n">' + escapeHtml(st.error || 'failed') + '</span></div>';
    return '<div class="row"><span>✓</span><span class="q">' + q + '</span><span class="n">' + (st.tool === 'web_read' ? 'read' : st.count + ' results') + ' · ' + secs(st.ms) + '</span></div>';
  }).join('') + '</div>';
}
const welcomeHero = document.getElementById('welcome-hero');
const attachmentsTray = document.getElementById('attachments-tray');
const fileInput = document.getElementById('file-input');
const btnAttach = document.getElementById('btn-attach');
const dragDropOverlay = document.getElementById('drag-drop-overlay');
const chatApp = document.getElementById('chat-app');

let history = [];
let transcript = [];
let attachedFiles = [];
let isGenerating = false;
let abortController = null;

// The nav tabs are ordinary links, so moving to Dashboard and back reloads
// the page and drops every JS variable with it. sessionStorage keeps the
// conversation across that reload and lets go of it when the window closes:
// a transcript should survive a tab switch, not outlive the session on disk.
const SESSION_KEY = 'waypost.chat.v1';

function stripImageParts(msg) {
  if (!msg || !Array.isArray(msg.content)) return msg;
  const textOnly = msg.content.filter(p => p && p.type === 'text');
  return { role: msg.role, content: textOnly.map(p => p.text).join(' ') };
}

function saveSession() {
  try {
    sessionStorage.setItem(SESSION_KEY, JSON.stringify({ history, transcript }));
  } catch (err) {
    // Base64 images exhaust the quota quickly. Drop the pixels and keep the
    // words — losing a thumbnail beats losing the conversation.
    try {
      sessionStorage.setItem(SESSION_KEY, JSON.stringify({
        history: history.map(stripImageParts),
        transcript: transcript.map(t => Object.assign({}, t, {
          attachments: (t.attachments || []).map(a => Object.assign({}, a, { dataUrl: null }))
        }))
      }));
    } catch (err2) {
      // Private window, disabled storage, or still too large: carry on
      // without persistence rather than breaking the chat.
    }
  }
}

function restoreSession() {
  let saved = null;
  try {
    saved = JSON.parse(sessionStorage.getItem(SESSION_KEY) || 'null');
  } catch (err) {
    saved = null;
  }
  if (!saved || !Array.isArray(saved.transcript) || saved.transcript.length === 0) return;
  history = Array.isArray(saved.history) ? saved.history : [];
  transcript = saved.transcript;
  if (welcomeHero && welcomeHero.parentNode) {
    welcomeHero.parentNode.removeChild(welcomeHero);
  }
  for (const item of transcript) {
    if (item.role === 'user') {
      appendUserMessage(item.text || '', item.attachments || []);
    } else {
      const msg = createAssistantMessage();
      msg.contentEl.innerHTML = item.text
        ? renderMarkdown(item.text)
        : '<span style="color:var(--text-muted)">(Empty response from model)</span>';
      if (item.router) msg.metaEl.innerHTML = routeHtml(item.router, item.usage);
    }
  }
  messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

function updateModelIndicator() {
  const selectedOpt = modelSelect.options[modelSelect.selectedIndex];
  const optGroup = selectedOpt ? selectedOpt.parentElement : null;
  const modelVal = modelSelect.value;

  let mode = 'auto';
  if (modelVal === 'auto' || modelVal.startsWith('Tier')) {
    mode = 'auto';
  } else if (optGroup && optGroup.id === 'group-cloud') {
    mode = 'cloud';
  } else {
    mode = 'local';
  }

  fetch('/v1/active-model', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model: modelVal, mode: mode })
  }).catch(() => {});
}

modelSelect.addEventListener('change', updateModelIndicator);

// Pinnable models: only those the policy lets through.
fetch('/v1/pricing').then(r => r.json()).then(res => {
  if (res && res.models) {
    res.models.filter(m => m.selectable).forEach(m => {
      const opt = document.createElement('option');
      opt.value = m.id;
      const bill = m.billing && m.billing !== 'free' && m.billing !== 'local' ? ' · ' + m.billing : '';
      opt.textContent = m.id + bill;
      (m.is_local ? groupLocal : groupCloud).appendChild(opt);
    });
    updateModelIndicator();
  }
}).catch(() => {});

// ---- empty state: the router's state ---------------------------------
// The overview leaves the DOM once a chat starts; query it as a detached
// node so data that arrives meanwhile is still drawn when it comes back.
const ov = id => welcomeHero ? welcomeHero.querySelector('#' + id) : null;
const usd = v => v === 0 ? '$0' : (v < 0.01 ? '$' + v.toPrecision(2) : '$' + v.toFixed(2));
function renderOverview(st) {
  if (!ov('ov-providers') || !st) return;
  const sum = st.sum, provs = sum.provs;
  const ready = provs.filter(p => p.state === 'ok' || p.state === 'warn');
  ov('ov-providers').textContent = ready.length + ' / ' + provs.length;
  const down = provs.filter(p => p.state === 'bad' || p.state === 'off').map(p => p.name + ' (' + p.why + ')');
  ov('ov-providers-sub').textContent = down.length ? 'Out: ' + down.join(', ') : 'Every configured provider answers.';
  const sp = sum.spend;
  ov('ov-spend').textContent = sp ? usd(sp.usd) : '—';
  const parts = [];
  if (sp && sp.paid_requests) parts.push(sp.paid_requests + (sp.paid_requests === 1 ? ' paid answer' : ' paid answers'));
  if (sp && Object.keys(sp.by_provider).length) parts.push(Object.entries(sp.by_provider).map(([k, v]) => k + ' ' + usd(v)).join(', '));
  if (sp && sp.unpriced_requests) parts.push(sp.unpriced_requests + ' without a known price');
  parts.push(sum.freeOnly ? (sum.allowed.length ? 'Paid allowed: ' + sum.allowed.join(', ') : 'Free models only') : 'Paid models allowed');
  ov('ov-spend-sub').textContent = parts.join(' · ');
  const quota = provs.filter(p => p.rpdLimit && p.state !== 'off')
    .sort((a, b) => a.rpdLeft / a.rpdLimit - b.rpdLeft / b.rpdLimit).slice(0, 5);
  ov('ov-quota').innerHTML = quota.length ? quota.map(p => {
    const pct = Math.round(100 * p.rpdLeft / p.rpdLimit);
    const cls = pct < 10 ? 'bad' : (pct < 30 ? 'warn' : '');
    return '<div class="ov-bar"><span>' + escapeHtml(p.name) + '</span><span class="track"><span class="fill ' + cls +
      '" style="width:' + pct + '%"></span></span><span class="n">' + p.rpdLeft.toLocaleString() + '</span></div>';
  }).join('') : '<div class="ov-sub">No provider in the pool has a daily cap.</div>';
  const lead = ov('ov-lead');
  if (lead) lead.textContent = ready.length
    ? 'Each answer below shows which model took it, why the ones before it refused, and what it cost.'
    : 'No provider is ready — answers will come from the local model if it is up.';
}
window.addEventListener('waypost:status', e => renderOverview(e.detail));
if (window.waypostStatus) renderOverview(window.waypostStatus);
fetch('/v1/local').then(r => r.json()).then(loc => {
  const el = ov('ov-local');
  if (!el) return;
  const online = (loc.backends || []).filter(b => b.status === 'online');
  const models = loc.models || [];
  el.textContent = models.length ? models[0].id : 'offline';
  ov('ov-local-sub').textContent = online.length
    ? online.map(b => b.name).join(', ') + ' · the last rung of every ladder'
    : 'No local engine is running — a cloud refusal ends in an error.';
}).catch(() => {});

// Auto-expand textarea
chatInput.addEventListener('input', () => {
  chatInput.style.height = 'auto';
  chatInput.style.height = Math.min(chatInput.scrollHeight, 180) + 'px';
});

chatInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
  if ((e.metaKey || e.ctrlKey) && e.key === 'k') {
    e.preventDefault();
    clearChat();
  }
});

btnSend.addEventListener('click', () => {
  if (isGenerating) {
    stopGeneration();
  } else {
    sendMessage();
  }
});

btnClear.addEventListener('click', clearChat);

if (fileInput) {
  fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files.length > 0) {
      addFiles(Array.from(e.target.files));
      fileInput.value = '';
    }
  });
}

// Drag & drop handlers
let dragCounter = 0;
if (chatApp) {
  ['dragenter', 'dragover'].forEach(eventName => {
    chatApp.addEventListener(eventName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dragCounter++;
      if (dragDropOverlay) dragDropOverlay.style.display = 'flex';
    }, false);
  });

  ['dragleave', 'drop'].forEach(eventName => {
    chatApp.addEventListener(eventName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dragCounter--;
      if (dragCounter <= 0 && dragDropOverlay) {
        dragCounter = 0;
        dragDropOverlay.style.display = 'none';
      }
    }, false);
  });

  chatApp.addEventListener('drop', (e) => {
    e.preventDefault();
    e.stopPropagation();
    dragCounter = 0;
    if (dragDropOverlay) dragDropOverlay.style.display = 'none';
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      addFiles(Array.from(e.dataTransfer.files));
    }
  });
}

// Clipboard paste handler
window.addEventListener('paste', (e) => {
  if (e.clipboardData && e.clipboardData.files && e.clipboardData.files.length > 0) {
    addFiles(Array.from(e.clipboardData.files));
  }
});

function formatBytes(bytes) {
  if (!bytes || bytes === 0) return '0 B';
  if (bytes < 1024) return bytes + ' B';
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

function getFileBadge(name) {
  const ext = (name.split('.').pop() || '').toUpperCase().slice(0, 4) || 'FILE';
  return `<span class="att-ext-tag">${escapeHtml(ext)}</span>`;
}

function addFiles(files) {
  for (const file of files) {
    const isImage = file.type.startsWith('image/');
    const item = {
      id: 'att_' + Date.now() + '_' + Math.random().toString(36).substr(2, 5),
      file: file,
      name: file.name,
      size: file.size,
      type: file.type,
      isImage: isImage,
      dataUrl: null,
      textContent: null,
    };

    if (isImage) {
      const reader = new FileReader();
      reader.onload = (ev) => {
        item.dataUrl = ev.target.result;
        renderAttachmentsTray();
      };
      reader.readAsDataURL(file);
    } else {
      if (file.size < 10 * 1024 * 1024) {
        const reader = new FileReader();
        reader.onload = (ev) => {
          item.textContent = ev.target.result;
        };
        reader.readAsText(file);
      }
    }
    attachedFiles.push(item);
  }
  renderAttachmentsTray();
}

window.removeAttachment = function(index) {
  attachedFiles.splice(index, 1);
  renderAttachmentsTray();
};

function renderAttachmentsTray() {
  if (!attachmentsTray) return;
  if (attachedFiles.length === 0) {
    attachmentsTray.style.display = 'none';
    attachmentsTray.innerHTML = '';
    return;
  }
  attachmentsTray.style.display = 'flex';
  attachmentsTray.innerHTML = attachedFiles.map((att, idx) => {
    const icon = (att.isImage && att.dataUrl)
      ? `<img class="att-img-thumb" src="${att.dataUrl}" alt="">`
      : getFileBadge(att.name);
    return `
      <div class="attachment-chip" title="${escapeHtml(att.name)} (${formatBytes(att.size)})">
        ${icon}
        <span class="att-name">${escapeHtml(att.name)}</span>
        <span class="att-size">${formatBytes(att.size)}</span>
        <button type="button" class="btn-remove-att" onclick="removeAttachment(${idx})" title="Remove">×</button>
      </div>
    `;
  }).join('');
}

function usePrompt(text) {
  chatInput.value = text;
  sendMessage();
}

function clearChat() {
  history = [];
  transcript = [];
  try { sessionStorage.removeItem(SESSION_KEY); } catch (err) {}
  attachedFiles = [];
  renderAttachmentsTray();
  messagesList.innerHTML = '';
  if (welcomeHero) messagesList.appendChild(welcomeHero);
  if (window.waypostStatus) renderOverview(window.waypostStatus);
  chatInput.focus();
}

function escapeHtml(str) {
  if (str === null || str === undefined) return '';
  const s = typeof str === 'string' ? str : String(str);
  return s.replace(/&/g, '&amp;')
          .replace(/</g, '&lt;')
          .replace(/>/g, '&gt;')
          .replace(/"/g, '&quot;')
          .replace(/'/g, '&#039;');
}

function extractText(obj) {
  if (!obj) return '';
  if (typeof obj === 'string') return obj;
  if (Array.isArray(obj)) {
    return obj.map(item => {
      if (typeof item === 'string') return item;
      if (item && item.text) return item.text;
      if (item && item.content) return extractText(item.content);
      return '';
    }).join('');
  }
  if (obj.text) return typeof obj.text === 'string' ? obj.text : extractText(obj.text);
  if (obj.content) return typeof obj.content === 'string' ? obj.content : extractText(obj.content);
  if (obj.reason) return typeof obj.reason === 'string' ? obj.reason : extractText(obj.reason);
  if (obj.reasoning) return typeof obj.reasoning === 'string' ? obj.reasoning : extractText(obj.reasoning);
  if (obj.reasoning_content) return typeof obj.reasoning_content === 'string' ? obj.reasoning_content : extractText(obj.reasoning_content);
  return '';
}

// Reasoning travels apart from the answer: in reasoning_content /
// reasoning / reason fields, or inline as <think>…</think> in the content.
function pickReasoning(obj) {
  if (!obj) return '';
  for (const k of ['reasoning_content', 'reasoning', 'reason']) {
    const v = obj[k];
    if (v) return typeof v === 'string' ? v : extractText(v);
  }
  return '';
}
function pickContent(obj) {
  if (!obj || obj.content == null) return '';
  return typeof obj.content === 'string' ? obj.content : extractText(obj.content);
}
function splitThink(text) {
  const m = text.match(/^\s*<think>([\s\S]*?)(<\/think>|$)/);
  if (!m) return {think: '', answer: text};
  return {think: m[1], answer: m[2] ? text.slice(m[0].length) : ''};
}
function answerHtml(reasoning, content, streaming) {
  const split = splitThink(content);
  const think = (reasoning + split.think).trim();
  const answer = split.answer;
  let html = '';
  if (think) {
    // Open while the model is still thinking, folded once the answer starts.
    const open = streaming && !answer.trim() ? ' open' : '';
    html += '<details class="thinking-box"' + open + '><summary>Thinking</summary>' +
            '<div class="thinking-content">' + escapeHtml(think) + '</div></details>';
  }
  html += renderMarkdown(answer);
  return {html: html, answer: answer, think: think};
}

// ---- route strip -------------------------------------------------------
const secs = ms => ms >= 1000 ? (ms / 1000).toFixed(1) + 's' : Math.round(ms) + 'ms';
function costText(meta) {
  const b = meta.billing || '';
  if (b === 'free' || b === 'local') return '';
  if (meta.cost_usd == null) return 'price unknown';
  const v = meta.cost_usd;
  return v === 0 ? '$0' : (v < 0.0001 ? '<$0.0001' : '$' + v.toFixed(4));
}
function routeHtml(meta, usage, failed) {
  if (!meta) return '';
  const bits = [];
  // A cached answer cost nothing now; the stored meta describes the call
  // that first produced it, so its cost, timing and ladder are not shown.
  if (meta.cache && meta.cache !== 'miss') {
    if (meta.model) bits.push('<span class="who">' + escapeHtml(meta.model) + ' <span class="prov">' + escapeHtml(meta.provider || '') + '</span></span>');
    bits.push('<span class="tag muted">from cache (' + escapeHtml(meta.cache) + ') · $0</span>');
    if (meta.approximate) bits.push('<span class="tag warn">approximate</span>');
    return '<div class="route">' + bits.join('<span class="sep">·</span>') + '</div>';
  }
  if (meta.model) {
    bits.push('<span class="who">' + escapeHtml(meta.model) + ' <span class="prov">' + escapeHtml(meta.provider || '') + '</span></span>');
  } else if (failed) {
    bits.push('<span class="who" style="color:var(--red)">No model answered</span>');
  }
  if (meta.ttft_ms) bits.push('<span title="time to first token · total">' + secs(meta.ttft_ms) + ' / ' + secs(meta.latency_ms || 0) + '</span>');
  else if (meta.latency_ms) bits.push('<span title="total time">' + secs(meta.latency_ms) + '</span>');
  if (usage && (usage.completion_tokens || usage.total_tokens)) {
    const think = meta.reasoning_tokens ? ' (' + meta.reasoning_tokens + ' thinking)' : '';
    bits.push('<span title="prompt → answer tokens">' + (usage.prompt_tokens || 0) + ' → ' + (usage.completion_tokens || 0) + think + ' tok</span>');
  }
  const bill = meta.billing || '';
  if (bill) {
    const c = costText(meta);
    bits.push('<span class="tag ' + escapeHtml(bill) + '">' + escapeHtml(bill) + (c ? ' ' + escapeHtml(c) : '') + '</span>');
  }
  if (meta.approximate) bits.push('<span class="tag warn">approximate</span>');
  if (meta.escalated) bits.push('<span class="tag warn" title="' + escapeHtml(meta.verify_reason || '') + '">escalated</span>');
  const steps = (meta.ladder && meta.ladder.length) ? meta.ladder
    : (meta.fallback_path || []).map((k, i, all) => ({key: k, ok: i === all.length - 1 && !failed, reason: '', ms: 0}));
  let ladder = '';
  if (steps.length > 1 || failed || meta.escalated) {
    const refused = steps.filter(x => !x.ok).length;
    // With search, each round is one rung: three rungs of one model are
    // three rounds, not two refusals.
    const tried = (meta.search && meta.search.length && !refused) ? steps.length + ' rounds' : steps.length + ' tried';
    bits.push('<button class="route-toggle" type="button" data-panel="ladder">' + (refused ? refused + ' refused · ' : '') + tried + ' ▸</button>');
    ladder = '<div class="ladder" hidden>' + steps.map(x =>
      '<div class="ladder-row"><span class="mark ' + (x.ok ? 'ok' : 'no') + '">' + (x.ok ? '✓' : '✕') + '</span>' +
      '<span class="k" title="' + escapeHtml(x.key) + '">' + escapeHtml(x.key) + '</span>' +
      '<span class="why">' + escapeHtml(x.ok ? 'answered' : (x.reason || 'refused')) + '</span>' +
      '<span class="ms">' + (x.ms ? secs(x.ms) : '') + '</span></div>').join('') + '</div>';
  }
  let searchPanel = '';
  const ss = meta.search || [];
  if (ss.length) {
    const bad = ss.filter(x => !x.ok && !x.skipped).length;
    const label = ss.every(x => x.skipped) ? 'search skipped'
      : ss.length + (ss.length === 1 ? ' search' : ' searches') + (bad ? ' (' + bad + ' failed)' : '');
    bits.push('<button class="route-toggle" type="button" data-panel="search-steps">' + label + ' ▸</button>');
    searchPanel = '<div class="ladder search-steps" hidden>' + ss.map(x => {
      const tool = x.tool === 'web_read' ? 'read' : (x.tool === 'web_search_recent' ? 'recent' : 'search');
      const what = x.ok ? (x.tool === 'web_read' ? 'read' : x.count + ' results') : (x.error || 'failed');
      const src = (x.sources || []).filter(Boolean).slice(0, 5).map(u =>
        '<a href="' + escapeHtml(u) + '" target="_blank" rel="noopener noreferrer" title="' + escapeHtml(u) + '">' + escapeHtml(hostOf(u)) + '</a>').join('');
      const flag = (x.guard && x.guard.length) ? ' <span class="tag warn" title="' + escapeHtml(x.guard.join(', ')) + '">suspicious text</span>' : '';
      return '<div class="ladder-row search-row"><span class="mark ' + (x.ok ? 'ok' : 'no') + '">' + (x.ok ? '✓' : '✕') + '</span>' +
        '<span class="q" title="' + escapeHtml(x.query || '') + '"><span class="tool">' + tool + '</span>' + escapeHtml(x.query || '') + '</span>' +
        '<span class="why">' + escapeHtml(what) + flag + '</span>' +
        '<span class="ms">' + (x.ms ? secs(x.ms) : '') + '</span>' +
        (src ? '<div class="search-src">' + src + '</div>' : '') + '</div>';
    }).join('') + '</div>';
  }
  return '<div class="route">' + bits.join('<span class="sep">·</span>') + rateHtml(meta, failed) + '</div>' + ladder + searchPanel;
}
// A rating goes to /v1/feedback and the router's bandit learns from it:
// the strongest signal it gets, and the one it had no way to receive.
const RATED_KEY = 'waypost-rated';
function ratedMap() {
  try { return JSON.parse(sessionStorage.getItem(RATED_KEY) || '{}') || {}; } catch (err) { return {}; }
}
function rateHtml(meta, failed) {
  if (failed || !meta || !meta.model || !meta.provider || !meta.request_id) return '';
  const done = ratedMap()[meta.request_id] || '';
  const attrs = ' data-req="' + escapeHtml(meta.request_id) + '" data-off="' + escapeHtml(meta.provider + '/' + meta.model) +
    '" data-cls="' + escapeHtml(meta.task_class || '') + '"';
  const btn = (rating, mark, label) => '<button class="rate-btn' + (done === rating ? ' chosen' : '') + '" type="button" data-rating="' +
    rating + '"' + attrs + ' aria-label="' + label + '" aria-pressed="' + (done === rating) + '" title="' + label + '"' +
    (done ? ' disabled' : '') + '>' + mark + '</button>';
  return '<span class="rate">' + btn('good', '👍', 'Good answer: the router will prefer this model for such tasks') +
    btn('bad', '👎', 'Bad answer: the router will prefer other models for such tasks') + '</span>';
}
async function rateAnswer(b) {
  const box = b.closest('.rate');
  const buttons = box.querySelectorAll('.rate-btn');
  buttons.forEach(x => { x.disabled = true; });
  try {
    const res = await fetch('/v1/feedback', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ request_id: b.dataset.req, offering: b.dataset.off,
                             task_class: b.dataset.cls || undefined, rating: b.dataset.rating })
    });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    b.classList.add('chosen');
    b.setAttribute('aria-pressed', 'true');
    const map = ratedMap();
    map[b.dataset.req] = b.dataset.rating;
    try { sessionStorage.setItem(RATED_KEY, JSON.stringify(map)); } catch (err) {}
  } catch (err) {
    buttons.forEach(x => { x.disabled = false; });
    b.title = 'Rating was not saved: ' + err.message;
  }
}
messagesList.addEventListener('click', e => {
  const r = e.target.closest('.rate-btn');
  if (r) { if (!r.disabled) rateAnswer(r); return; }
  const t = e.target.closest('.route-toggle');
  if (!t) return;
  const lad = t.closest('.bubble-meta').querySelector('.' + (t.dataset.panel || 'ladder'));
  if (!lad) return;
  lad.hidden = !lad.hidden;
  t.textContent = t.textContent.replace(/[▸▾]$/, lad.hidden ? '▸' : '▾');
});

function appendUserMessage(content, attachments) {
  if (welcomeHero && welcomeHero.parentNode) {
    welcomeHero.parentNode.removeChild(welcomeHero);
  }
  const row = document.createElement('div');
  row.className = 'message-row user';

  let attHtml = '';
  if (attachments && attachments.length > 0) {
    attHtml += '<div class="user-attachments">';
    for (const a of attachments) {
      if (a.isImage && a.dataUrl) {
        attHtml += `<div><span class="user-att-pill">${getFileBadge(a.name)} ${escapeHtml(a.name)} (${formatBytes(a.size)})</span><img src="${a.dataUrl}" class="user-att-thumb" alt="${escapeHtml(a.name)}"></div>`;
      } else {
        attHtml += `<span class="user-att-pill">${getFileBadge(a.name)} ${escapeHtml(a.name)} (${formatBytes(a.size)})</span>`;
      }
    }
    attHtml += '</div>';
  }

  const textHtml = content ? escapeHtml(content) : '';
  row.innerHTML = `<div class="message-bubble">${attHtml}${textHtml}</div>`;
  messagesList.appendChild(row);
  messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

function createAssistantMessage() {
  const row = document.createElement('div');
  row.className = 'message-row assistant';
  row.innerHTML = `
    <div class="assistant-avatar">
      __AVATAR_MARK__
    </div>
    <div class="message-bubble"><div class="bubble-content md"><span class="cursor-blink"></span></div><div class="bubble-meta"></div></div>
  `;
  messagesList.appendChild(row);
  messagesContainer.scrollTop = messagesContainer.scrollHeight;
  return {
    row: row,
    contentEl: row.querySelector('.bubble-content'),
    metaEl: row.querySelector('.bubble-meta')
  };
}

function stopGeneration() {
  if (abortController) {
    abortController.abort();
    abortController = null;
  }
  setGenerating(false);
}

function setGenerating(gen) {
  isGenerating = gen;
  if (gen) {
    btnSend.textContent = '■';
    btnSend.title = 'Stop generating';
  } else {
    btnSend.textContent = '↑';
    btnSend.title = 'Send message';
  }
}

async function sendMessage() {
  const text = chatInput.value.trim();
  const currentAtts = [...attachedFiles];
  if ((!text && currentAtts.length === 0) || isGenerating) return;

  chatInput.value = '';
  chatInput.style.height = 'auto';
  attachedFiles = [];
  renderAttachmentsTray();

  appendUserMessage(text, currentAtts);

  let messageText = text;
  const fileContextParts = [];

  for (const att of currentAtts) {
    if (!att.isImage && att.textContent) {
      const ext = (att.name.split('.').pop() || '').toLowerCase();
      fileContextParts.push(`[Attached File: ${att.name} (${formatBytes(att.size)})]\n\`\`\`${ext}\n${att.textContent}\n\`\`\``);
    }
  }

  if (fileContextParts.length > 0) {
    messageText = (text ? text + '\n\n' : '') + fileContextParts.join('\n\n');
  }

  const hasImages = currentAtts.some(a => a.isImage && a.dataUrl);
  let userPayloadContent = messageText;

  if (hasImages) {
    const parts = [];
    if (messageText) {
      parts.push({ type: 'text', text: messageText });
    }
    for (const a of currentAtts) {
      if (a.isImage && a.dataUrl) {
        parts.push({
          type: 'image_url',
          image_url: { url: a.dataUrl }
        });
      }
    }
    userPayloadContent = parts;
  }

  history.push({ role: 'user', content: userPayloadContent });
  transcript.push({ role: 'user', text: text, attachments: currentAtts });
  saveSession();

  const isStream = true;
  const model = (modelSelect && modelSelect.value) ? modelSelect.value : 'auto';
  const cleanMessages = history.filter(m => m && m.content);
  const payload = Object.assign({
    model: model,
    messages: cleanMessages,
    stream: isStream,
    stream_options: {include_usage: true},
  }, MODES[modeSelect.value].fields);

  const assistantMsg = createAssistantMessage();
  let fullContent = '';
  let fullReasoning = '';
  let routerMeta = null;
  let usage = null;
  const withSearch = searchActive();
  const liveSteps = [];

  setGenerating(true);
  abortController = new AbortController();

  try {
    const response = await fetch(withSearch ? '/v1/chat/search' : '/v1/chat/completions', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Accept': isStream ? 'text/event-stream, application/json' : 'application/json',
        'X-Waypost-Meta': '1'
      },
      body: JSON.stringify(payload),
      signal: abortController.signal
    });

    if (!response.ok) {
      const errJson = await response.json().catch(() => ({}));
      const errMsg = (errJson.error && errJson.error.message) ? errJson.error.message : response.statusText;
      assistantMsg.contentEl.innerHTML = '<span style="color:var(--red);background:var(--red-bg);padding:8px 12px;border-radius:6px;display:inline-block">Error: ' + escapeHtml(errMsg) + '</span>';
      // A refusal carries its route too: show who was tried and why.
      if (errJson.router) assistantMsg.metaEl.innerHTML = routeHtml(errJson.router, null, true);
      setGenerating(false);
      return;
    }

    if (isStream) {
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';

        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed.startsWith('data:')) continue;
          const dataStr = trimmed.slice(5).trim();
          if (dataStr === '[DONE]') continue;
          try {
            const chunk = JSON.parse(dataStr);
            if (chunk.object === 'waypost.route') { routerMeta = chunk.router; continue; }
            if (chunk.object === 'waypost.search') {
              const st = chunk.step || {};
              if (st.state === 'running') liveSteps.push(st); else liveSteps[liveSteps.length - 1] = st;
              assistantMsg.contentEl.innerHTML = searchLiveHtml(liveSteps) + '<span class="cursor-blink"></span>';
              messagesContainer.scrollTop = messagesContainer.scrollHeight;
              continue;
            }
            if (chunk.usage) usage = chunk.usage;
            if (chunk.error) {
              const errMsg = typeof chunk.error === 'string' ? chunk.error : (chunk.error.message || JSON.stringify(chunk.error));
              assistantMsg.contentEl.innerHTML = '<span style="color:var(--red);background:var(--red-bg);padding:8px 12px;border-radius:6px;display:inline-block">Error: ' + escapeHtml(errMsg) + '</span>';
              if (chunk.router) assistantMsg.metaEl.innerHTML = routeHtml(chunk.router, null, true);
              return;
            }
            const c0 = (chunk.choices && chunk.choices[0]) || {};
            const d = c0.delta || {};
            const rDelta = pickReasoning(d);
            const delta = pickContent(d);
            if (rDelta || delta) {
              fullReasoning += rDelta;
              fullContent += delta;
              const box = assistantMsg.contentEl.querySelector('.thinking-box');
              const keepOpen = box ? box.open : null;
              assistantMsg.contentEl.innerHTML = answerHtml(fullReasoning, fullContent, true).html + '<span class="cursor-blink"></span>';
              // Respect a fold the reader made while it streamed.
              const nb = assistantMsg.contentEl.querySelector('.thinking-box');
              if (nb && keepOpen !== null && splitThink(fullContent).answer.trim() === '') nb.open = keepOpen;
              messagesContainer.scrollTop = messagesContainer.scrollHeight;
            }
            if (chunk.router) {
              routerMeta = chunk.router;
            }
          } catch (e) {}
        }
      }
      if (!fullContent && !fullReasoning) {
        assistantMsg.contentEl.innerHTML = '<span style="color:var(--text-muted)">(Empty response from model)</span>';
      } else {
        assistantMsg.contentEl.innerHTML = answerHtml(fullReasoning, fullContent, false).html;
      }
    } else {
      const data = await response.json();
      if (data.error) {
        const errMsg = typeof data.error === 'string' ? data.error : (data.error.message || JSON.stringify(data.error));
        assistantMsg.contentEl.innerHTML = '<span style="color:var(--red);background:var(--red-bg);padding:8px 12px;border-radius:6px;display:inline-block">Error: ' + escapeHtml(errMsg) + '</span>';
        setGenerating(false);
        return;
      }
      const m0 = (data.choices && data.choices[0] && data.choices[0].message) || {};
      fullContent = pickContent(m0);
      fullReasoning = pickReasoning(m0);
      routerMeta = data.router;
      usage = data.usage || null;
      if (!fullContent && !fullReasoning) {
        assistantMsg.contentEl.innerHTML = '<span style="color:var(--text-muted)">(Empty response from model)</span>';
      } else {
        assistantMsg.contentEl.innerHTML = answerHtml(fullReasoning, fullContent, false).html;
      }
    }

    const finalAnswer = splitThink(fullContent).answer;
    if (finalAnswer && finalAnswer.trim()) {
      history.push({ role: 'assistant', content: finalAnswer });
    }

    if (routerMeta) {
      assistantMsg.metaEl.innerHTML = routeHtml(routerMeta, usage);
    }
    if (window.waypostRefresh) window.waypostRefresh();  // spend and quota moved

    transcript.push({ role: 'assistant', text: fullContent, router: routerMeta || null, usage: usage });
    saveSession();
  } catch (err) {
    if (err.name !== 'AbortError') {
      assistantMsg.contentEl.innerHTML = '<span style="color:var(--red);background:var(--red-bg);padding:8px 12px;border-radius:6px;display:inline-block">Connection error: ' + escapeHtml(err.message) + '</span>';
    } else {
      assistantMsg.contentEl.innerHTML = renderMarkdown(fullContent) + ' <span style="color:var(--text-muted);font-size:12px">(stopped)</span>';
    }
  } finally {
    setGenerating(false);
    abortController = null;
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
  }
}

__MARKDOWN_JS__
restoreSession();
</script>
</body></html>"""
    return (
        tmpl.replace("__FAVICON__", FAVICON)
        .replace("__THEME_CSS__", theme_css())
        .replace("__NAV_HEADER__", nav_header("chat"))
        .replace("__AVATAR_MARK__", AVATAR_MARK)
        .replace("__MARKDOWN_CSS__", MARKDOWN_CSS)
        .replace("__MARKDOWN_JS__", MARKDOWN_JS)
        .replace("__LOGO_URI__", _LOGO_URI)
        )
