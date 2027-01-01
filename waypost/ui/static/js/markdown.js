// A small GFM renderer. Everything is HTML-escaped first: model output never
// reaches the page as markup, only http(s) links become anchors.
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
        '</span><button class="btn-copy">Copy</button></div><pre><code>' +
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

export function renderMarkdown(md) {
  if (md === null || md === undefined) return '';
  return mdBlocks(String(md).replace(/\r\n?/g, '\n').split('\n'));
}

document.addEventListener('click', e => {
  const button = e.target.closest('.btn-copy');
  if (!button) return;
  const pre = button.parentElement.nextElementSibling;
  navigator.clipboard.writeText(pre.innerText).then(
    () => { button.textContent = 'Copied'; },
    () => { button.textContent = 'Copy failed'; },
  ).finally(() => setTimeout(() => { button.textContent = 'Copy'; }, 1500));
});
