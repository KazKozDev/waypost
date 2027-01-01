// The line under an answer: which model took it, how long, what it cost,
// who refused before it, what was searched, and the rating.
import { escapeHtml, icon } from './core.js';

const secs = ms => ms >= 1000 ? (ms / 1000).toFixed(1) + ' s' : Math.round(ms) + ' ms';
const hostOf = u => { try { return new URL(u).hostname.replace(/^www\./, ''); } catch { return u; } };

function costText(meta) {
  const billing = meta.billing || '';
  if (billing === 'free' || billing === 'local') return '';
  if (meta.cost_usd == null) return 'price unknown';
  const v = meta.cost_usd;
  return v === 0 ? '$0' : v < 0.0001 ? '<$0.0001' : '$' + v.toFixed(4);
}
const who = meta => '<span class="who">' + escapeHtml(meta.model) + ' <span>' + escapeHtml(meta.provider || '') + '</span></span>';
const toggle = (panel, label) => '<button class="route-toggle" type="button" data-panel="' + panel + '" aria-expanded="false">' + label + icon('down') + '</button>';

function ladderHtml(steps) {
  return '<div class="steps-panel" data-steps="ladder" hidden>' + steps.map(x =>
    '<div class="step"><span class="' + (x.ok ? 'yes">✓' : 'no">✕') + '</span><span class="name" title="' + escapeHtml(x.key) + '">' + escapeHtml(x.key) +
    '</span><span class="why">' + escapeHtml(x.ok ? 'answered' : x.reason || 'refused') + '</span><span class="ms">' + (x.ms ? secs(x.ms) : '') + '</span></div>').join('') + '</div>';
}
function searchHtml(steps) {
  return '<div class="steps-panel" data-steps="search" hidden>' + steps.map(x => {
    const tool = x.tool === 'web_read' ? 'Read' : x.tool === 'web_search_recent' ? 'Recent' : 'Search';
    const what = x.ok ? (x.tool === 'web_read' ? 'read' : x.count + ' results') : x.error || 'failed';
    const links = (x.sources || []).filter(Boolean).slice(0, 5).map(u =>
      '<a href="' + escapeHtml(u) + '" target="_blank" rel="noopener noreferrer" title="' + escapeHtml(u) + '">' + escapeHtml(hostOf(u)) + '</a>').join('');
    const flag = x.guard?.length ? ' <span class="warn" title="' + escapeHtml(x.guard.join(', ')) + '">suspicious text</span>' : '';
    return '<div class="step"><span class="' + (x.ok ? 'yes">✓' : 'no">✕') + '</span><span class="name" title="' + escapeHtml(x.query || '') + '">' + tool + ' · ' + escapeHtml(x.query || '') +
      '</span><span class="why">' + escapeHtml(what) + flag + '</span><span class="ms">' + (x.ms ? secs(x.ms) : '') + '</span>' + (links ? '<div class="sources">' + links + '</div>' : '') + '</div>';
  }).join('') + '</div>';
}

export function routeHtml(meta, usage, failed) {
  if (!meta) return '';
  const bits = [];
  // A cached answer cost nothing now; the stored meta describes the call
  // that first produced it, so its cost, timing and ladder are not shown.
  if (meta.cache && meta.cache !== 'miss') {
    if (meta.model) bits.push(who(meta));
    bits.push('<span>from cache (' + escapeHtml(meta.cache) + ') · $0</span>');
    if (meta.approximate) bits.push('<span class="warn">approximate</span>');
    return '<div class="route">' + bits.join('') + '</div>';
  }
  if (meta.model) bits.push(who(meta));
  else if (failed) bits.push('<span class="bad">No model answered</span>');
  if (meta.ttft_ms) bits.push('<span title="Time to first token, then total">' + secs(meta.ttft_ms) + ' / ' + secs(meta.latency_ms || 0) + '</span>');
  else if (meta.latency_ms) bits.push('<span title="Total time">' + secs(meta.latency_ms) + '</span>');
  if (usage && (usage.completion_tokens || usage.total_tokens)) {
    const think = meta.reasoning_tokens ? ' (' + meta.reasoning_tokens + ' thinking)' : '';
    bits.push('<span title="Prompt tokens, then answer tokens">' + (usage.prompt_tokens || 0) + ' → ' + (usage.completion_tokens || 0) + think + ' tokens</span>');
  }
  if (meta.billing) {
    const cost = costText(meta);
    bits.push('<span class="' + (meta.billing === 'paid' ? 'paid' : '') + '">' + escapeHtml(meta.billing) + (cost ? ' ' + escapeHtml(cost) : '') + '</span>');
  }
  if (meta.approximate) bits.push('<span class="warn">approximate</span>');
  if (meta.escalated) bits.push('<span class="warn" title="' + escapeHtml(meta.verify_reason || '') + '">escalated</span>');
  const steps = meta.ladder?.length ? meta.ladder
    : (meta.fallback_path || []).map((key, i, all) => ({key, ok: i === all.length - 1 && !failed, reason: '', ms: 0}));
  const search = meta.search || [];
  let panels = '';
  if (steps.length > 1 || failed || meta.escalated) {
    const refused = steps.filter(x => !x.ok).length;
    // With search, each round is one rung: three rungs of one model are
    // three rounds, not two refusals.
    const tried = search.length && !refused ? steps.length + ' rounds' : steps.length + ' tried';
    bits.push(toggle('ladder', (refused ? refused + ' refused · ' : '') + tried));
    panels += ladderHtml(steps);
  }
  if (search.length) {
    const bad = search.filter(x => !x.ok && !x.skipped).length;
    bits.push(toggle('search', search.every(x => x.skipped) ? 'search skipped'
      : search.length + (search.length === 1 ? ' search' : ' searches') + (bad ? ' (' + bad + ' failed)' : '')));
    panels += searchHtml(search);
  }
  return '<div class="route">' + bits.join('') + rateHtml(meta, failed) + '</div>' + panels;
}

export function searchLiveHtml(steps) {
  return '<div class="searching">' + steps.map(st => {
    const query = escapeHtml(st.query || '');
    const verb = st.tool === 'web_read' ? 'Reading' : st.tool === 'web_search_recent' ? 'Searching recent' : 'Searching';
    if (st.state === 'running') return '<div>' + verb + ': ' + query + ' …</div>';
    if (!st.ok) return '<div>✕ ' + query + ' · ' + escapeHtml(st.error || 'failed') + '</div>';
    return '<div>✓ ' + query + ' · ' + (st.tool === 'web_read' ? 'read' : st.count + ' results') + ' · ' + secs(st.ms) + '</div>';
  }).join('') + '</div>';
}

// A rating goes to /v1/feedback and the router's bandit learns from it.
const RATED_KEY = 'waypost-rated';
function ratedMap() {
  try { return JSON.parse(sessionStorage.getItem(RATED_KEY) || '{}') || {}; } catch { return {}; }
}
function rateHtml(meta, failed) {
  if (failed || !meta || !meta.model || !meta.provider || !meta.request_id) return '';
  const done = ratedMap()[meta.request_id] || '';
  const attrs = ' data-req="' + escapeHtml(meta.request_id) + '" data-off="' + escapeHtml(meta.provider + '/' + meta.model) + '" data-cls="' + escapeHtml(meta.task_class || '') + '"';
  const button = (rating, label) => '<button class="rate-btn' + (done === rating ? ' chosen' : '') + '" type="button" data-rating="' + rating + '"' + attrs +
    ' aria-label="' + label + '" aria-pressed="' + (done === rating) + '" title="' + label + '"' + (done ? ' disabled' : '') + '>' + icon(rating) + '</button>';
  return '<span class="rate">' + button('good', 'Good answer: prefer this model for such tasks') + button('bad', 'Bad answer: prefer other models for such tasks') + '</span>';
}
async function rateAnswer(b) {
  const buttons = b.closest('.rate').querySelectorAll('.rate-btn');
  buttons.forEach(x => { x.disabled = true; });
  try {
    const res = await fetch('/v1/feedback', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({request_id: b.dataset.req, offering: b.dataset.off, task_class: b.dataset.cls || undefined, rating: b.dataset.rating}),
    });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    b.classList.add('chosen');
    b.setAttribute('aria-pressed', 'true');
    try { sessionStorage.setItem(RATED_KEY, JSON.stringify({...ratedMap(), [b.dataset.req]: b.dataset.rating})); } catch { /* storage is off */ }
  } catch (err) {
    buttons.forEach(x => { x.disabled = false; });
    b.title = 'Rating was not saved: ' + err.message;
  }
}

export function routeClicks(list) {
  list.addEventListener('click', e => {
    const rate = e.target.closest('.rate-btn');
    if (rate) { if (!rate.disabled) rateAnswer(rate); return; }
    const button = e.target.closest('.route-toggle');
    if (!button) return;
    const panel = button.closest('.answer-meta').querySelector('[data-steps="' + button.dataset.panel + '"]');
    panel.hidden = !panel.hidden;
    button.setAttribute('aria-expanded', String(!panel.hidden));
  });
}
