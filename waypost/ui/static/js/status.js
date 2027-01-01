// The router's state in the top bar: how many providers can answer now,
// what was spent today and what the policy lets through.
import { $, escapeHtml } from './core.js';

const LIVE = new Set(['ok', 'warn']);
export const isLive = p => LIVE.has(p.state);
export const money = v => v == null ? '—' : v === 0 ? '$0' : v < 0.01 ? '<$0.01' : '$' + v.toFixed(2);

export function summarize(pricing, stats) {
  const breakers = stats?.breakers || {}, quota = stats?.quota_detail || {};
  const byProvider = {};
  for (const m of pricing?.models || []) {
    const p = byProvider[m.provider] ||= {name: m.provider, usable: 0, selectable: 0, local: m.is_local,
      billing: new Set(), rpdLeft: 0, rpdLimit: 0, blocked: 0};
    if (m.usable) p.usable++;
    if (!m.selectable) continue;
    p.selectable++;
    p.billing.add(m.billing || (m.free ? 'free' : 'paid'));
    const q = quota[m.id];
    if (!q) continue;
    if (q.buckets?.rpd) { p.rpdLeft += q.buckets.rpd.remaining; p.rpdLimit += q.buckets.rpd.limit; }
    if (q.is_blocked) p.blocked++;
  }
  const provs = Object.values(byProvider).map(p => {
    let state = 'ok', why = 'ready';
    if (!p.selectable) { state = 'off'; why = p.usable ? 'blocked by policy' : 'no key or offline'; }
    else if (breakers[p.name] === 'open') { state = 'bad'; why = 'failing, retry later'; }
    else if (p.blocked >= p.selectable) { state = 'warn'; why = 'rate limited'; }
    else if (p.rpdLimit && p.rpdLeft / p.rpdLimit < 0.1) { state = 'warn'; why = 'quota low'; }
    return {...p, state, why, bill: [...p.billing].filter(b => b !== 'free' && b !== 'local').join(' ')};
  });
  const rank = {ok: 0, warn: 1, bad: 2, off: 3};
  provs.sort((a, b) => rank[a.state] - rank[b.state] || a.name.localeCompare(b.name));
  return {provs, ready: provs.filter(isLive).length, spend: stats?.spend_today || null,
    freeOnly: Boolean(pricing?.free_only), allowed: pricing?.paid_providers || []};
}

export const spentText = sum => sum.spend ? money(sum.spend.usd) + (sum.spend.unpriced_requests ? '+' : '') : '—';
export const policyText = sum => !sum.freeOnly ? 'Paid models allowed'
  : sum.allowed.length ? 'Free models + ' + sum.allowed.length + ' allowed paid' : 'Free models only';

function render(sum) {
  const tone = sum.ready ? 'ok' : 'bad';
  $('status-dot').className = 'dot ' + tone;
  $('status-count').innerHTML = sum.ready + '<span class="word"> ready</span>';
  $('pool-list').innerHTML = sum.provs.map(p => {
    const left = p.state !== 'ok' ? p.why : p.local ? 'local' : p.rpdLimit ? p.rpdLeft.toLocaleString() + ' left' : 'no daily cap';
    return '<div class="pool-row ' + p.state + '" title="' + escapeHtml(p.name + ': ' + p.why + (p.rpdLimit ? ', ' + p.rpdLeft + ' of ' + p.rpdLimit + ' requests left today' : '')) +
      '"><i class="dot ' + p.state + '"></i><span>' + escapeHtml(p.name) + (p.bill ? ' <span class="caption">' + escapeHtml(p.bill) + '</span>' : '') +
      '</span><span class="caption">' + escapeHtml(left) + '</span></div>';
  }).join('');
  $('pool-title').textContent = sum.ready + ' of ' + sum.provs.length + ' providers can answer now';
  const sp = sum.spend;
  $('pool-spend').textContent = spentText(sum) + (sp?.paid_requests ? ' · ' + sp.paid_requests + ' paid' : '');
  $('pool-spend').title = sp?.unpriced_requests ? sp.unpriced_requests + ' paid answers had no known price' : '';
  $('pool-policy').textContent = !sum.freeOnly ? 'paid allowed' : sum.allowed.length ? 'free, ' + sum.allowed.join(', ') : 'free only';
}

async function readLocal() {
  const el = $('pool-local');
  try {
    const local = await (await fetch('/v1/local')).json();
    const online = (local.backends || []).some(b => b.status === 'online');
    el.textContent = local.models?.length ? local.models[0].id : online ? 'online, no model' : 'off';
  } catch { el.textContent = 'unknown'; }
}

// A page may subscribe after the first answer: WebKit runs timers between the
// modules of one page. Such a late subscriber gets the last answer at once.
let latest = null;
export function onStatus(listener) {
  window.addEventListener('waypost:status', e => listener(e.detail));
  if (latest) listener(latest);
}
export async function refreshStatus() {
  try {
    const [pricing, stats] = await Promise.all([
      fetch('/v1/pricing').then(r => r.json()),
      fetch('/v1/stats', {headers: {Accept: 'application/json'}}).then(r => r.json()),
    ]);
    const sum = summarize(pricing, stats);
    render(sum);
    latest = {pricing, stats, sum};
    window.dispatchEvent(new CustomEvent('waypost:status', {detail: latest}));
  } catch {
    $('status-dot').className = 'dot bad';
    $('status-count').textContent = 'offline';
  }
}
$('pool').addEventListener('menu:open', readLocal);
refreshStatus();
setInterval(refreshStatus, 20000);
