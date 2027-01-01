// The Router section: live numbers, provider keys, filters of the model list.
import { $, api, confirmDialog, toast } from './core.js';
import { refreshStatus } from './status.js';

// ---- pages that refresh themselves ----
const live = $('live-page');
async function refreshPage() {
  // Never swap the page under a text selection or a focused control.
  if (document.hidden || live.contains(document.activeElement) && document.activeElement.matches(':focus-visible') || !getSelection().isCollapsed) return;
  try {
    const res = await fetch(location.href, {headers: {'X-Requested-With': 'WaypostLivePoll'}});
    if (!res.ok) return;
    const next = new DOMParser().parseFromString(await res.text(), 'text/html').getElementById('live-page');
    if (!next) return;
    for (const d of next.querySelectorAll('details')) d.open = Boolean(live.querySelector('details[data-key="' + d.dataset.key + '"]')?.open);
    const at = [...live.querySelectorAll('.scroll')].map(x => x.scrollLeft);
    live.replaceChildren(...next.childNodes);
    live.querySelectorAll('.scroll').forEach((x, i) => { x.scrollLeft = at[i] || 0; });
    drawBase();
  } catch { /* the server is restarting: keep the last numbers */ }
}
if (live) setInterval(refreshPage, Number(live.dataset.every) * 1000);

// ---- API address ----
const base = location.origin + '/v1';
function drawBase() { const el = $('copy-base'); if (el) el.textContent = base.replace(/^https?:\/\//, ''); }
drawBase();
document.addEventListener('click', e => {
  if (!e.target.closest('#copy-base')) return;
  navigator.clipboard.writeText(base).then(() => toast('Copied ' + base), () => toast('The address could not be copied', true));
});

// ---- provider keys ----
function drawProvider(row, usable) {
  const paused = row.dataset.paused === '1', hasKey = row.dataset.hasKey === '1';
  const [word, tone] = paused ? ['Paused', 'warn'] : !hasKey ? ['No key', ''] : usable === 0 ? ['Key saved, no usable models', 'warn'] : ['Connected', 'ok'];
  row.querySelector('summary .end').textContent = word;
  row.querySelector('.dot').className = 'dot ' + tone;
  row.querySelector('[data-act=pause]').textContent = paused ? 'Resume' : 'Pause';
  row.querySelector('[data-act=remove]').hidden = !hasKey;
}
async function saveKey(row) {
  const input = row.querySelector('input'), key = input.value.trim(), {env, id} = row.dataset;
  // The field is cleared after every save, so an empty one is its normal
  // resting state: it must never be read as "delete this key".
  if (!key) { toast('Paste a key first', true); input.focus(); return; }
  const d = await api('/v1/providers/keys', {json: {env_var: env, api_key: key, provider: id}});
  input.value = '';
  if (d.masked_key) input.placeholder = d.masked_key;
  row.dataset.hasKey = '1';
  drawProvider(row);
  toast(d.message || 'Key saved');
}
async function togglePause(row) {
  const d = await api('/v1/providers/pause', {json: {provider: row.dataset.id, paused: row.dataset.paused !== '1'}});
  row.dataset.paused = d.paused ? '1' : '0';
  drawProvider(row, d.usable_count);
  toast(row.dataset.name + (d.paused ? ' is paused and gets no requests' : ' is back, ' + d.usable_count + ' models usable'));
}
async function removeKey(row) {
  const {env, name} = row.dataset;
  // Deleting wipes the key from .env, the Keychain and the running process
  // at once. It is not recoverable from here, so ask first.
  const agreed = await confirmDialog({title: 'Remove the ' + name + ' key?', action: 'Remove key',
    text: env + ' will be deleted from .env and the macOS Keychain. To use ' + name + ' again you will have to paste it again.'});
  if (!agreed) return;
  const d = await api('/v1/providers/keys', {method: 'DELETE', json: {env_var: env}});
  const input = row.querySelector('input');
  input.value = '';
  input.placeholder = 'Paste ' + env;
  row.dataset.hasKey = '0';
  drawProvider(row);
  toast(d.message || 'Key removed');
}
async function act(row, job) {
  const buttons = row.querySelectorAll('button');
  buttons.forEach(b => { b.disabled = true; });
  try { await job(row); refreshStatus(); } catch (err) { toast(err.message, true); } finally { buttons.forEach(b => { b.disabled = false; }); }
}
document.addEventListener('submit', e => {
  const row = e.target.closest('.provider');
  if (!row) return;
  e.preventDefault();
  act(row, saveKey);
});
document.addEventListener('click', e => {
  const button = e.target.closest('.provider [data-act]');
  if (button) act(button.closest('.provider'), button.dataset.act === 'pause' ? togglePause : removeKey);
});
// One provider open at a time.
document.addEventListener('toggle', e => {
  if (!e.target.matches?.('.provider[open]')) return;
  document.querySelectorAll('.provider[open]').forEach(d => { if (d !== e.target) d.open = false; });
}, true);

// ---- model list ----
const filters = $('model-filters'), search = $('model-search');
function applyFilters() {
  const filter = filters.querySelector('[aria-pressed=true]').dataset.filter, wanted = search.value.trim().toLowerCase();
  for (const row of document.querySelectorAll('#models-table tbody tr[data-kind]')) {
    const {kind, free, tier} = row.dataset;
    const fits = filter === 'all' || filter === kind || (filter === 'free' && free === 'true') || filter === 'tier-' + tier;
    row.hidden = !(fits && row.textContent.toLowerCase().includes(wanted));
  }
}
if (filters) {
  filters.addEventListener('click', e => {
    const button = e.target.closest('[data-filter]');
    if (!button) return;
    for (const b of filters.children) b.setAttribute('aria-pressed', String(b === button));
    applyFilters();
  });
  search.addEventListener('input', applyFilters);
}
