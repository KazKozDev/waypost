// What the router may do with a message: mode, pinned model, web search.
import { $, closeMenu, escapeHtml, icon, openMenu, store } from './core.js';
import { onStatus } from './status.js';

// MoA coordinates multiple ordinary requests. Other modes set router fields.
const MODES = {
  auto: {label: 'Auto', note: 'The router picks by task', fields: {}},
  fast: {label: 'Fast', note: 'Small, quick models', fields: {tier_hint: 'S'}},
  smart: {label: 'Smart', note: 'Large models, thinking on', fields: {tier_hint: 'L', thinking_mode: true}},
  local: {label: 'Local only', note: 'Never leaves this Mac', fields: {profile: 'privacy_only'}},
  moa: {label: 'MoA', note: 'Choose authors, layers and aggregator', fields: {}},
  private: {label: 'Private', note: 'No providers that train on data', fields: {privacy: 'strict'}},
};
const MODE_KEY = 'waypost.chat.mode', SEARCH_KEY = 'waypost.chat.search';
const savedMode = store.get(MODE_KEY);
let mode = savedMode !== 'moa' && Object.hasOwn(MODES, savedMode) ? savedMode : 'auto';
// A multi-call mode requires an explicit selection on each page load.
let moa = null;
export const moaPlan = () => mode === 'moa' ? moa : null;
let model = 'auto', models = [];
let searchWanted = store.get(SEARCH_KEY) === '1', searchStatus = null;

export const requestFields = () => ({model, ...MODES[mode].fields});

// ---- mode and model ----
function drawMode() {
  $('mode-label').textContent = model === 'auto' ? MODES[mode].label : (mode === 'auto' ? '' : MODES[mode].label + ' · ') + model;
  $('mode-button').title = model === 'auto' ? MODES[mode].note : 'Pinned: ' + model;
  $('model-open').hidden = mode === 'moa';
  if (mode === 'moa') {
    $('mode-label').textContent = 'MoA · ' + moa.authors.length + ' × ' + moa.layers + ' + 1';
    $('mode-button').title = 'Aggregator · ' + moa.editor;
  }
  $('mode-list').innerHTML = Object.entries(MODES).map(([key, m]) =>
    '<button class="item" type="button" role="menuitemradio" aria-checked="' + (key === mode) + '" data-mode="' + key + '"><span>' + m.label +
    '<small>' + m.note + '</small></span><span class="end">' + (key === mode ? icon('check', 'small') : '') + '</span></button>').join('');
  $('model-current').textContent = model === 'auto' ? 'Any: the router decides' : model;
}
function drawModels(filter = '') {
  const wanted = filter.trim().toLowerCase();
  const shown = models.filter(m => m.id.toLowerCase().includes(wanted));
  const row = (id, label, note) => '<button class="item" type="button" data-model="' + escapeHtml(id) + '" aria-selected="' + (id === model) + '"><span>' + escapeHtml(label) +
    (note ? '<small>' + escapeHtml(note) + '</small>' : '') + '</span><span class="end">' + (id === model ? icon('check', 'small') : '') + '</span></button>';
  const group = (title, list) => list.length ? '<div class="group">' + title + '</div>' + list.map(m =>
    row(m.id, m.id, m.billing && m.billing !== 'free' && m.billing !== 'local' ? m.billing : '')).join('') : '';
  $('model-list').innerHTML = (wanted ? '' : row('auto', 'Any model', 'The router decides')) +
    group('Local', shown.filter(m => m.is_local)) + group('Cloud', shown.filter(m => !m.is_local)) +
    (shown.length ? '' : '<div class="group">No model matches.</div>');
}
function announceModel() {
  const local = models.find(m => m.id === model)?.is_local;
  fetch('/v1/active-model', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({model, mode: model === 'auto' ? 'auto' : local ? 'local' : 'cloud'})}).catch(() => { /* only a label in the menu bar */ });
}
$('mode-list').addEventListener('click', e => {
  const item = e.target.closest('[data-mode]');
  if (!item) return;
  if (item.dataset.mode === 'moa') {
    e.stopPropagation();
    closeMenu();
    configureMoA();
    return;
  }
  mode = item.dataset.mode;
  store.set(MODE_KEY, mode);
  drawMode();
  drawSearch();
});
$('model-open').addEventListener('click', e => {
  e.stopPropagation();
  closeMenu();
  $('model-filter').value = '';
  drawModels();
  openMenu($('mode-button'), $('model-menu'));
});
$('model-filter').addEventListener('input', e => drawModels(e.target.value));
$('model-list').addEventListener('click', e => {
  const item = e.target.closest('[data-model]');
  if (!item) return;
  model = item.dataset.model;
  drawMode();
  announceModel();
});
// Pinnable models: only those the policy lets through.
let announced = false;
onStatus(({pricing}) => {
  models = (pricing?.models || []).filter(m => m.selectable);
  if (!announced) { announced = true; announceModel(); }
});

const dialog = $('moa-dialog'), authors = $('moa-authors');
const selectedAuthors = () => [...authors.querySelectorAll('input:checked')].map(el => el.value);
function countCalls() {
  const n = selectedAuthors().length, layers = Number($('moa-layers').value);
  $('moa-apply').disabled = n < 2;
  $('moa-count').textContent = n < 2 ? 'Select at least two available models.' :
    n + ' authors × ' + layers + ' layers + 1 aggregator = ' + (n * layers + 1) + ' requests per message';
}
function configureMoA() {
  // Spread the initial selection across providers where possible.
  const first = models.filter((m, i) => models.findIndex(other => other.provider === m.provider) === i);
  const defaults = [...new Set([...first, ...models])].slice(0, 3);
  const selected = moa?.authors || defaults.map(m => m.id);
  const editor = moa?.editor || defaults.find(m => m.tier === 'L')?.id || defaults[0]?.id;
  authors.replaceChildren();
  $('moa-editor').replaceChildren();
  $('moa-filter').value = '';
  $('moa-layers').value = moa?.layers || 2;
  authors.scrollTop = 0;
  for (const m of models) {
    const label = document.createElement('label'), box = document.createElement('input');
    box.type = 'checkbox';
    box.value = m.id;
    box.checked = selected.includes(m.id);
    const name = m.id + ' · ' + m.billing;
    label.append(box, name);
    authors.append(label);
    $('moa-editor').add(new Option(name, m.id, false, m.id === editor));
  }
  countCalls();
  dialog.returnValue = '';
  dialog.showModal();
}
$('moa-filter').addEventListener('input', e => {
  const query = e.target.value.trim().toLowerCase();
  for (const row of authors.children) row.hidden = !row.textContent.toLowerCase().includes(query);
});
dialog.addEventListener('change', countCalls);
dialog.addEventListener('close', () => {
  if (dialog.returnValue !== 'apply') return;
  moa = {authors: selectedAuthors(), layers: Number($('moa-layers').value), editor: $('moa-editor').value};
  model = 'auto';
  mode = 'moa';
  drawMode();
  drawSearch();
  announceModel();
  $('chat-input').focus();
});

// ---- web search (MCP, server side) ----
// The item says why it cannot be used rather than hiding: a mode that keeps
// the question here, a server not configured, or one that failed to start.
function searchBlockedReason() {
  if (mode === 'moa') return 'Off in MoA';
  if (mode === 'local') return 'Off in Local only: the query would leave this Mac';
  if (mode === 'private') return 'Off in Private: the query would go to a search engine';
  if (!searchStatus) return 'Checking…';
  if (searchStatus.available) return '';
  if (searchStatus.state === 'starting' || searchStatus.state === 'restarting') return 'The search server is starting…';
  return 'Unavailable: ' + (searchStatus.detail || searchStatus.state);
}
export const searchActive = () => searchWanted && !searchBlockedReason();
function drawSearch() {
  const why = searchBlockedReason(), on = searchActive();
  $('search-toggle').disabled = Boolean(why);
  $('search-toggle').setAttribute('aria-checked', String(on));
  $('search-check').innerHTML = on ? icon('check', 'small') : '';
  $('search-note').textContent = why || 'Up to ' + (searchStatus?.max_calls || 3) + ' searches per answer';
  $('search-chip').hidden = !on;
}
function toggleSearch() {
  searchWanted = !searchWanted;
  store.set(SEARCH_KEY, searchWanted ? '1' : '0');
  drawSearch();
}
$('search-toggle').addEventListener('click', toggleSearch);
$('search-chip').addEventListener('click', toggleSearch);
async function refreshSearchStatus() {
  try {
    const r = await fetch('/v1/search/status');
    searchStatus = r.ok ? await r.json() : {state: 'off', available: false, detail: 'status ' + r.status};
  } catch { searchStatus = {state: 'off', available: false, detail: 'router unreachable'}; }
  drawSearch();
  // A server still starting gets looked at again soon.
  setTimeout(refreshSearchStatus, !searchStatus.available && /start/.test(searchStatus.state || '') ? 2000 : 30000);
}
drawMode();
drawSearch();
refreshSearchStatus();
