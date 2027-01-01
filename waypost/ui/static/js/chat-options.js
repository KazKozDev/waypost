// What the router may do with a message: mode, pinned model, web search.
import { $, closeMenu, escapeHtml, icon, openMenu, store } from './core.js';
import { onStatus } from './status.js';

// Each mode is a real request field, so the label never promises what the
// router does not do. Smart also lifts reasoning models off their minimal
// effort (thinking_mode).
const MODES = {
  auto: {label: 'Auto', note: 'The router picks by task', fields: {}},
  fast: {label: 'Fast', note: 'Small, quick models', fields: {tier_hint: 'S'}},
  smart: {label: 'Smart', note: 'Large models, thinking on', fields: {tier_hint: 'L', thinking_mode: true}},
  local: {label: 'Local only', note: 'Never leaves this Mac', fields: {profile: 'privacy_only'}},
  private: {label: 'Private', note: 'No providers that train on data', fields: {privacy: 'strict'}},
};
const MODE_KEY = 'waypost.chat.mode', SEARCH_KEY = 'waypost.chat.search';
let mode = MODES[store.get(MODE_KEY)] ? store.get(MODE_KEY) : 'auto';
let model = 'auto', models = [];
let searchWanted = store.get(SEARCH_KEY) === '1', searchStatus = null;

export const requestFields = () => ({model, ...MODES[mode].fields});

// ---- mode and model ----
function drawMode() {
  $('mode-label').textContent = model === 'auto' ? MODES[mode].label : (mode === 'auto' ? '' : MODES[mode].label + ' · ') + model;
  $('mode-button').title = model === 'auto' ? MODES[mode].note : 'Pinned: ' + model;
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

// ---- web search (MCP, server side) ----
// The item says why it cannot be used rather than hiding: a mode that keeps
// the question here, a server not configured, or one that failed to start.
function searchBlockedReason() {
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
