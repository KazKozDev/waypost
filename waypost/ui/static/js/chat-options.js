// What the router may do with a message: mode, pinned model, web search.
import { $, closeMenu, escapeHtml, icon, openMenu, store } from './core.js';
import { onStatus } from './status.js';

// MoA coordinates multiple ordinary requests. Other modes set router fields.
const MODES = {
  auto: {label: 'Auto', note: 'The router picks by task', fields: {}},
  fast: {label: 'Fast', note: 'Small, quick models', fields: {tier_hint: 'S'}},
  smart: {label: 'Smart', note: 'Large models, thinking on', fields: {tier_hint: 'L', thinking_mode: true}},
  local: {label: 'Local only', note: 'Never leaves this Mac', fields: {profile: 'privacy_only'}},
  private: {label: 'Private', note: 'No providers that train on data', fields: {privacy: 'strict'}},
};
const MODE_KEY = 'waypost.chat.mode', SEARCH_KEY = 'waypost.chat.search';
const savedMode = store.get(MODE_KEY);
let mode = Object.hasOwn(MODES, savedMode) ? savedMode : 'auto';
const settings = $('moa-settings');
let moa = settings ? {count: 3, layers: 2, editor: 'auto'} : null;
export const moaPlan = () => moa;
let model = 'auto', models = [];
let searchWanted = store.get(SEARCH_KEY) === '1', searchStatus = null;

export const requestFields = () => moa ? {model: 'auto'} : {model, ...MODES[mode].fields};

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
  if (settings) settings.disabled = false;
  if (!announced) { announced = true; announceModel(); }
});

const dialog = $('moa-dialog'), authors = $('moa-authors');
const selectedAuthors = () => [...authors.querySelectorAll('input:checked')].map(el => el.value);
const automatic = () => $('moa-selection').value === 'auto';
function drawFlow() {
  const size = moa.count || moa.authors.length;
  const nodes = Array.from({length: Math.min(size, 6)}, (_, i) => 4 + 30 * i / (Math.min(size, 6) - 1));
  const columns = Array.from({length: moa.layers + 1}, (_, i) => i === moa.layers ? [19] : nodes);
  const x = i => 10 + i * 92;
  const paths = columns.slice(1).map((next, i) => columns[i].map(y => next.map(z =>
    '<path d="M' + x(i) + ' ' + y + ' c43 0 49 ' + (z-y) + ' 92 ' + (z-y) + '"/>').join('')).join('')).join('');
  const circles = columns.map((col, i) => col.map(y =>
    '<circle cx="' + x(i) + '" cy="' + y + '" r="' + (col.length === 1 ? 5 : 2.7) + '"/>').join('')).join('');
  const width = x(moa.layers) + 10;
  $('moa-flow').innerHTML = '<svg aria-hidden="true" width="' + width + '" viewBox="0 0 ' + width + ' 38">' + paths + circles + '</svg>' +
    '<span>' + size + ' models · ' + moa.layers + (moa.layers === 1 ? ' layer' : ' layers') + ' · 1 aggregator</span>';
  settings.innerHTML = '<span>' + (moa.count ? 'Auto' : 'Manual') + ' · ' + (size * moa.layers + 1) + ' calls</span>' + icon('down', 'small');
  settings.title = 'Models, layers and aggregator · retries may add calls';
}
if (settings) drawFlow();
function countCalls() {
  $('moa-manual').hidden = automatic();
  $('moa-size-row').hidden = !automatic();
  const n = automatic() ? $('moa-size').valueAsNumber : selectedAuthors().length;
  const layers = Number($('moa-layers').value);
  const valid = Number.isSafeInteger(n) && n >= 2 && n <= models.length;
  $('moa-apply').disabled = !valid;
  $('moa-count').textContent = !valid ? 'Choose at least two models · ' + models.length + ' available' :
    n + ' × ' + layers + ' + 1 = ' + (n * layers + 1) + ' planned calls. Retries may add calls.';
}
function configureMoA() {
  $('moa-selection').value = moa.authors ? 'manual' : 'auto';
  $('moa-size').max = models.length;
  $('moa-size').value = Math.min(models.length, moa.count || moa.authors.length);
  const selected = moa.authors || models.slice(0, moa.count).map(m => m.id);
  authors.replaceChildren();
  $('moa-editor').replaceChildren(new Option('Auto · Tier L', 'auto'));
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
    if (m.tier === 'L') $('moa-editor').add(new Option(name, m.id, false, m.id === moa.editor));
  }
  countCalls();
  dialog.returnValue = '';
  dialog.showModal();
}
$('moa-filter').addEventListener('input', e => {
  const query = e.target.value.trim().toLowerCase();
  for (const row of authors.children) row.hidden = !row.textContent.toLowerCase().includes(query);
});
settings?.addEventListener('click', configureMoA);
dialog.addEventListener('input', countCalls);
dialog.addEventListener('close', () => {
  if (dialog.returnValue !== 'apply') return;
  const selection = automatic() ? {count: $('moa-size').valueAsNumber} : {authors: selectedAuthors()};
  moa = {...selection, layers: Number($('moa-layers').value), editor: $('moa-editor').value};
  drawFlow();
  $('chat-input').focus();
});

// ---- web search (MCP, server side) ----
// The item says why it cannot be used rather than hiding: a mode that keeps
// the question here, a server not configured, or one that failed to start.
function searchBlockedReason() {
  if (moa) return 'Off in MoA';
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
