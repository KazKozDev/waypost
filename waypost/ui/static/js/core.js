// Shared pieces of every page: escaping, requests, menus, dialog, toast
// and the link to the native window.
export const $ = id => document.getElementById(id);

const ESC = {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'};
export const escapeHtml = text => String(text ?? '').replace(/[&<>"']/g, c => ESC[c]);
export const icon = (name, cls = '') => '<svg class="icon ' + cls + '" aria-hidden="true"><use href="#i-' + name + '"/></svg>';

export async function api(path, options = {}) {
  const init = options.json === undefined ? options
    : {method: options.method || 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(options.json)};
  const response = await fetch(path, init);
  const raw = await response.text();
  let data = {};
  try { data = raw ? JSON.parse(raw) : {}; } catch { data = {detail: raw || response.statusText}; }
  if (!response.ok) throw new Error(data.detail || response.statusText || 'Request failed');
  return data;
}

export const store = {
  get(key) { try { return localStorage.getItem(key); } catch { return null; } },
  set(key, value) {
    try { if (value === null) localStorage.removeItem(key); else localStorage.setItem(key, value); } catch { /* storage is off: the choice lasts until reload */ }
  },
};

// ---- toast ------------------------------------------------------------
let toastTimer;
export function toast(message, bad = false) {
  const el = $('toast');
  el.textContent = message;
  el.className = 'toast' + (bad ? ' bad' : '');
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, bad ? 6000 : 3500);
}
window.addEventListener('error', e => { if (e.message && !/ResizeObserver/.test(e.message)) toast('Something broke on this page: ' + e.message, true); });
window.addEventListener('unhandledrejection', e => toast('Something broke on this page: ' + (e.reason?.message || e.reason), true));

// ---- popovers: <button data-menu="id"> opens <div class="popover" id> ----
const EDGE = 12;
let opened = null;
function place() {
  const {button, panel} = opened;
  const r = button.getBoundingClientRect();
  const below = innerHeight - r.bottom - EDGE - 8, above = r.top - EDGE - 8;
  panel.style.maxHeight = '';
  const wanted = Math.min(panel.scrollHeight, 520);
  const down = below >= wanted || below >= above;
  panel.style.maxHeight = Math.min(520, down ? below : above) + 'px';
  const left = button.dataset.align === 'end' ? r.right - panel.offsetWidth : r.left;
  panel.style.left = Math.max(EDGE, Math.min(innerWidth - panel.offsetWidth - EDGE, left)) + 'px';
  panel.style.top = (down ? r.bottom + 8 : r.top - panel.offsetHeight - 8) + 'px';
}
export function closeMenu(refocus = false) {
  if (!opened) return;
  const {button, panel} = opened;
  opened = null;
  panel.hidden = true;
  button.setAttribute('aria-expanded', 'false');
  if (refocus) button.focus();
}
export function openMenu(button, panel = $(button.dataset.menu)) {
  closeMenu();
  opened = {button, panel};
  panel.dispatchEvent(new CustomEvent('menu:open'));
  panel.hidden = false;
  button.setAttribute('aria-expanded', 'true');
  place();
  (panel.querySelector('input') || panel.querySelector('.item:not(:disabled):not([hidden])'))?.focus({preventScroll: true});
}
export const menuIsOpen = panel => opened?.panel === panel;
document.addEventListener('click', e => {
  const button = e.target.closest('[data-menu]');
  if (button) {
    if (opened?.button === button) closeMenu(); else openMenu(button);
    return;
  }
  if (!opened || e.target.closest('[data-keep]')) return;
  const inside = opened.panel.contains(e.target);
  if (!inside || e.target.closest('.item')) closeMenu(inside);
});
document.addEventListener('keydown', e => {
  if (!opened) return;
  if (e.key === 'Escape') { e.preventDefault(); e.stopImmediatePropagation(); closeMenu(true); return; }
  if (e.key === 'Tab') { closeMenu(true); return; }
  if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
  const items = [...opened.panel.querySelectorAll('input, .item:not(:disabled)')].filter(x => x.offsetParent);
  if (!items.length) return;
  e.preventDefault();
  const at = items.indexOf(document.activeElement);
  items[(at + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length].focus();
});
window.addEventListener('resize', () => { if (opened) place(); });

// ---- confirmation ------------------------------------------------------
export function confirmDialog({title, text, action}) {
  const box = $('confirm');
  box.querySelector('h2').textContent = title;
  box.querySelector('p').textContent = text;
  box.querySelector('[value=yes]').textContent = action;
  box.returnValue = '';
  box.showModal();
  return new Promise(done => box.addEventListener('close', () => done(box.returnValue === 'yes'), {once: true}));
}

export function growing(textarea, max = 200) {
  const fit = () => { textarea.style.height = 'auto'; textarea.style.height = Math.min(textarea.scrollHeight, max) + 'px'; };
  textarea.addEventListener('input', fit);
  return fit;
}

// ---- the native window: the top bar drags it ---------------------------
const native = window.webkit?.messageHandlers?.waypostWindow;
if (native) {
  const empty = e => e.button === 0 && !e.target.closest('a, button, input');
  const bar = document.querySelector('.topbar');
  bar.addEventListener('mousedown', e => { if (empty(e) && e.detail === 1) native.postMessage('drag'); });
  bar.addEventListener('dblclick', e => { if (empty(e)) native.postMessage('zoom'); });
}
