// Attached files: reading, the tray above the input, and how they travel
// inside the message (text files as fenced text, images as data URLs).
import { $, escapeHtml, icon } from './core.js';

const MAX_TEXT_BYTES = 10 * 1024 * 1024;
let attached = [];

export function formatBytes(bytes) {
  if (!bytes) return '0 B';
  if (bytes < 1024) return bytes + ' B';
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

export function addFiles(files) {
  for (const file of files) {
    const item = {name: file.name, size: file.size, type: file.type, file, isImage: file.type.startsWith('image/'), dataUrl: null, textContent: null};
    attached = [...attached, item];
    if (!item.isImage && file.size >= MAX_TEXT_BYTES) continue;
    const reader = new FileReader();
    reader.onload = () => { item[item.isImage ? 'dataUrl' : 'textContent'] = reader.result; renderTray(); };
    if (item.isImage) reader.readAsDataURL(file); else reader.readAsText(file);
  }
  renderTray();
}
export const attachedFiles = () => attached;
export function takeFiles() {
  const taken = attached;
  attached = [];
  renderTray();
  return taken;
}
const chip = (a, rest, cls = '') => '<span class="attachment ' + cls + '" title="' + escapeHtml(a.name) + '">' + rest +
  '<span class="name">' + escapeHtml(a.name) + '</span><span class="size">' + formatBytes(a.size) + '</span>';

function renderTray() {
  const tray = $('attachments-tray');
  tray.hidden = !attached.length;
  tray.innerHTML = attached.map((a, i) => chip(a, a.dataUrl ? '<img src="' + a.dataUrl + '" alt="">' : '') +
    '<button type="button" data-remove="' + i + '" aria-label="Remove ' + escapeHtml(a.name) + '">' + icon('close') + '</button></span>').join('');
}
export const sentFilesHtml = files => (files || []).map(a => a.isImage && a.dataUrl
  ? '<img src="' + a.dataUrl + '" class="sent-image" alt="' + escapeHtml(a.name) + '">' : chip(a, '', 'sent') + '</span>').join('');

// For the swarm the files go as they are: its agents open them themselves.
const readBase64 = file => new Promise((resolve, reject) => {
  const reader = new FileReader();
  reader.onload = () => resolve(reader.result.slice(reader.result.indexOf(',') + 1));
  reader.onerror = () => reject(new Error(file.name + ' could not be read.'));
  reader.readAsDataURL(file);
});
export const encodeFiles = files => Promise.all(files.map(async a => ({name: a.name, data: a.size ? await readBase64(a.file) : ''})));
export const fileChipsHtml = files => files.map(a => chip(a, '', 'sent') + '</span>').join('');

export function payloadContent(text, files) {
  const texts = files.filter(a => !a.isImage && a.textContent).map(a => {
    const ext = (a.name.split('.').pop() || '').toLowerCase();
    return '[Attached File: ' + a.name + ' (' + formatBytes(a.size) + ')]\n```' + ext + '\n' + a.textContent + '\n```';
  });
  const message = [text, ...texts].filter(Boolean).join('\n\n');
  const images = files.filter(a => a.isImage && a.dataUrl);
  if (!images.length) return message;
  return [...(message ? [{type: 'text', text: message}] : []), ...images.map(a => ({type: 'image_url', image_url: {url: a.dataUrl}}))];
}

export function wireFiles(area) {
  const input = $('file-input'), overlay = $('drag-drop-overlay');
  $('btn-attach').addEventListener('click', () => input.click());
  input.addEventListener('change', () => { addFiles([...input.files]); input.value = ''; });
  $('attachments-tray').addEventListener('click', e => {
    const button = e.target.closest('[data-remove]');
    if (!button) return;
    attached = attached.filter((_, i) => i !== Number(button.dataset.remove));
    renderTray();
  });
  area.addEventListener('dragover', e => { e.preventDefault(); overlay.hidden = false; });
  area.addEventListener('dragleave', e => { if (!area.contains(e.relatedTarget)) overlay.hidden = true; });
  area.addEventListener('drop', e => {
    e.preventDefault();
    overlay.hidden = true;
    if (e.dataTransfer?.files?.length) addFiles([...e.dataTransfer.files]);
  });
  window.addEventListener('paste', e => { if (e.clipboardData?.files?.length) addFiles([...e.clipboardData.files]); });
}
