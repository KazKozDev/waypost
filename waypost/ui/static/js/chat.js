// The conversation: sending, streaming, and keeping it across tabs.
import { $, escapeHtml, growing, icon } from './core.js';
import { renderMarkdown } from './markdown.js';
import { onStatus, policyText, refreshStatus, spentText } from './status.js';
import { payloadContent, sentFilesHtml, takeFiles, wireFiles } from './chat-files.js';
import { prepareMoA } from './moa.js';
import { moaPlan, requestFields, searchActive } from './chat-options.js';
import { routeClicks, routeHtml, searchLiveHtml } from './chat-route.js';

const chat = $('chat'), list = $('messages-list'), scroller = $('messages-container');
const input = $('chat-input'), sendButton = $('btn-send'), dock = $('dock');
const fit = growing(input, 180);
const CURSOR = '<span class="cursor"></span>';
const EMPTY = '<span class="faint">The model returned an empty answer.</span>';
const NEAR_BOTTOM_PX = 120;

let history = [], transcript = [], abort = null;

// ---- start screen and conversation share one input that travels ----
function setStarted(started, animate = true) {
  if (chat.classList.contains('is-start') !== started) return;
  const before = dock.getBoundingClientRect();
  chat.classList.toggle('is-start', !started);
  const shift = before.top - dock.getBoundingClientRect().top;
  if (!animate || !shift || matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  dock.animate([{transform: 'translateY(' + shift + 'px)'}, {transform: 'none'}], {duration: 260, easing: 'cubic-bezier(.2,.7,.2,1)'});
}
const follow = () => scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < NEAR_BOTTOM_PX;
const toBottom = () => { scroller.scrollTop = scroller.scrollHeight; };

// ---- the conversation survives a visit to another tab ----
// sessionStorage lets go of it when the window closes: a transcript should
// survive a tab switch, not outlive the session on disk.
const SESSION_KEY = 'waypost.chat.v1';
const withoutImages = m => !Array.isArray(m?.content) ? m
  : {role: m.role, content: m.content.filter(p => p?.type === 'text').map(p => p.text).join(' ')};
function saveSession() {
  try {
    sessionStorage.setItem(SESSION_KEY, JSON.stringify({history, transcript}));
  } catch {
    // Base64 images exhaust the quota quickly. Drop the pixels and keep the
    // words: losing a thumbnail beats losing the conversation.
    try {
      sessionStorage.setItem(SESSION_KEY, JSON.stringify({history: history.map(withoutImages),
        transcript: transcript.map(t => ({...t, attachments: (t.attachments || []).map(a => ({...a, dataUrl: null}))}))}));
    } catch { /* storage is off or still too small: carry on without it */ }
  }
}
function restoreSession() {
  let saved = null;
  try { saved = JSON.parse(sessionStorage.getItem(SESSION_KEY) || 'null'); } catch { return; }
  if (!saved?.transcript?.length) return;
  history = Array.isArray(saved.history) ? saved.history : [];
  transcript = saved.transcript;
  setStarted(true, false);
  for (const item of transcript) {
    if (item.role === 'user') { addUser(item.text || '', item.attachments); continue; }
    const message = addAssistant();
    message.content.innerHTML = item.text ? answerHtml('', item.text, false) : EMPTY;
    message.meta.innerHTML = answerMeta(item);
  }
  toBottom();
}

// ---- messages ----
function addUser(text, files) {
  const row = document.createElement('div');
  row.className = 'message user';
  row.innerHTML = sentFilesHtml(files) + escapeHtml(text);
  list.append(row);
}
function answerMeta({router, usage, moa}) {
  const route = routeHtml(router, usage);
  if (!moa) return route;
  const warning = moa.failed.length ? ' · ' + moa.failed.length + ' failed drafts' : '';
  return '<details class="caption"><summary>MoA · ' + moa.authors.length + ' × ' + moa.layers +
    ' + 1' + warning + (route ? ' · Final call stats below' : '') + '</summary>' +
    [...moa.authors, ...moa.failed].map(escapeHtml).join('<br>') + '</details>' + route;
}
function addAssistant() {
  const row = document.createElement('div');
  row.className = 'message assistant';
  row.innerHTML = '<div class="answer md">' + CURSOR + '</div><div class="answer-meta"></div>';
  list.append(row);
  return {content: row.firstChild, meta: row.lastChild};
}
function newChat() {
  abort?.abort();
  history = [];
  transcript = [];
  try { sessionStorage.removeItem(SESSION_KEY); } catch { /* storage is off */ }
  takeFiles();
  list.replaceChildren();
  setStarted(false);
  input.focus();
}

// ---- reading an answer ----
function extractText(obj) {
  if (!obj) return '';
  if (typeof obj === 'string') return obj;
  if (Array.isArray(obj)) return obj.map(extractText).join('');
  return extractText(obj.text || obj.content || obj.reason || obj.reasoning || obj.reasoning_content);
}
// Reasoning travels apart from the answer: in its own fields, or inline as
// <think>…</think> in the content.
const pickReasoning = d => extractText(d.reasoning_content || d.reasoning || d.reason);
const pickContent = d => d.content == null ? '' : extractText(d.content);
function splitThink(text) {
  const m = text.match(/^\s*<think>([\s\S]*?)(<\/think>|$)/);
  if (!m) return {think: '', answer: text};
  return {think: m[1], answer: m[2] ? text.slice(m[0].length) : ''};
}
function answerHtml(reasoning, content, streaming) {
  const split = splitThink(content), think = (reasoning + split.think).trim();
  // Open while the model is still thinking, folded once the answer starts.
  const box = think ? '<details class="thinking"' + (streaming && !split.answer.trim() ? ' open' : '') + '><summary>Thinking</summary><div>' + escapeHtml(think) + '</div></details>' : '';
  return box + renderMarkdown(split.answer);
}
const errorText = error => typeof error === 'string' ? error : error?.message || JSON.stringify(error);
const failureHtml = text => '<span class="failure">' + escapeHtml(text) + '</span>';

async function* serverEvents(response) {
  const reader = response.body.getReader(), decoder = new TextDecoder();
  let buffer = '';
  while (true) {
    const {value, done} = await reader.read();
    if (done) return;
    buffer += decoder.decode(value, {stream: true});
    const lines = buffer.split('\n');
    buffer = lines.pop() || '';
    for (const line of lines) {
      const data = line.trim().startsWith('data:') ? line.trim().slice(5).trim() : '';
      if (!data || data === '[DONE]') continue;
      try { yield JSON.parse(data); } catch { /* a broken chunk: the next one is whole */ }
    }
  }
}

function setGenerating(on) {
  sendButton.innerHTML = icon(on ? 'stop' : 'up');
  sendButton.title = on ? 'Stop' : 'Send (Enter)';
  sendButton.setAttribute('aria-label', on ? 'Stop' : 'Send');
}

async function draft(fields, signal) {
  const response = await fetch('/v1/chat/completions', {
    method: 'POST', signal, body: JSON.stringify(fields), headers: {'Content-Type': 'application/json'},
  });
  const body = await response.json();
  if (!response.ok || body.error) throw new Error(errorText(body.error || body.detail || response.statusText));
  return splitThink(pickContent(body.choices?.[0]?.message || {})).answer;
}

async function streamInto(message, answer, signal) {
  const payload = {...requestFields(), messages: history.filter(m => m?.content), stream: true, stream_options: {include_usage: true}};
  const plan = moaPlan();
  if (plan) {
    try {
      const result = await prepareMoA(plan, payload.messages, signal, draft, status => {
        message.content.textContent = status;
        if (follow()) toBottom();
      });
      Object.assign(payload, result.fields);
      answer.moa = {authors: plan.authors, layers: plan.layers, failed: result.failed};
    } catch (error) {
      if (signal.aborted) throw error;
      message.content.innerHTML = failureHtml('MoA · ' + error.message);
      return false;
    }
  }
  const response = await fetch(!plan && searchActive() ? '/v1/chat/search' : '/v1/chat/completions', {
    method: 'POST', signal, body: JSON.stringify(payload),
    headers: {'Content-Type': 'application/json', Accept: 'text/event-stream, application/json', 'X-Waypost-Meta': '1'},
  });
  const refuse = (error, router) => {
    message.content.innerHTML = failureHtml(errorText(error));
    // A refusal carries its route too: show who was tried and why.
    if (router) message.meta.innerHTML = routeHtml(router, null, true);
    return false;
  };
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    return refuse(body.error || response.statusText, body.router);
  }
  let frame = 0;
  const steps = [];
  const paint = () => {
    frame = 0;
    const stick = follow(), box = message.content.querySelector('.thinking'), folded = box && !box.open;
    message.content.innerHTML = answerHtml(answer.reasoning, answer.content, true) + CURSOR;
    // Respect a fold the reader made while it streamed.
    if (folded) message.content.querySelector('.thinking').open = false;
    if (stick) toBottom();
  };
  try {
    for await (const chunk of serverEvents(response)) {
      if (chunk.object === 'waypost.route') { answer.router = chunk.router; continue; }
      if (chunk.object === 'waypost.search') {
        const step = chunk.step || {};
        if (step.state === 'running') steps.push(step); else steps[steps.length - 1] = step;
        message.content.innerHTML = searchLiveHtml(steps) + CURSOR;
        toBottom();
        continue;
      }
      if (chunk.usage) answer.usage = chunk.usage;
      if (chunk.error) return refuse(chunk.error, chunk.router);
      const delta = chunk.choices?.[0]?.delta || {};
      const reasoning = pickReasoning(delta), content = pickContent(delta);
      answer.reasoning += reasoning;
      answer.content += content;
      if (chunk.router) answer.router = chunk.router;
      if ((reasoning || content) && !frame) frame = requestAnimationFrame(paint);
    }
  } finally { cancelAnimationFrame(frame); }
  return true;
}

async function send() {
  const text = input.value.trim();
  if (abort) return;
  const files = takeFiles();
  if (!text && !files.length) return;
  input.value = '';
  setStarted(true);
  fit();
  addUser(text, files);
  history = [...history, {role: 'user', content: payloadContent(text, files)}];
  transcript = [...transcript, {role: 'user', text, attachments: files}];
  saveSession();

  const message = addAssistant(), controller = new AbortController();
  const answer = {content: '', reasoning: '', router: null, usage: null};
  toBottom();
  abort = controller;
  setGenerating(true);
  try {
    if (!await streamInto(message, answer, controller.signal)) return;
    const stick = follow();
    message.content.innerHTML = answer.content || answer.reasoning ? answerHtml(answer.reasoning, answer.content, false) : EMPTY;
    message.meta.innerHTML = answerMeta(answer);
    if (stick) toBottom();
    const final = splitThink(answer.content).answer;
    if (final.trim()) history = [...history, {role: 'assistant', content: final}];
    transcript = [...transcript, {role: 'assistant', text: answer.content, router: answer.router, usage: answer.usage, moa: answer.moa}];
    saveSession();
    refreshStatus();  // spend and quota moved
  } catch (err) {
    message.content.innerHTML = err.name === 'AbortError'
      ? answerHtml(answer.reasoning, answer.content, false) + '<p class="faint caption">Stopped</p>'
      : failureHtml('Connection error: ' + err.message);
  } finally {
    if (abort === controller) { abort = null; setGenerating(false); }
  }
}

input.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); } });
document.addEventListener('keydown', e => { if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); newChat(); } });
sendButton.addEventListener('click', () => { if (abort) abort.abort(); else send(); });
$('new-chat').addEventListener('click', newChat);
onStatus(({sum}) => { $('hint').textContent = policyText(sum) + ' · ' + spentText(sum) + ' spent today'; });
wireFiles(chat);
routeClicks(list);
restoreSession();
