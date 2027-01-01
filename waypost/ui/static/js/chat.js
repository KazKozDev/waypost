// The conversation: sending, streaming, and keeping it across tabs.
import { $, escapeHtml, growing, icon } from './core.js';
import { renderMarkdown } from './markdown.js';
import { onStatus, policyText, refreshStatus, spentText } from './status.js';
import { payloadContent, sentFilesHtml, takeFiles, wireFiles } from './chat-files.js';
import { journalFor, renderJournal, updateJournal, endJournal } from './moa-journal.js';
import { prepareMoA, failureReason, retryFields } from './moa.js';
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
const SESSION_KEY = moaPlan() ? 'waypost.moa.v1' : 'waypost.chat.v1';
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
    message.content.innerHTML = item.error ? failureHtml(item.error) : item.text ? answerHtml('', item.text, false) : EMPTY;
    if (item.moa?.stages) renderJournal(message.journal, item.moa.stages);
    message.meta.innerHTML = answerMeta(item);
    if (item === transcript.at(-1) && !item.text && item.moa) offerRetry(message, item.moa);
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
  return route ? '<div class="caption">Final answer · usage</div>' + route : '';
}
function addAssistant() {
  const row = document.createElement('div');
  row.className = 'message assistant';
  row.innerHTML = '<div class="answer md">' + CURSOR + '</div><div class="answer-meta"></div>';
  list.append(row);
  const content = row.firstChild, journal = document.createElement('div');
  if (moaPlan()) row.prepend(journal);
  return {content, journal, meta: row.lastChild};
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

async function routeLayer(fields, count, signal, update) {
  const response = await fetch('/v1/moa/layer?count=' + count, {
    method: 'POST', signal, body: JSON.stringify(fields), headers: {'Content-Type': 'application/json'},
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(errorText(body.detail || body.error || response.statusText));
  }
  for await (const event of serverEvents(response)) update(event);
}

async function draft(fields, signal) {
  const response = await fetch('/v1/chat/completions', {
    method: 'POST', signal, body: JSON.stringify(fields), headers: {'Content-Type': 'application/json', 'X-Waypost-Meta': '1'},
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(errorText(body.error || body.detail || response.statusText));
  }
  let text = '', model;
  for await (const chunk of serverEvents(response)) {
    if (chunk.error) throw new Error(errorText(chunk.error));
    if (chunk.router?.provider && chunk.router.model) model = chunk.router.provider + '/' + chunk.router.model;
    text += pickContent(chunk.choices?.[0]?.delta || {});
  }
  return {text: splitThink(text).answer, model};
}

async function streamInto(message, answer, signal) {
  const payload = {...requestFields(), messages: history.filter(m => m?.content), stream: true, stream_options: {include_usage: true}};
  const plan = moaPlan();
  const offset = answer.moa?.stages.at(-1).length || 0;
  if (offset) {
    Object.assign(payload, retryFields(payload.messages, answer.moa.stages));
  } else if (plan) {
    const stages = journalFor(plan);
    answer.moa = {stages};
    renderJournal(message.journal, stages);
    message.content.textContent = '';
    try {
      const result = await prepareMoA(plan, payload.messages, signal, draft, event => {
        const stick = follow();
        updateJournal(message.journal, stages, event);
        if (stick) toBottom();
      }, routeLayer);
      Object.assign(payload, result.fields);
      message.content.innerHTML = CURSOR;
    } catch (error) {
      if (signal.aborted) throw error;
      message.content.innerHTML = failureHtml(error.message.startsWith('No drafts') ? error.message : failureReason(error));
      return false;
    }
  }
  const url = plan ? '/v1/moa/aggregate' : searchActive() ? '/v1/chat/search' : '/v1/chat/completions';
  const response = await fetch(url, {
    method: 'POST', signal, body: JSON.stringify(payload),
    headers: {'Content-Type': 'application/json', Accept: 'text/event-stream, application/json', 'X-Waypost-Meta': '1'},
  });
  const refuse = (error, router) => {
    message.content.innerHTML = failureHtml(plan ? 'Final answer · ' + failureReason(errorText(error)) : errorText(error));
    // A refusal carries its route too: show who was tried and why.
    if (router) message.meta.innerHTML = routeHtml(router, null, true);
    return false;
  };
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    return refuse(body.error || body.detail || response.statusText, body.router);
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
      if (plan && chunk.object === 'waypost.aggregator') {
        const stages = answer.moa.stages, stick = follow();
        updateJournal(message.journal, stages, {...chunk, layer: stages.length, attempt: offset + chunk.attempt});
        if (chunk.failed) {
          cancelAnimationFrame(frame);
          frame = 0;
          answer.content = answer.reasoning = '';
          answer.router = answer.usage = null;
          message.content.innerHTML = CURSOR;
        }
        if (stick) toBottom();
        continue;
      }
      if (chunk.object === 'waypost.route') {
        answer.router = chunk.router;
        if (chunk.usage) answer.usage = chunk.usage;
        continue;
      }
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
  if (plan && (!answer.router || !answer.content.trim())) {
    message.content.innerHTML = failureHtml('No Tier L aggregator could finish. Your drafts are still available.');
    return false;
  }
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

  list.querySelector('.retry-editor')?.remove();
  await generate(addAssistant());
}

function offerRetry(message, moa) {
  if (!moa.stages?.at(-2)?.some(row => row.text)) return;
  const button = document.createElement('button');
  button.className = 'pill retry-editor';
  button.textContent = 'Retry aggregator only';
  button.onclick = () => {
    if (abort || transcript.at(-1)?.moa !== moa) return;
    transcript.pop();
    message.meta.replaceChildren();
    message.content.innerHTML = CURSOR;
    generate(message, moa);
  };
  message.meta.append(button);
}

async function generate(message, moa) {
  const controller = new AbortController();
  const answer = {moa, content: '', reasoning: '', router: null, usage: null};
  toBottom();
  abort = controller;
  setGenerating(true);
  try {
    if (!await streamInto(message, answer, controller.signal)) return;
    const stick = follow();
    message.content.innerHTML = answer.content || answer.reasoning ? answerHtml(answer.reasoning, answer.content, false) : EMPTY;
    endJournal(message.journal, answer.moa?.stages, answer.content.trim() ? 'Ready' : 'Failed', answer.router);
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
    endJournal(message.journal, answer.moa?.stages, controller.signal.aborted ? 'Stopped' : 'Failed');
    if (abort === controller) {
      if (answer.moa && transcript.at(-1)?.role === 'user') {
        transcript.push({role: 'assistant', error: message.content.textContent, moa: answer.moa});
        saveSession();
        offerRetry(message, answer.moa);
      }
      abort = null;
      setGenerating(false);
    }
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
