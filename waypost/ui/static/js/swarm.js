// The Swarm page: which task is open, its state, its controls and views.
import { $, api, closeMenu, confirmDialog, escapeHtml, growing, store } from './core.js';
import { attachedFiles, encodeFiles, fileChipsHtml, takeFiles, wireFiles } from './chat-files.js';
import { counts, exchangeEvent, resetExchanges } from './swarm-exchanges.js';
import { addBubble, renderEvents, resetJournal, resultShown, toolsText } from './swarm-journal.js';
import { taskState } from './swarm-names.js';
import { AGENT_STATUS, renderAgent, renderBoard, renderTasks } from './swarm-views.js';

const RUN_KEY = 'waypost-swarm-run', PANEL_KEY = 'waypost.swarm.panel';
const EVENT_PAGE = 100, NEAR_BOTTOM_PX = 160, WIDE = matchMedia('(min-width: 960px)');
const STATUS = {starting: ['Starting', 'warn'], running: ['Running', 'ok'], paused: ['Paused', 'warn'], interrupted: ['Interrupted', 'warn'],
  completed: ['Completed', 'ok'], partial: ['Partial result', 'warn'], failed: ['Failed', 'bad'], needs_attention: ['Needs input', 'warn'],
  budget_exhausted: ['Budget used up', 'warn'], idle: ['Idle', '']};
// Why a run ended, said in words; anything else is shown as the engine wrote it.
const REASONS = {rejected: 'The checker did not accept the result.', time_limit: 'The time limit was reached.', legacy_unverified: 'An older run: its result was never verified.',
  verification_unavailable: 'The result could not be verified.', blocked: 'The work is blocked.', pending: 'The review did not finish.'};
const RESUMABLE = new Set(['interrupted', 'failed', 'needs_attention']);

let runId = store.get(RUN_KEY) || '', run = null, runs = [];
let offset = 0, polling = false, sending = false, shownPosts = new Set(), logLines = 0;

// ---- views, kept in the address so Back works ----
const VIEWS = {journal: 'Journal', board: 'Shared board', peer: 'Agent exchanges', review: 'Result reviews', tasks: 'Task progress', log: 'Activity log'};
function currentView() {
  const hash = location.hash.slice(1);
  if (hash.startsWith('agent:')) return {name: 'agent', agent: decodeURIComponent(hash.slice(6))};
  return {name: VIEWS[hash] ? hash : 'journal'};
}
const taskText = () => run?.task || runs.find(r => r.id === runId)?.task || '';
function drawView() {
  const {name, agent} = currentView(), title = $('title');
  for (const key of ['board', 'peer', 'review', 'tasks', 'log', 'agent']) $(key + '-view').hidden = key !== name;
  $('journal').hidden = name !== 'journal';
  $('back').hidden = name === 'journal';
  const text = name === 'journal' ? taskText() : name === 'agent' ? '@' + agent : VIEWS[name];
  if (title.textContent !== text) { title.textContent = text; title.classList.remove('whole'); }
  title.classList.toggle('long', title.classList.contains('whole') || title.scrollHeight > title.clientHeight + 2);
  title.title = title.classList.contains('long') ? 'Show the whole task' : '';
  if (name === 'agent') renderAgent(run?.agents_detail?.find(a => a.name === agent), agent);
  const files = name === 'journal' ? run?.attachments || [] : [];
  $('task-files').hidden = !files.length;
  $('task-files').innerHTML = fileChipsHtml(files);
  drawNotice();
  drawSide();
}
function drawNotice() {
  const text = currentView().name === 'journal' && run?.error && !run.running ? REASONS[run.error] || run.error : '';
  $('notice').hidden = !text;
  $('notice').textContent = text;
}

// ---- side panel ----
let sideHtml = '';
function drawSide() {
  if (!run) return;
  const {name, agent} = currentView(), hive = run.engine === 'hive', tasks = run.tasks || [], agents = run.agents_detail || [];
  const row = (hash, label, count, sub = '', cls = '') => '<a class="row" href="#' + hash + '"' + ((name === 'agent' ? 'agent:' + encodeURIComponent(agent) : name) === hash ? ' aria-current="page"' : '') +
    (sub ? ' title="' + escapeHtml(sub) + '"' : '') + '><span>' + escapeHtml(label) + (sub ? '<small>' + escapeHtml(sub) + '</small>' : '') + '</span><small class="' + cls + '">' + escapeHtml(count) + '</small></a>';
  const done = tasks.filter(t => taskState(t)[0] === 'done').length;
  const html = row('journal', 'Journal', '') +
    agents.map(a => row('agent:' + encodeURIComponent(a.name), a.name, AGENT_STATUS[a.status] || a.status || '', a.model && a.model !== 'auto' ? a.model : 'Model: automatic', escapeHtml(a.status || ''))).join('') +
    '<hr>' + row('board', VIEWS.board, String(run.board_total ?? run.board?.length ?? 0)) +
    (tasks.length ? row('tasks', VIEWS.tasks, done + '/' + tasks.length) : '') +
    (hive ? row('log', VIEWS.log, '') : row('peer', VIEWS.peer, String(counts.peer)) + row('review', VIEWS.review, String(counts.review)));
  if (html !== sideHtml) {
    const focused = $('side-nav').contains(document.activeElement) ? document.activeElement.getAttribute('href') : '';
    $('side-nav').innerHTML = sideHtml = html;
    if (focused) $('side-nav').querySelector('[href="' + CSS.escape(focused) + '"], [href="' + focused + '"]')?.focus();
  }
  $('side-title').textContent = hive ? 'Agents' : 'Progress';
  const max = run.max_agents || 5;
  $('add-agent').hidden = !hive || agents.length >= max || !$('add-form').hidden;
  $('agent-count').textContent = agents.length + ' of ' + max;
  const c = run.collective;
  $('run-meta').textContent = [run.phase, (run.calls || 0) + (hive ? ' messages' : ' model calls'), c && 'last group ' + c.size + ' of ' + c.width + ': ' + (c.families || []).filter(Boolean).join(', ') + (c.reason ? ' (' + c.reason + ')' : '')].filter(Boolean).join(' · ');
}
const narrow = () => !WIDE.matches;
function setPanel(open, remember = true) {
  $('side').hidden = !open || !runId;
  $('panel-button').setAttribute('aria-expanded', String(!$('side').hidden));
  // Over the journal it is a drawer: only the wide layout remembers it.
  if (remember && !narrow()) store.set(PANEL_KEY, open ? 'open' : 'closed');
}
const panelDefault = () => !narrow() && store.get(PANEL_KEY) !== 'closed';
$('panel-button').addEventListener('click', () => { setPanel($('side').hidden); if (narrow() && !$('side').hidden) $('side-close').focus(); });
$('side-close').addEventListener('click', () => { setPanel(false); $('panel-button').focus(); });
$('side-nav').addEventListener('click', e => { if (narrow() && e.target.closest('a')) setPanel(false); });
// The drawer closes on a click beside it.
$('swarm').addEventListener('pointerdown', e => { if (narrow() && !$('side').hidden && !e.target.closest('#side, #panel-button')) setPanel(false); });
WIDE.addEventListener('change', () => setPanel(panelDefault(), false));
$('back').addEventListener('click', () => { location.hash = 'journal'; });
$('title').addEventListener('click', () => { if ($('title').classList.contains('long')) $('title').classList.toggle('whole'); });

// ---- state of the run ----
function applyStatus(s, fullBoard) {
  run = s;
  const [label, tone] = STATUS[s.status] || [s.status || 'Unknown', ''];
  const working = (s.agents_detail || []).filter(a => a.status === 'working').length;
  $('run-dot').className = 'dot ' + tone;
  $('run-state').textContent = label + (s.running && working ? ' · ' + working + ' working' : '');
  const hive = s.engine === 'hive';
  // Only what can be done now: Hive has no pause, it is stopped or running.
  $('pause-button').hidden = hive || !s.running || s.paused;
  $('resume-button').hidden = hive || !(s.paused || RESUMABLE.has(s.status));
  $('interrupt-button').hidden = !s.running;
  if (hive) { if ((s.board || []).length >= (s.board_total ?? 0)) renderHiveJournal(s.board || []); }
  else if (['completed', 'partial'].includes(s.status) && s.draft && !resultShown(s.round) && !draftShown) { draftShown = true; addBubble('Swarm result', s.draft, 'result'); }
  if (fullBoard || (s.board || []).length >= (s.board_total ?? 0)) renderBoard(s.board);
  renderTasks(s.tasks);
  drawLive(s);
  drawView();
}
let draftShown = false;
// A Hive journal is what the agents said to each other; its process log
// has its own view.
function renderHiveJournal(board) {
  for (const post of board) {
    const key = post.entry_id || post.id;
    if (shownPosts.has(key)) continue;
    shownPosts.add(key);
    const [from, to] = String(post.author || '').split(' → '), mine = from === 'coordinator' && post.kind === 'post';
    if (post.kind === 'result') { addBubble('Answer', post.text, 'result', {time: post.ts, note: 'written by ' + from}); continue; }
    // The assignment is for the agent; the reader needs who joined and as whom.
    if (post.kind === 'brief') { addBubble(to?.replace('@', '') || from, /^\[Role: (.*)\]/.exec(post.text)?.[1] || post.text, 'agent', {time: post.ts, note: 'joined'}); continue; }
    addBubble(mine ? 'You' : from, post.text, mine ? 'user' : 'agent',
      {time: post.ts, note: [toolsText(post.tools), to && 'to ' + to.replaceAll('@', ''), {done: 'finished', system: 'system'}[post.kind]].filter(Boolean).join(' · ')});
  }
}
// The last tool call in the log: what the agent at work is doing now.
const TOOL_LINE = /@(\S+): tool (\w+)\((.*)\)$/;
let lastTool = null;
function renderLog(events) {
  const call = events.map(e => TOOL_LINE.exec(e.text)).filter(Boolean).at(-1);
  if (call) lastTool = {agent: call[1], name: call[2], about: (/"(?:query|url|path)": "((?:[^"\\]|\\.)*)/.exec(call[3])?.[1] || '').replaceAll('\\"', '"')};
  const view = $('log-view');
  if (!logLines && !events.length) { view.innerHTML = '<p class="nothing">No activity yet.</p>'; return; }
  if (!logLines) view.innerHTML = '<div class="raw-log"></div>';
  logLines += events.length;
  view.firstChild.append(events.map(e => e.text + '\n').join(''));
}
function drawLive(s) {
  let line = $('live');
  if (!s.running) { line?.remove(); return; }
  if (!line) { line = document.createElement('div'); line.id = 'live'; line.className = 'live'; line.innerHTML = '<i></i><span></span>'; }
  const names = (s.agents_detail || []).filter(a => a.status === 'working').map(a => a.name);
  const active = (s.tasks || []).filter(t => ['working', 'checking'].includes(taskState(t)[0])).length;
  line.lastChild.textContent = names.length ? names.join(', ') + (names.length === 1 ? ' is working' : ' are working') : active ? active + (active === 1 ? ' task in progress' : ' tasks in progress') : 'Working';
  if (lastTool && names.includes(lastTool.agent)) line.lastChild.textContent += ' · ' + lastTool.agent + ' ' + toolsText([lastTool.name]) + (lastTool.about ? ': ' + lastTool.about : '');
  $('journal').append(line);
}

const view = $('view');
let pollFailed = false;
const atEnd = () => view.scrollHeight - view.scrollTop - view.clientHeight < NEAR_BOTTOM_PX;
async function poll() {
  if (polling || !runId) return;
  polling = true;
  const id = runId, fullBoard = !run || run.engine === 'hive' || currentView().name === 'board', path = '/v1/swarm/runs/' + id;
  try {
    const first = offset === 0, status = await api(path + (fullBoard ? '?full_board=true' : ''));
    const batch = [];
    // A long journal comes in pages: read them all, then draw once.
    for (;;) {
      const page = await api(path + '/events?offset=' + offset);
      if (id !== runId) return;
      batch.push(...page.events);
      offset = page.next_offset;
      if (page.events.length < EVENT_PAGE) break;
    }
    const stick = currentView().name === 'journal' && (first || atEnd());
    if (status.engine === 'hive') renderLog(batch.filter(e => e.event === 'hive_log'));
    else { batch.forEach(exchangeEvent); renderEvents(batch); }
    applyStatus(status, fullBoard);
    if (stick) view.scrollTop = view.scrollHeight;
    if (pollFailed) { pollFailed = false; showError(''); }
  } catch (err) {
    if (id === runId) { pollFailed = true; showError('The swarm could not be read: ' + err.message); }
  } finally {
    polling = false;
    if (id !== runId || (run?.engine === 'hive' && !fullBoard)) poll();
  }
}

// ---- opening a task ----
function openRun(id) {
  runId = id;
  run = null;
  offset = 0; logLines = 0; lastTool = null; shownPosts = new Set(); draftShown = false; sideHtml = '';
  store.set(RUN_KEY, id || null);
  closeMenu();
  resetJournal();
  resetExchanges();
  renderLog([]);
  renderBoard([]);
  renderTasks([]);
  showError('');
  $('swarm').classList.toggle('is-start', !id);
  $('run-controls').hidden = !id;
  $('run-state').textContent = 'Opening';
  $('run-dot').className = 'dot';
  $('side-nav').replaceChildren();
  $('add-form').hidden = true;
  $('message').placeholder = id ? 'Send a follow-up…' : 'Describe a task…';
  setPanel(Boolean(id) && panelDefault(), false);
  drawView();
  if (id) poll();
}
function startNew() {
  if (location.hash) history.replaceState(null, '', location.pathname);
  openRun('');
  $('message').focus();
}
function pick(id) {
  if (location.hash) history.replaceState(null, '', location.pathname);
  openRun(id);
}

// ---- history ----
function drawHistory() {
  const wanted = $('history-filter').value.trim().toLowerCase();
  $('history-filter').hidden = runs.length < 8;
  const shown = runs.filter(r => (r.task || '').toLowerCase().includes(wanted));
  $('history-list').innerHTML = shown.map(r => {
    const [label, tone] = STATUS[r.status] || [r.status, ''];
    return '<button class="item past" type="button" data-run="' + escapeHtml(r.id) + '" title="' + escapeHtml((r.task || '').slice(0, 400)) + '"><i class="dot ' + tone + '"></i><span><span class="what">' + escapeHtml((r.task || 'Untitled').slice(0, 200)) + '</span><small>' + escapeHtml(label) +
      (r.id === runId ? ' · open now' : '') + '</small></span></button>';
  }).join('') || (wanted ? '<div class="group">No task matches.</div>' : '');
}
$('history-menu').addEventListener('menu:open', () => { $('history-filter').value = ''; drawHistory(); });
$('history-filter').addEventListener('input', drawHistory);
$('history-list').addEventListener('click', e => { const item = e.target.closest('[data-run]'); if (item && item.dataset.run !== runId) pick(item.dataset.run); });
async function refreshRuns() {
  runs = (await api('/v1/swarm/runs')).runs;
  $('history-button').hidden = !runs.length;
}

// ---- writing to the swarm ----
function showError(message) { $('composer-error').textContent = message; $('composer-error').hidden = !message; }
const fit = growing($('message'), 180);
async function send() {
  const text = $('message').value.trim();
  if (sending) return;
  const picked = attachedFiles();
  if (!text) { if (picked.length) showError('Say what to do with the files.'); return; }
  sending = true;
  $('send-button').disabled = true;
  showError('');
  try {
    const files = picked.length ? {files: await encodeFiles(picked)} : {};
    if (runId) await api('/v1/swarm/runs/' + runId + '/messages', {json: {text, ...files}});
    else {
      const created = await api('/v1/swarm/runs', {json: {task: text, engine: 'hive', ...files}});
      openRun(created.id);
      refreshRuns().catch(() => { /* the list refreshes again soon */ });
    }
    takeFiles();
    $('message').value = '';
    fit();
    view.scrollTop = view.scrollHeight;
    poll();
  } catch (err) { showError(err.message); } finally { sending = false; $('send-button').disabled = false; }
}
wireFiles($('swarm'));
$('send-button').addEventListener('click', send);
$('message').addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); } });

// ---- controls ----
async function control(action) {
  try { await api('/v1/swarm/runs/' + runId + '/' + action, {method: 'POST'}); await poll(); } catch (err) { showError(err.message); }
}
$('pause-button').addEventListener('click', () => control('pause'));
$('resume-button').addEventListener('click', () => control('resume'));
$('interrupt-button').addEventListener('click', () => control('interrupt'));
$('new-button').addEventListener('click', startNew);
$('history-new').addEventListener('click', startNew);
$('delete-button').addEventListener('click', async () => {
  const id = runId, name = taskText();
  const agreed = await confirmDialog({title: 'Delete this task?', action: 'Delete',
    text: '“' + (name.length > 120 ? name.slice(0, 120) + '…' : name) + '”, its history and its files will be removed.'});
  if (!agreed) return;
  try { await api('/v1/swarm/runs/' + id, {method: 'DELETE'}); startNew(); await refreshRuns(); } catch (err) { showError(err.message); }
});
// ⌘K is the New task button: the running task goes on and stays in the list.
document.addEventListener('keydown', e => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); startNew(); }
  if (e.key === 'Escape' && narrow() && !$('side').hidden && !$('confirm').open) { setPanel(false); $('panel-button').focus(); }
});

// ---- adding an agent ----
function addForm(open) { $('add-form').hidden = !open; $('agent-role').value = ''; drawSide(); if (open) $('agent-role').focus(); }
$('add-agent').addEventListener('click', () => addForm(true));
$('add-cancel').addEventListener('click', () => addForm(false));
$('add-form').addEventListener('submit', async e => {
  e.preventDefault();
  const id = runId;
  $('add-submit').disabled = true;
  try {
    const state = await api('/v1/swarm/runs/' + id + '/agents', {json: {role: $('agent-role').value.trim() || undefined}});
    if (id !== runId) return;
    addForm(false);
    applyStatus(state, false);
    const added = state.agents_detail?.at(-1);
    if (added) location.hash = 'agent:' + encodeURIComponent(added.name);
    if (narrow()) setPanel(false);
  } catch (err) { showError(err.message); } finally { $('add-submit').disabled = false; }
});

window.addEventListener('hashchange', () => { drawView(); view.scrollTop = currentView().name === 'journal' ? view.scrollHeight : 0; poll(); });
refreshRuns().catch(err => showError(err.message)).then(() => {
  // Open what was open last; otherwise a running task, never an old one.
  if (runId && runs.length && !runs.some(r => r.id === runId)) runId = '';
  openRun(runId || runs.find(r => r.running)?.id || '');
});
setInterval(poll, 1500);
setInterval(() => refreshRuns().catch(() => { /* the next round tries again */ }), 12000);
