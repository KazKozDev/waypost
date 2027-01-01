// The views beside the journal: shared board, task progress, one agent.
import { $, escapeHtml } from './core.js';
import { renderMarkdown } from './markdown.js';
import { agentKey, boardKinds, boardStatuses, clock, taskState } from './swarm-names.js';

const nothing = text => '<p class="nothing">' + text + '</p>';
// Redrawing only on change keeps open sources open and text selected.
function draw(view, key, html) {
  if (view.dataset.drawn === key) return;
  view.dataset.drawn = key;
  const open = new Set([...view.querySelectorAll('details[open]')].map(d => d.dataset.key));
  view.innerHTML = html();
  for (const d of view.querySelectorAll('details')) if (open.has(d.dataset.key)) d.open = true;
}

// ---- board ----
function sourceHtml(post, source, i) {
  const files = Object.entries(source.artifact_hashes || {}).map(([path, hash]) => escapeHtml(path) + ' · ' + escapeHtml(hash)).join('<br>');
  const origin = files || (source.url ? '<a href="' + escapeHtml(/^https?:/i.test(source.url) ? source.url : '#') + '" target="_blank" rel="noopener noreferrer">' + escapeHtml(source.url) + '</a>' : '');
  return '<details data-key="' + escapeHtml(post.id + '-' + i) + '"><summary>' + (files ? 'Test result' : 'Source') + ' ' + (i + 1) + '</summary><blockquote>' + escapeHtml(source.content) + '</blockquote><div class="aside">' + origin + '</div></details>';
}
function postHtml(b) {
  const aside = html => html ? '<div class="aside">' + html + '</div>' : '';
  const reviewer = b.receipt?.checker || b.reviewer;
  const refs = (b.entry_ids || (b.reply_to ? [b.reply_to] : [])).map(id => '<button type="button" class="ref" data-post="' + escapeHtml(id) + '">Post ' + escapeHtml(id) + '</button>').join(' ');
  const notes = (b.comments || []).map(c => escapeHtml(c.author) + (c.to_task ? ' → ' + escapeHtml(c.to_task) : '') + ': ' + escapeHtml(c.text));
  const reasons = [b.reason, b.coverage, ...(b.findings || []), b.receipt?.decision?.reason].filter(Boolean).map(escapeHtml);
  const meta = [b.author, b.role && '→ ' + b.role + (b.responder ? ' · ' + b.responder : ''), b.status && (boardStatuses[b.status] || b.status), reviewer && 'checked by ' + agentKey(reviewer), b.auto && 'auto'].filter(Boolean).join(' · ');
  return '<article class="entry" id="post-' + escapeHtml(b.id) + '"><time>' + escapeHtml(b.ts ? clock(b.ts) : String(b.id)) + '</time><div><div class="from">' + escapeHtml(boardKinds[b.kind] || b.kind) +
    '<small>' + escapeHtml(meta) + '</small></div>' + aside(refs) + '<div class="text md">' + renderMarkdown(b.text) + '</div>' + [...reasons, ...notes].map(aside).join('') +
    (b.answer ? '<blockquote>' + escapeHtml(b.answer) + '</blockquote>' : '') + (b.sources || (b.source ? [b.source] : [])).map((s, i) => sourceHtml(b, s, i)).join('') + '</div></article>';
}
export function renderBoard(board = []) {
  draw($('board-view'), JSON.stringify(board), () => board.length ? [...board].reverse().map(postHtml).join('') : nothing('No posts yet.'));
}
$('board-view').addEventListener('click', e => {
  const button = e.target.closest('[data-post]');
  if (button) $('post-' + button.dataset.post)?.scrollIntoView({block: 'center', behavior: 'smooth'});
});

// ---- task progress ----
export function renderTasks(tasks = []) {
  draw($('tasks-view'), JSON.stringify(tasks), () => tasks.length ? tasks.map(t => {
    const [kind, text] = taskState(t);
    const meta = [t.id, t.kind, t.attempts > 1 && 'attempt ' + t.attempts, t.model, t.depends_on?.length && 'after ' + t.depends_on.join(', ')].filter(Boolean).join(' · ');
    return '<div class="task" style="padding-left:' + Math.min(t.depth || 0, 4) * 16 + 'px"><span class="state ' + kind + '">' + escapeHtml(text) + '</span><div><div class="goal" title="' + escapeHtml(t.goal) + '">' + escapeHtml(t.goal) +
      '</div><div class="aside">' + escapeHtml(meta) + '</div>' + (t.why ? '<div class="aside">' + escapeHtml(t.why) + '</div>' : '') + '</div></div>';
  }).join('') : nothing('No tasks yet.'));
}

// ---- one agent ----
export const AGENT_STATUS = {working: 'Working', idle: 'Idle', done: 'Done', blocked: 'Blocked', spent: 'Out of turns', exited: 'Stopped', closing: 'Finishing', starting: 'Starting'};
export function renderAgent(agent, name) {
  draw($('agent-view'), name + JSON.stringify(agent || null), () => {
    if (!agent) return nothing('@' + escapeHtml(name) + ' is not in this task.');
    const fact = (label, value, cls = '') => value ? '<dt>' + label + '</dt><dd class="' + cls + '">' + escapeHtml(value) + '</dd>' : '';
    const messages = [...(agent.messages || [])].reverse().map(m => '<article class="entry"><time>' + escapeHtml(clock(m.ts)) + '</time><div><div class="from">' + escapeHtml(m.from) + ' → ' +
      escapeHtml((m.to || []).join(', ') || 'all') + '<small>' + escapeHtml([m.id, m.kind !== 'post' && m.kind, m.auto && 'auto'].filter(Boolean).join(' · ')) + '</small></div><div class="text md">' + renderMarkdown(m.text) + '</div></div></article>').join('');
    return '<dl class="facts">' + fact('Status', AGENT_STATUS[agent.status] || agent.status) + fact('Role', agent.role) + fact('Model', agent.model || 'auto', 'mono') + fact('Turns', String(agent.turns || 0)) +
      fact('Queued', agent.queued?.join(', ')) + fact('Worktree', agent.worktree, 'mono') + '</dl>' + (messages || nothing('No messages yet.'));
  });
}
