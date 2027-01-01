// The journal: every engine event as a person reads it. Results, plans and
// decisions stand on their own; requests, tool calls and retries between them
// fold into one "steps" line that keeps showing the latest.
import { $, escapeHtml, icon } from './core.js';
import { renderMarkdown } from './markdown.js';
import { BOARD_KINDS, agentKey, agentOf, clock } from './swarm-names.js';

const LONG_TEXT = 1400;
// Log events worth a line of their own.
const LANDMARKS = new Set(['mark_done', 'task_split', 'task_dead_end', 'verification_unavailable', 'verify_unavailable', 'swarm_done',
  'request_done', 'coordinator_finish', 'autonomous_finish', 'router_unreachable', 'waiting_for_models', 'run_stopped',
  'paused', 'resumed', 'replan', 'interrupt_requested', 'pause_requested', 'resume_requested']);
const TROUBLE = new Set(['llm_error', 'model_call_failed', 'invalid_output', 'worker_stuck', 'judge_failed', 'debate_speaker_failed']);

// Rows are built off the page and land in one go: replaying a thousand
// events must not lay the page out a thousand times.
let sink = null, steps = null, current = null, finalRound = null;
export const resultShown = round => finalRound === round;
export function resetJournal() {
  $('journal').replaceChildren();
  sink = null; steps = null; current = null; finalRound = null;
}
function append(row) { (sink || $('journal')).append(row); }

export function addBubble(role, text, type = 'agent', {time = current?.time, note = ''} = {}) {
  steps = null;
  const row = document.createElement('article');
  row.className = 'entry ' + ({user: 'mine', result: 'result', bad: 'bad'}[type] || '');
  const body = type === 'user' ? escapeHtml(text) : renderMarkdown(text), long = String(text ?? '').length > LONG_TEXT && type !== 'result';
  row.innerHTML = '<time>' + escapeHtml(clock(time)) + '</time><div><div class="from">' + escapeHtml(role) + (note ? '<small>' + escapeHtml(note) + '</small>' : '') + '</div>' +
    (body ? '<div class="text ' + (type === 'user' ? 'plain' : 'md') + (long ? ' clip' : '') + '">' + body + '</div>' : '') +
    (long ? '<button class="more" type="button">Show all</button>' : '') + '</div>';
  append(row);
}
$('view').addEventListener('click', e => {
  const button = e.target.closest('.more');
  if (!button) return;
  const clipped = button.previousElementSibling.classList.toggle('clip');
  button.textContent = clipped ? 'Show all' : 'Show less';
});

function addStep(html, label, detail) {
  if (!steps) {
    const box = document.createElement('details');
    box.className = 'steps';
    box.innerHTML = '<summary><time></time><span class="count"></span><span class="latest"></span>' + icon('down', 'small') + '</summary><div class="steps-list"></div>';
    append(box);
    steps = {box, count: 0, trouble: 0};
  }
  const row = document.createElement('div');
  row.className = 'log';
  row.innerHTML = '<time>' + escapeHtml(clock(current?.time)) + '</time><div><b>' + escapeHtml(label) + '</b> ' + html + '</div>';
  steps.box.lastChild.append(row);
  steps.count++;
  if (TROUBLE.has(current?.event)) steps.trouble++;
  const [time, count, latest] = steps.box.firstChild.children;
  time.textContent = clock(current?.time);
  count.innerHTML = steps.count + (steps.count === 1 ? ' step' : ' steps') + (steps.trouble ? ' · <span class="trouble">' + steps.trouble + ' retried</span>' : '');
  latest.textContent = label + (detail ? ' · ' + detail : '');
}
function addLog(time, label, detail) {
  if (LANDMARKS.has(current?.event)) return addBubble(label, '', current.event === 'task_dead_end' ? 'bad' : 'agent', {time, note: detail});
  addStep('<span class="detail">' + escapeHtml(detail) + '</span>', label, detail);
}
function needsText(n){
  // What the agent's role asked the router for (swarm/roles.py).
  if(!n||!n.tier_hint)return '';
  return ' · needs '+(n.task_class?n.task_class+', ':'')+'tier '+n.tier_hint+(n.thinking_mode?', thinking':'');
}
// A tool's answer as a person reads it: what happened in one line, the
// pages it found, a short preview; the raw answer stays one click away.
const TOOL_NAMES={web_search:'searched the web',fetch_url:'opened a page',read_file:'read a file',write_file:'wrote a file',
  list_files:'looked at files',run_python:'ran code',run_artifact:'ran the result',read_observation:'re-read a result',
  read_task_result:'read a task result',read_board_source:'read a board source',look_at_image:'looked at a picture',board_post:'posted to the board'};
// "searched the web ×2, opened a page": what stands behind an agent's message.
export const toolsText = names => Object.entries((names || []).reduce((all, n) => ({...all, [n]: (all[n] || 0) + 1}), {}))
  .map(([n, count]) => (TOOL_NAMES[n] || n) + (count > 1 ? ' ×' + count : '')).join(', ');
function addToolLog(e, agent) {
  const v = e.view;
  let html = '<span class="detail">' + escapeHtml(v.summary || '') + '</span>';
  if (v.links?.length) html += '<ol>' + v.links.map(l => '<li><a href="' + escapeHtml(/^https?:/i.test(l.url) ? l.url : '#') + '" target="_blank" rel="noopener noreferrer" title="' + escapeHtml(l.url) + '">' +
    escapeHtml(l.title || l.url) + '</a>' + (l.host ? '<span>' + escapeHtml(l.host) + '</span>' : '') + (l.note ? '<div>' + escapeHtml(l.note) + '</div>' : '') + '</li>').join('') + '</ol>';
  if (v.preview) html += '<pre>' + escapeHtml(v.preview) + '</pre>';
  if (e.observation) html += '<details><summary>Raw answer</summary><pre>' + escapeHtml(e.observation) + '</pre></details>';
  addStep(html, agent + ' · ' + (TOOL_NAMES[e.tool] || e.tool || 'result'), v.summary);
}
const secs = e => e.seconds != null ? ' · ' + e.seconds + ' s' : '';
const ladder = e => { const p = e.router?.fallback_path || []; return p.length > 1 ? ' · tried: ' + p.join(' → ') : ''; };
function eventView(e){
  const kind=e.event||'';const task=e.task||e.role||'';
  if(kind==='user_task')return;  // it is the title of the page
  if(kind==='user_message_queued')return addBubble('You · follow-up',e.text,'user');
  if(kind==='plan')return addBubble('Swarm plan', (e.plan?.tasks||[]).map((t,i)=>(i+1)+'. '+t.role+' — '+t.instruction).join('\n'), 'monitor');
  if(kind==='progress_assessment')return addBubble('Progress agent · '+e.action,e.reason+(e.guidance?'\n'+e.guidance:''),'monitor');
  if(kind==='task_done')return addLog(e.time,'Finished · '+agentKey(task),e.role||'');
  if(kind==='tool_started')return addLog(e.time,agentKey(task)+' · '+e.tool, e.arguments?.path||e.arguments?.code?.slice(0,100)||'');
  if(kind==='tool_finished')return e.view?addToolLog(e,agentKey(task)):addLog(e.time,agentKey(task)+' · result',e.observation||'');
  if(kind==='llm_request')return addLog(e.time,'Request · '+agentOf(e),'waiting for the model…');
  if(kind==='llm_response')return addLog(e.time,'Response · '+agentOf(e),(e.router?.provider||'')+' / '+(e.router?.model||'')+secs(e)+ladder(e));
  if(kind==='llm_error')return addLog(e.time,'Error · '+agentOf(e),(e.status?e.status+' · ':'')+(e.error||'')+secs(e)+ladder(e));
  if(kind==='invalid_output')return addLog(e.time,'Fixing the response · '+agentKey(task),e.error||'Invalid format');
  if(kind==='task_posted')return addLog(e.time,'Board · needed '+e.task,(e.goal||'')+(e.depends_on?.length?' · after: '+e.depends_on.join(', '):''));
  if(kind==='task_claimed')return addLog(e.time,'Claimed · '+e.task,(e.work_kind||'')+(e.attempt>1?' · attempt '+e.attempt:'')+needsText(e.needs));
  if(kind==='mark_done')return addLog(e.time,'Done · '+e.task,(e.verified?'✓ verified'+(e.work_kind==='build'?' by running':''):'')+(e.files?.length?' · '+e.files.join(', '):''));
  if(kind==='task_split')return addLog(e.time,'Split · '+e.task,'subtasks: '+(e.children||[]).join(', '));
  if(kind==='task_dead_end')return addLog(e.time,'Dead end · '+e.task,e.reason||'');
  if(kind==='verified')return addLog(e.time,'Verified · '+e.task,'confirmed by an independent agent ('+(e.work_kind||'')+')');
  if(kind==='verify_failed')return addBubble('Verification failed · '+e.task,(e.problems||[]).map(p=>'- '+p).join('\n'),'monitor');
  if(kind==='checker_stuck')return addLog(e.time,'Checker stuck · '+task,'not a verdict — '+(e.round===1?'another checker takes over':'verification unavailable'));
  if(kind==='verdict_without_evidence')return addLog(e.time,'Verdict without evidence · '+e.task,'discarded — re-verifying');
  if(kind==='answer_cut_off')return addLog(e.time,'Answer cut off · '+e.task,'sent back: a complete answer is needed');
  if(kind==='answer_not_readable')return addLog(e.time,'Answer in JSON · '+e.task,'sent back: readable text is needed');
  if(kind==='verify_unavailable'||kind==='verification_unavailable')return addLog(e.time,'Verification unavailable · '+e.task,e.error||'');
  if(kind==='dead_end_suspected')return addLog(e.time,'Suspected dead end · '+e.task,(e.reason||'')+' — another agent will check');
  if(kind==='task_reused')return addLog(e.time,'Already done · '+e.task,'reused result of '+e.twin);
  if(kind==='task_unverified')return addLog(e.time,'Not verified · '+e.task,'the code was never run — back to the board');
  if(kind==='task_retry')return addLog(e.time,'Retry · '+e.task,e.why||'');
  if(kind==='task_ready_to_integrate')return addLog(e.time,'Integrate · '+e.task,'all subtasks are ready');
  if(kind==='quorum')return addBubble('Quorum · '+e.task,'Dispute: '+(e.between||[]).join(' vs ')+'\nVotes: '+(e.votes||[]).join(', ')+(e.winner?'\nWinner: '+e.winner:'\nUnresolved: no evidence-backed majority'),'monitor');
  if(kind==='swarm_result'){finalRound=e.round;return addBubble('Swarm result',e.text,'result')}
  if(kind==='swarm_done')return addLog(e.time,'Swarm',e.goal_status==='done'&&e.verified?'goal accepted after verification':'partial result — goal not accepted');
  if(kind==='coordinator_plan')return addBubble('Council · plan (round '+e.round+')','Team: '+(e.team||[]).join(', ')+(e.council?' · decided by '+e.council+' models':'')+'\n'+(e.plan||[]).map((x,i)=>(i+1)+'. '+x).join('\n')+(e.facts?.length?'\nFacts: '+e.facts.join('; '):''),'monitor');
  if(kind==='coordinator_step'){const ACT={post:'post requests',deliberate:'debate',review:'review',finish:'deliver',replan:'replan'};
    return addBubble('Council · '+(ACT[e.action]||e.action)+(e.width>1?' · '+e.width+' votes':''),(e.progress?'✓ progress made':'✗ no progress')+(e.looping?' · looping':'')+(e.done?' · done':'')+'\n'+(e.reasoning||'')+(e.question?'\nQuestion: '+e.question:'')+(e.requests?.length?'\nRequests: '+e.requests.join(', '):''),'monitor')}
  if(kind==='request_posted')return addLog(e.time,'Board · request '+e.request,e.need||'');
  if(kind==='volunteers')return addLog(e.time,'Volunteers · '+e.request,(e.offers||[]).length?e.offers.map(o=>o.role+(o.family?' ['+o.family+']':'')+': '+o.approach).join(' | ')+(e.why?' → '+e.why:''):'no one volunteered');
  if(kind==='council'){const SUBJ={'coordinator-plan':'plan','coordinator':'next step',deliberate:'fork'};
    return addLog(e.time,'Council · '+(SUBJ[e.subject]||e.subject),(e.families||[]).filter(Boolean).join(', ')+' → №'+((e.chosen||0)+1)+' · '+({consensus:'consensus','agreed independently':'agreed independently','only one family answered':'only one model alive'}[e.why]||e.why||''))}
  if(kind==='council_vote')return addLog(e.time,'Council · vote '+e.round,'support: '+(e.support||[]).map(n=>'№'+(n+1)).join(', ')+(e.persuaded?.length?' · persuaded by: '+e.persuaded.join('; '):''));
  if(kind==='request_done')return addLog(e.time,(e.status==='failed'?'Stuck · ':'Done · ')+e.request,(e.by||'')+(e.files?.length?' · files: '+e.files.join(', '):''));
  if(kind==='worker_stuck')return addLog(e.time,'Stuck · '+(e.task||''),'6 steps with nothing new — handing back to the lead');
  if(kind==='build_wrap_up')return addLog(e.time,'Deliver · '+(e.task||''),'its run passed and nothing changed since — finish now');
  if(kind==='deliberation')return e.positions?addBubble('Debate · round 1',e.positions.map((p,i)=>'№'+(i+1)+' ['+(p.family||'model')+'] '+p.stance+' — '+p.argument).join('\n'),'monitor'):addLog(e.time,'Debate · round '+e.round,'support: '+(e.support||[]).map(n=>'№'+(n+1)).join(', ')+(e.persuaded?.length?' · persuaded by: '+e.persuaded.join('; '):''));
  if(kind==='ruling')return addBubble('Debate ruling · '+(e.why==='consensus'?'consensus':'by argument'),(e.question?e.question+'\n→ ':'')+e.stance+'\nArgument: '+e.argument+(e.why&&e.why!=='consensus'?'\nWhy: '+e.why:''),'result');
  if(kind==='coordinator_finish')return addLog(e.time,'Lead','work delivered and passed verification');
  if(kind==='collective')return addLog(e.time,'Collective · '+(e.role||''),(e.size||0)+' of '+(e.width||e.size||0)+(e.families?.length?': '+e.families.filter(Boolean).join(', '):'')+(e.reason?' · narrowed: '+e.reason:''));
  if(kind==='collective_narrowed')return;
  if(kind==='review_panel')return addBubble('Review panel · '+(e.passed?'passed':'failed'),(e.votes||[]).map(v=>(v.passed?'✓ ':'✗ ')+(v.family||'model')+(v.findings?.length?': '+v.findings.join('; '):'')).join('\n')+(e.confirmed?.length?'\nConfirmed by ≥2: '+e.confirmed.join('; '):''),'monitor');
  if(kind==='proposals_judged')return addBubble('Judge · '+(e.subject==='plan'?'plan':'result'),'Proposals from: '+(e.families||[]).map(f=>f||'model').join(', ')+'\n'+(e.merged?'Decision: merge the strengths':'Chose proposal #'+((e.chosen||0)+1))+(e.judge_family?' · judge: '+e.judge_family:'')+(e.critiques||[]).map(c=>'\n#'+(c.proposal+1)+': + '+(c.strengths||[]).join('; ')+(c.flaws?.length?' / − '+c.flaws.join('; '):'')).join(''),'monitor');
  if(kind==='judge_failed')return addLog(e.time,'Judge unavailable',(e.error||'')+' · took the first proposal');
  if(kind==='debate')return e.contradictions?.length?addBubble('Debate · round '+e.round,'Contradictions:\n'+e.contradictions.map(c=>'- '+c).join('\n'),'monitor'):addLog(e.time,'Debate · round '+e.round,'no contradictions');
  if(kind==='debate_speaker_failed')return addLog(e.time,'Debate · skipped',e.task+' · '+(e.error||''));
  if(kind==='board_post')return addLog(e.time,'Board · '+(BOARD_KINDS[e.entry_kind]||e.entry_kind),e.text+' — '+(e.author||''));
  if(kind==='lesson_saved')return addLog(e.time,'Memory',(e.passed?'success lesson':'failure lesson')+' saved'+(e.dead_ends?' · dead ends: '+e.dead_ends:''));
  if(kind==='autonomous_finish')return addLog(e.time,e.delivered===false?'Finished without a result':'Finished autonomously',e.reason||'');
  if(kind==='model_call_failed')return addLog(e.time,'Retry · '+agentKey(e.role),'attempt '+e.failure+' · '+(e.error||''));
  if(kind==='router_unreachable')return addLog(e.time,'Router unreachable',(e.role||'')+' · retrying in '+e.next_try_s+' s ('+e.waited+' s elapsed)');
  if(kind==='waiting_for_models')return addLog(e.time,'No live models','pausing '+e.seconds+' s, then retrying the same step · '+(e.reason||''));
  if(kind==='run_stopped')return addLog(e.time,'Status',(e.status||'')+(e.error?' · '+e.error:''));
  if(kind==='paused'||kind==='resumed'||kind==='replan'||kind==='interrupt_requested'||kind==='pause_requested'||kind==='resume_requested')return addLog(e.time,'Control',kind+(e.reason?' · '+e.reason:''));
}

export function renderEvents(events) {
  sink = document.createDocumentFragment();
  // The fold that is still open continues from the last batch.
  for (const e of events) { current = e; eventView(e); }
  current = null;
  $('journal').append(sink);
  sink = null;
}
