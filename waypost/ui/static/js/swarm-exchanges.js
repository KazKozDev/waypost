// Who told what to whom: questions and results passed between agents, and
// every review of a result.
import { $, escapeHtml } from './core.js';
import { agentKey, boardStatuses, clock } from './swarm-names.js';

const parents = new Map(), postRequests = new Map(), checkers = new Set();
export const counts = {peer: 0, review: 0};
export function resetExchanges() {
  parents.clear(); postRequests.clear(); checkers.clear();
  counts.peer = 0; counts.review = 0;
  $('peer-view').innerHTML = '<p class="nothing">No exchanges yet.</p>';
  $('review-view').innerHTML = '<p class="nothing">No reviews yet.</p>';
}
function exchange(group, e, title, body = '') {
  const view = $(group + '-view'), row = document.createElement('article');
  if (!counts[group]++) view.replaceChildren();
  row.className = 'entry';
  row.innerHTML = '<time>' + escapeHtml(clock(e.time)) + '</time><div><div class="from">' + escapeHtml(title) + '</div>' + (body ? '<div class="text plain">' + escapeHtml(body) + '</div>' : '') + '</div>';
  view.prepend(row);
}
const sameWorker=(a,b)=>a.split(':').slice(0,2).join(':')===b.split(':').slice(0,2).join(':');
export function exchangeEvent(e){
  if(e.event==='goal_candidate')return exchange('review',e,agentKey(e.author)+' proposed a result',e.answer);
  if(e.event==='finish_proposed')return exchange('peer',e,agentKey(e.author)+' proposed a result · №'+e.entry_id,e.coverage);
  if(e.event==='finish_reviewed')return exchange('review',e,agentKey(e.reviewer||'')+' → №'+e.entry_id,
    (boardStatuses[e.status]||e.status)+' '+(e.findings||[]).join('\n'));
  if(e.event==='task_posted'&&e.parent){
    const sender=e.requested_by?agentKey(e.requested_by):e.parent;
    parents.set(e.task,sender);
    return exchange('peer',e,sender+' → '+e.task,(e.task.includes('.peer~')?'Question: ':'Subtask: ')+e.goal);
  }
  if(e.event==='task_claimed'&&parents.has(e.task))
    return exchange('peer',e,e.task+' accepted a task from '+parents.get(e.task));
  if(e.event==='result_delivered')
    return exchange('peer',e,e.sender+' → '+agentKey(e.recipient),'Result shared with agent ('+(boardStatuses[e.status]||e.status)+'): '+e.text);
  if(e.event==='llm_request'){
    const key=(e.session||'').split(':').slice(1).join(':');
    if(key.startsWith('v:')&&!checkers.has(key)){
      checkers.add(key);return exchange('review',e,'Review started for '+key.split(':')[1],agentKey(key));
    }
  }
  if(e.event==='verified')return exchange('review',e,'Result for '+e.task+' verified');
  if(e.event==='verify_failed')return exchange('review',e,'Result for '+e.task+' rejected',(e.problems||[]).join('\n'));
  if(e.event==='verification_unavailable')return exchange('review',e,'Review for '+e.task+' unavailable');
  if(e.event==='tool_started'&&e.tool==='board_post')postRequests.set(e.task,e.arguments||{});
  if(e.event!=='tool_finished')return;
  const group=/^[vq]:/.test(e.task)?'review':'peer',reader=agentKey(e.task),result=e.board_result;
  if(e.tool==='board_post'){
    const args=postRequests.get(e.task);postRequests.delete(e.task);
    if(result?.posted&&args?.to_task)return exchange(group,e,reader+' → '+args.to_task+' · post #'+args.entry_id,args.text);
    if(result?.posted&&args?.entry_id&&result.target_author&&!sameWorker(result.target_author,e.task))
      return exchange(group,e,reader+' → '+agentKey(result.target_author)+' · comment on post #'+args.entry_id,args.text);
  }
  if(e.tool==='read_board_source'&&result?.author&&!sameWorker(result.author,e.task))
    return exchange(group,e,reader+' read a source from '+agentKey(result.author)+' · №'+result.entry_id,result.content);
  if(e.tool==='read_task_result'&&result?.task_id&&result.task_id!==e.task.split(':')[1])
    return exchange(group,e,reader+' read the result of '+result.task_id,result.content);
}
