// How agents, board posts and task states are named in the interface.

// Events are stamped in UTC; show them on the viewer's own clock.
export const clock = t => {
  const d = new Date(typeof t === 'number' ? t * 1000 : t || '');
  return isNaN(d) ? '' : d.toLocaleTimeString([], {hour: '2-digit', minute: '2-digit', hour12: false});
};
// Sessions are <run>:t|v|q:<task>:<attempt>[...]: the agent doing a task,
// its independent checker (#2 = second checker), a quorum voter.
export const agentOf=e=>{const id=e.session||'';const s=id.split(':').slice(1);const kind=s[0],task=s[1];
  if(!['t','v','q'].includes(kind)||!task)return s.pop()||'agent';
  const attempt=parseInt(s[2])||1;
  const label=(kind==='v'?'check · ':kind==='q'?'quorum · ':'')+task+(attempt>1?' #'+attempt:'');
  return kind==='q'?label+' · vote '+(parseInt(s[3])||1):label+(id.endsWith('#2')?' · re-check':'')};
export const agentKey=key=>agentOf({session:'run:'+(key||'')});
export const BOARD_KINDS={fact:'Fact',decision:'Decision',assumption:'Assumption',dead_end:'Dead end',question:'Question'};
export const boardKinds={...BOARD_KINDS,question:'Assignment',proposal:'Proposal'};
export const boardStatuses={resolved:'Resolved',superseded:'Superseded',pending:'In review',proposed:'Proposed',
  unverified:'Review unavailable',confirmed:'Confirmed',disputed:'Disputed',needed:'Open',claimed:'In progress',
  waiting:'Waiting',done:'Done',partial:'Partial',blocked:'Blocked',dead_end:'Dead end'};
// A task's state as a person reads it: who is on it and what it waits for.
const HIVE_STATES = {working: ['working', 'working'], done: ['done', 'done'], blocked: ['failed', 'blocked'], spent: ['stopped', 'out of turns'],
  exited: ['stopped', 'stopped'], closing: ['checking', 'finishing'], idle: ['queued', 'idle']};
export function taskState(t){
  if(t.kind==='hive')return HIVE_STATES[t.status]||['queued',t.status||''];
  if(t.status==='claimed')return t.phase==='verifying'?['checking','being checked']:['working','working'];
  if(t.status==='needed')return t.attempts?['queued','retry queued']:['queued','queued'];
  if(t.status==='waiting')return ['queued','waits for subtasks'];
  if(t.status==='done')return ['done',t.verified?'accepted ✓':'done'];
  if(t.status==='partial')return t.assessment==='time_limit'?['stopped',/steps are used up/.test(t.why||'')?'out of steps':'out of time']:
    t.assessment==='verification_unavailable'?['stopped','not verified']:t.assessment==='rejected'?['failed','rejected']:['failed','not accepted'];
  if(t.status==='blocked')return ['failed','blocked'];
  if(t.status==='dead_end')return ['failed','dead end'];
  return ['queued',t.status||''];
}
