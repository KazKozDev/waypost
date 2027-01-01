import {escapeHtml, icon} from './core.js';
import {renderMarkdown} from './markdown.js';

export function journalFor(plan) {
  return Array.from({length: plan.layers + 1}, (_, index) => {
    const final = index === plan.layers;
    const models = final ? [plan.editor] : plan.authors || Array(plan.count).fill('auto');
    return models.map((model, slot) => ({slot, attempt: 0, model, state: 'Waiting'}));
  });
}

function rowHtml(row) {
  const parts = row.model.split('/');
  const host = parts.length > 1 ? parts.shift() : '';
  const name = row.model === 'auto' ? 'Auto' : parts.join('/').replace(/:free$/, '');
  const kind = row.failed ? 'failed' : row.state.toLowerCase();
  const label = '<i class="dot"></i><span class="moa-name" title="' + escapeHtml(row.model) + '">' +
    escapeHtml(name) + '</span><small>' + escapeHtml(host) + '</small><span class="moa-status">' +
    escapeHtml(row.state) + (row.text ? icon('down', 'small') : '') + '</span>';
  return row.text ? '<details class="moa-row ready"><summary>' + label +
    '</summary><div class="moa-draft md">' + renderMarkdown(row.text) + '</div></details>' :
    '<div class="moa-row ' + kind + '">' + label + '</div>';
}

export function renderJournal(container, stages) {
  container.className = 'moa-journal';
  container.innerHTML = stages.map((rows, i) => {
    const final = i === stages.length - 1;
    const title = final ? 'Final answer · Tier L' : i ? 'Revision' : 'Independent drafts';
    return '<section><h3><span>' + (final ? 'Aggregator' : 'Layer ' + (i + 1)) + '</span>' +
      title + '</h3><div>' + rows.map(rowHtml).join('') + '</div></section>';
  }).join('');
}

// Update only the changed row. An open draft stays open while peers finish.
export function updateJournal(container, stages, event) {
  const index = event.layer - 1, rows = stages[index];
  const parent = container.children[index].lastElementChild;
  const at = rows.findIndex(r => r.slot === event.slot && r.attempt === event.attempt);
  if (at < 0) {
    rows.push(event);
    parent.insertAdjacentHTML('beforeend', rowHtml(event));
  } else {
    rows[at] = event;
    parent.children[at].outerHTML = rowHtml(event);
  }
  if (event.state === 'Ready' && event.text) {
    for (let i = index + 1; i < stages.length - 1; i++) {
      const row = stages[i][event.slot];
      row.model = event.model;
      container.children[i].lastElementChild.children[event.slot].outerHTML = rowHtml(row);
    }
  }
}

export function endJournal(container, stages, state, router) {
  if (!stages) return;
  stages.forEach((rows, i) => rows.forEach(row => {
    if (!['Waiting', 'Writing', 'Selecting'].includes(row.state)) return;
    const final = i === stages.length - 1;
    const model = final && router?.model ? router.provider + '/' + router.model : row.model;
    const status = row.state === 'Waiting' ? 'Skipped' : state;
    updateJournal(container, stages, {...row, layer: i + 1, model, state: status, failed: status === 'Failed'});
  }));
}
