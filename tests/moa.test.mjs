import test from 'node:test';
import assert from 'node:assert/strict';
import {prepareMoA} from '../waypost/ui/static/js/moa.js';

const plan = {authors: ['A', 'B', 'C'], layers: 2, editor: 'D'};
const messages = [{role: 'user', content: [{type: 'text', text: 'Question'}]}];
const noop = () => {};

test('each layer waits for all authors and only shares the previous layer', async () => {
  const calls = [];
  let release;
  const slow = new Promise(resolve => { release = resolve; });
  const result = prepareMoA(plan, messages, new AbortController().signal, async fields => {
    const n = calls.push(fields);
    if (n === 1) await slow;
    return 'draft' + n;
  }, noop);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(calls.length, 3);
  release();
  const {fields, failed} = await result;
  assert.deepEqual(failed, []);
  calls.push(fields);
  assert.deepEqual(calls.map(c => c.model), ['A', 'B', 'C', 'A', 'B', 'C', 'D']);
  calls.forEach((c, i) => {
    assert.equal(c.no_cache, true);
    assert.deepEqual(c.messages[0].content[0], {type: 'text', text: 'Question'});
    assert.deepEqual(JSON.stringify(c.messages).match(/draft\d/g) || [],
      i < 3 ? [] : i < 6 ? ['draft1', 'draft2', 'draft3'] : ['draft4', 'draft5', 'draft6']);
  });
  assert.equal(messages[0].content.length, 1);
});

test('one failed draft is reported and an empty layer stops the run', async () => {
  const signal = new AbortController().signal;
  const result = await prepareMoA({...plan, layers: 1}, messages, signal, async ({model}) => {
    if (model === 'B') throw new Error('offline');
    return 'answer-' + model;
  }, noop);
  assert.deepEqual(result.failed, ['Layer 1 · B · offline']);
  assert.match(JSON.stringify(result.fields.messages), /answer-A.*answer-C/);
  await assert.rejects(prepareMoA(plan, messages, signal, async () => ' ', noop), /Empty draft/);
});

test('stop prevents further layers and aggregation', async () => {
  const controller = new AbortController();
  const pending = prepareMoA(plan, messages, controller.signal, async () => 'draft', noop);
  controller.abort();
  await assert.rejects(pending, {name: 'AbortError'});
});
