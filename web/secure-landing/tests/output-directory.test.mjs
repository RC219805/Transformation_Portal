import assert from 'node:assert/strict';
import test from 'node:test';
import { createDeferredOutputDirectoryApi } from '../portal-src/output-directory-deferred.js';

const success = (output_dir) => ({ response: { ok: true }, body: JSON.stringify({
  schema: 'tp.orchestrator.output_directory.v1', success: true, data: { output_dir },
}) });

function harness() {
  const state = {
    pipeline: 'archive-gate-b', config: { inputDir: '', outputDir: '' },
    portalUi: {}, auth: { recoveryContext: { ownerId: 'signed-owner' } },
  };
  let owner = 'actor';
  let retry;
  const els = {
    inputDir: { value: '' }, outputDir: { value: '' },
    retryOutputDir: { hidden: true, addEventListener: (_type, listener) => { retry = listener; } },
  };
  const calls = [];
  const changed = [];
  const api = createDeferredOutputDirectoryApi({
    state, els, owner: () => owner,
    fetchBodyWithTimeout: (url, options) => new Promise((resolve, reject) => {
      calls.push({ url, options, resolve, reject });
    }),
    _buildAuthHeaders: (headers) => ({ ...headers, 'X-CSRF-Token': 'current-token' }),
    setOutput: (value) => { state.config.outputDir = els.outputDir.value = value; },
    refresh: (draftChanged = true) => changed.push(draftChanged),
  });
  function commit(inputDir) {
    state.config.inputDir = els.inputDir.value = inputDir;
    state.config.outputDir = els.outputDir.value = '';
    state.portalUi.outputDirectory = { config: state.config, pipeline: state.pipeline,
      inputDir, owner, recoveryOwner: state.auth.recoveryContext.ownerId };
    return api.allocate(state.portalUi.outputDirectory);
  }
  return { api, state, els, calls, changed, commit, retry: () => retry(), replaceOwner: () => { owner = 'another-actor'; } };
}

test('each accepted source has a distinct request and a delayed older response leaves the current draft alone', async () => {
  const h = harness();
  const first = h.commit('/approved/source-a');
  const second = h.commit('/approved/source-b');
  assert.match(h.api.issue().detail, /Creating a fresh output directory/);
  assert.equal(h.els.outputDir.value, '');
  const bodies = h.calls.map(({ options }) => JSON.parse(options.body));
  assert.equal(h.calls[0].url, '/v1/portal/output-directories');
  assert.equal(h.calls[0].options.headers['X-CSRF-Token'], 'current-token');
  assert.deepEqual(bodies.map(({ pipeline, input_dir }) => [pipeline, input_dir]), [
    ['archive-gate-b', '/approved/source-a'], ['archive-gate-b', '/approved/source-b'],
  ]);
  assert.match(bodies[0].request_id, /^[0-9a-f-]{36}$/);
  assert.notEqual(bodies[0].request_id, bodies[1].request_id);
  h.calls[1].resolve(success('/approved/outputs/source-b-unique'));
  await second;
  const refreshes = h.changed.length;
  h.calls[0].resolve(success('/approved/outputs/source-a-unique'));
  await first;
  assert.equal(h.state.config.outputDir, '/approved/outputs/source-b-unique');
  assert.equal(h.changed.length, refreshes);
});

test('an uncertain allocation can be retried once with the same request identity', async () => {
  const h = harness();
  const pending = h.commit('/approved/source');
  h.calls[0].reject(new Error('network failure'));
  await pending;
  assert.equal(h.api.issue().tone, 'blocked');
  assert.equal(h.els.retryOutputDir.hidden, false);
  h.retry();
  h.retry();
  assert.equal(h.calls.length, 2);
  assert.equal(h.calls[1].options.body, h.calls[0].options.body);
  h.calls[1].resolve(success('/approved/outputs/recovered'));
  await Promise.resolve();
  assert.equal(h.els.outputDir.value, '/approved/outputs/recovered');
  assert.equal(h.api.issue(), null);
  assert.equal(h.els.retryOutputDir.hidden, true);
});

test('manual output, actor, pipeline, and draft replacement each fence pending results', async () => {
  for (const edit of [
    (h) => { h.els.outputDir.value = '/approved/manual'; },
    (h) => h.replaceOwner(),
    (h) => { h.state.pipeline = 'archive-gate-c'; },
    (h) => { h.state.config = { ...h.state.config }; },
  ]) {
    const h = harness();
    const pending = h.commit('/approved/source');
    edit(h);
    const output = h.els.outputDir.value;
    h.calls[0].resolve(success('/approved/outputs/stale'));
    await pending;
    assert.equal(h.els.outputDir.value, output);
    assert.deepEqual(h.changed, [false]);
  }
});

test('a malformed output path fails closed', async () => {
  for (const path of ['relative/path', '//host/path', '/root/../escape', '/root/output/']) {
    const h = harness();
    const pending = h.commit('/approved/input');
    h.calls[0].resolve(success(path));
    await pending;
    assert.equal(h.els.outputDir.value, '');
    assert.equal(h.api.issue().tone, 'blocked');
  }
});
