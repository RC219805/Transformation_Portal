import test from 'node:test';
import assert from 'node:assert/strict';
import { createOperateTools, filterLoadedJobs, loadedLogSnapshot } from '../portal-src/operate-tools.js';

const jobs = [
  { id: 'job-b', pipeline: 'lux-depth-v3', state: 'running', createdAt: 100 },
  { id: 'job-c', pipeline: 'archive-gate-a', state: 'failed', createdAt: 200 },
  { id: 'job-a', pipeline: 'lux-depth', state: 'succeeded', createdAt: 100 },
];

test('loaded run ordering is newest first with a deterministic ID tie and no state mutation', () => {
  const original = structuredClone(jobs);
  assert.deepEqual(filterLoadedJobs(jobs).map(job => job.id), ['job-c', 'job-a', 'job-b']);
  assert.deepEqual(jobs, original);
});

test('loaded search and status compose without changing the selected run or job collection', () => {
  const state = { jobs: structuredClone(jobs), selectedJobId: 'job-c' };
  const result = filterLoadedJobs(state.jobs, { query: 'LUX', status: 'running' });
  assert.deepEqual(result.map(job => job.id), ['job-b']);
  assert.equal(state.selectedJobId, 'job-c');
  assert.equal(state.jobs.length, 3);
  assert.deepEqual(filterLoadedJobs(jobs, { query: 'missing' }), []);
});

test('search only considers IDs and workflows rather than unbounded private request/log content', () => {
  const input = [{ ...jobs[0], logs: ['hidden-secret'], request: { private: 'hidden-secret' } }];
  assert.deepEqual(filterLoadedJobs(input, { query: 'hidden-secret' }), []);
  assert.equal(filterLoadedJobs(input, { query: 'JOB-B' }).length, 1);
});

test('display statuses drive filters including worker loss and indexing', () => {
  const states = [{ id: 'lost', state: 'worker_lost' }, { id: 'finished', state: 'succeeded' }];
  const displayState = job => job.state === 'succeeded' ? 'indexing' : job.state;
  assert.deepEqual(filterLoadedJobs(states, { status: 'indexing', displayState }).map(job => job.id), ['finished']);
  assert.deepEqual(filterLoadedJobs(states, { status: 'worker_lost', displayState }).map(job => job.id), ['lost']);
});

test('server timestamps and missing timestamps sort deterministically', () => {
  assert.deepEqual(filterLoadedJobs([{ id: 'c', created_at: '2026-01-01T00:00:00Z' }, { id: 'b' }, { id: 'a' }]).map(job => job.id), ['c', 'a', 'b']);
});

test('log search keeps copy/download scoped to the complete bounded loaded buffer', () => {
  const job = { logs: Array.from({ length: 1205 }, (_, index) => `line ${index}`) };
  const result = loadedLogSnapshot(job, 'LINE 1204');
  assert.equal(result.lines.length, 1200);
  assert.equal(result.lines[0], 'line 5');
  assert.equal(result.text, 'line 1204\n');
  assert.equal(result.allText.split('\n').length, 1201);
  assert.equal(job.logs.length, 1205);
});

test('empty and filtered-empty logs stay distinct without implying durable full-history export', () => {
  assert.deepEqual(loadedLogSnapshot(null).lines, []);
  const result = loadedLogSnapshot({ logs: ['first', 'second'] }, 'missing');
  assert.equal(result.text, '');
  assert.equal(result.allText, 'first\nsecond\n');
  assert.equal(result.lines.length, 2);
});


function controlsFixture(portalRenderScheduler) {
  class Control {
    value = ''; disabled = false; focused = false; scrollTop = 0; scrollHeight = 1000;
    text = ''; textWrites = 0;
    listeners = new Map(); attributes = new Map(); dataset = {};
    get textContent() { return this.text; }
    set textContent(value) { this.text = value; this.textWrites += 1; }
    addEventListener(name, handler) { this.listeners.set(name, handler); }
    setAttribute(name, value) { this.attributes.set(name, value); }
    replaceChildren(...children) { this.children = children; }
    trigger(name) { return this.listeners.get(name)?.(); }
    focus() { this.focused = true; }
  }
  const controls = new Map([
    'loadedRunSearch', 'loadedRunState', 'clearLoadedRunFiltersBtn', 'loadedRunFilterStatus',
    'jumpToLoadedLogsBtn', 'loadedLogsTitle', 'loadedLogSearch', 'toggleLogFollowBtn',
    'copyLoadedLogsBtn', 'downloadLoadedLogsBtn', 'loadedLogSummary',
  ].map(id => [id, new Control()]));
  const state = { auth: { mode: 'managed', actor: { accessEmail: 'alice@example.test', username: 'alice' } },
    selectedJobId: 'job-b', jobs: structuredClone(jobs).map(job => ({ ...job, logs: ['first', 'second'] })) };
  const logPane = new Control(), copied = [];
  let filters = 0, privileged = true, loading = false;
  const api = createOperateTools({ state, els: { logPane }, maxLogLines: 1200, portalRenderScheduler,
    document: { getElementById: id => controls.get(id), createElement: () => new Control() },
    _displayJobState: job => job.state, _portalPrivilegesReady: () => privileged,
    _isJobsHydrationPending: () => loading,
    copyToClipboard: value => copied.push(value), onFilterChange: () => { filters += 1; } });
  return { api, state, logPane, controls, copied, filters: () => filters, deny: () => { privileged = false; },
    setLoading: value => { loading = value; } };
}

test('pause follow retains the scroll position while continuing to show loaded lines', () => {
  const h = controlsFixture();
  h.controls.get('toggleLogFollowBtn').trigger('click');
  h.logPane.scrollTop = 123;
  h.state.jobs.find(job => job.id === 'job-b').logs.push('third');
  h.api.renderLogs();
  assert.equal(h.logPane.scrollTop, 123);
  assert.equal(h.logPane.textContent, 'first\nsecond\nthird\n');
  assert.equal(h.controls.get('toggleLogFollowBtn').attributes.get('aria-pressed'), 'false');
  h.controls.get('toggleLogFollowBtn').trigger('click');
  assert.equal(h.logPane.scrollTop, 1000);
});

test('filter controls leave selected inspector identity intact and log search does not truncate copied data', () => {
  const h = controlsFixture();
  const search = h.controls.get('loadedRunSearch'); search.value = 'archive'; search.trigger('input');
  assert.equal(h.filters(), 1);
  assert.deepEqual(h.api.visibleJobs().map(job => job.id), ['job-c']);
  assert.equal(h.state.selectedJobId, 'job-b');
  const logs = h.controls.get('loadedLogSearch'); logs.value = 'second'; logs.trigger('input');
  assert.equal(h.logPane.textContent, 'second\n');
  h.controls.get('copyLoadedLogsBtn').trigger('click');
  assert.deepEqual(h.copied, ['first\nsecond\n']);
});

test('clear filters restores both controls and focus without changing the selected run', () => {
  const { api, state, controls, filters } = controlsFixture();
  const search = controls.get('loadedRunSearch'), status = controls.get('loadedRunState');
  const clear = controls.get('clearLoadedRunFiltersBtn'), summary = controls.get('loadedRunFilterStatus');
  assert.equal(clear.disabled, true);
  assert.equal(summary.textContent, '');

  search.value = 'archive'; search.trigger('input');
  status.value = 'succeeded'; status.trigger('change');
  api.renderQueueControls();
  assert.equal(clear.disabled, false);
  assert.deepEqual(api.visibleJobs(), []);
  assert.equal(summary.textContent, 'Showing 0 of 3 loaded runs.');

  clear.trigger('click');
  api.renderQueueControls();
  assert.deepEqual(api.visibleJobs().map(job => job.id), ['job-c', 'job-a', 'job-b']);
  assert.equal(search.value, '');
  assert.equal(status.value, 'all');
  assert.equal(search.focused, true);
  assert.equal(clear.disabled, true);
  assert.equal(summary.textContent, 'Showing all 3 loaded runs.');
  assert.equal(state.selectedJobId, 'job-b');
  assert.equal(filters(), 3);
});

test('filter announcements wait for loaded runs, avoid repeats, and clear across account changes', () => {
  const { api, state, controls, setLoading } = controlsFixture();
  const search = controls.get('loadedRunSearch'), summary = controls.get('loadedRunFilterStatus');
  setLoading(true);
  search.value = 'archive'; search.trigger('input'); api.visibleJobs();
  assert.equal(summary.textContent, '');
  setLoading(false);
  api.visibleJobs();
  assert.equal(summary.textContent, 'Showing 1 of 3 loaded runs.');
  const writes = summary.textWrites;
  search.value = 'archive-gate'; search.trigger('input'); api.visibleJobs();
  assert.equal(summary.textWrites, writes);
  state.jobs.pop();
  api.visibleJobs();
  assert.equal(summary.textWrites, writes);

  search.value = 'lux'; search.trigger('input');
  state.auth.actor.username = 'bob';
  api.renderQueueControls();
  assert.equal(controls.get('clearLoadedRunFiltersBtn').disabled, true);
  assert.equal(search.value, '');
  assert.equal(api.visibleJobs().length, 2);
  assert.equal(summary.textContent, '');
});

test('the inspector log shortcut focuses search or the heading when no run is selected', () => {
  const { api, state, controls } = controlsFixture();
  const shortcut = controls.get('jumpToLoadedLogsBtn');
  shortcut.trigger('click');
  assert.equal(controls.get('loadedLogSearch').focused, true);
  state.selectedJobId = '';
  api.renderLogs();
  shortcut.trigger('click');
  assert.equal(controls.get('loadedLogsTitle').focused, true);
});

test('clearing loaded logs is local and newly selected runs reset log search and following', () => {
  const h = controlsFixture();
  h.api.clearLogs();
  assert.equal(h.logPane.textContent, '');
  assert.deepEqual(h.state.jobs.find(job => job.id === 'job-b').logs, []);
  h.state.selectedJobId = 'job-c'; h.api.renderLogs();
  assert.equal(h.logPane.textContent, 'first\nsecond\n');
  assert.equal(h.controls.get('loadedLogSearch').value, '');
  assert.equal(h.controls.get('toggleLogFollowBtn').attributes.get('aria-pressed'), 'true');
});

test('exports recheck current privileges at the click and searches clear across account changes', () => {
  const h = controlsFixture();
  h.deny(); h.controls.get('copyLoadedLogsBtn').trigger('click');
  assert.deepEqual(h.copied, []);
  const search = h.controls.get('loadedRunSearch'); search.value = 'archive'; search.trigger('input');
  h.state.auth.actor.username = 'bob'; h.api.renderQueueControls();
  assert.equal(search.value, '');
  assert.equal(h.api.visibleJobs().length, 3);
});

test('live log bursts reconcile the filtered pane and summary after bounded buffer eviction', () => {
  const frames = [];
  const { api, state, logPane, controls } = controlsFixture({ schedule: callback => frames.push(callback) });
  const job = state.jobs.find(item => item.id === 'job-b');
  job.logs = ['[WARN] evicted', ...Array.from({ length: 1199 }, (_, index) => `[INFO] loaded ${index}`)];
  const logSearch = controls.get('loadedLogSearch');
  logSearch.value = 'warn'; logSearch.trigger('input');
  assert.equal(logPane.textContent, '[WARN] evicted\n');
  controls.get('toggleLogFollowBtn').trigger('click');
  logPane.scrollTop = 7;

  for (const line of ['[INFO] first append', '[WARN] retained']) {
    job.logs.shift();
    job.logs.push(line);
    api.appendLog(job.id);
  }
  api.appendLog('job-c');
  assert.equal(frames.length, 1);
  assert.equal(logPane.textContent, '[WARN] evicted\n');
  frames.shift()();
  assert.equal(logPane.textContent, '[WARN] retained\n');
  assert.equal(logPane.scrollTop, 7);
  assert.match(controls.get('loadedLogSummary').textContent, /^1 matching \/ 1200 loaded lines/);
  api.appendLog('job-c');
  assert.deepEqual(frames, []);
});
