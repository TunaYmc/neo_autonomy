import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const main = readFileSync(new URL('../web/js/main.js', import.meta.url), 'utf8');
const wsSource = readFileSync(new URL('../web/js/wsClient.js', import.meta.url), 'utf8');
const between = (start, end) => {
  const a = main.indexOf(start);
  const b = main.indexOf(end, a + start.length);
  assert(a >= 0 && b > a, `Missing source block: ${start}`);
  return main.slice(a, b);
};
const calls = [];
const state = { shortcuts: {}, operatingMode: 'live_ws', viewMode: 'live', maxSpeedPct: 42 };
const ctx = vm.createContext({
  state, calls,
  clamp: (x, a, b) => Math.max(a, Math.min(b, x)),
  DEFAULT_CALIBRATION: { left: {}, right: {} },
  window: { addEventListener: (name, fn) => { if (name === 'keydown') ctx.keydown = fn; }, confirm: () => false },
  document: { activeElement: null },
  getActiveModal: () => null,
  closeModal: () => calls.push('closeModal'),
  handleEmergencyStop: () => calls.push('estop'),
  handleBookmark: () => calls.push('bookmark'),
  toggleSimRth: () => calls.push('simRth'),
  sendWs: (cmd) => calls.push(cmd),
  triggerLiveToggleTracking: () => calls.push('liveTrack'),
  toggleSimulatorTracking: () => calls.push('simTrack'),
  sceneViewDisabled: false,
  setViewMode: () => calls.push('view'),
  PROFILE_PRESETS: { Dengeli: { maxSpeedPct: 60, description: 'balanced' }, Sinematik: { maxSpeedPct: 35, description: 'cinematic' } },
  UI_TO_PROFILE: { Sinematik: 'CINEMATIC' },
  maxSpeedSlider: { value: '42' }, valMaxSpeed: { textContent: '%42' },
  profileDescription: { textContent: '' },
  profileSegment: { querySelectorAll: () => [] }, profileSlider: {},
  positionSegmentedSlider: () => {},
  fetch: async (...args) => { calls.push(['fetch', ...args]); return {}; },
  showToast: (msg) => calls.push(['toast', msg]),
});
vm.runInContext(between('const DEFAULT_SHORTCUTS', 'const state = {') + '\nthis.helpers = { normalizeShortcut, matchesShortcut, getConfiguredShortcuts, normalizeLiveStick };', ctx);
const h = ctx.helpers;
assert.equal(h.normalizeShortcut(' '), ' ');
assert.equal(h.normalizeShortcut('Space'), ' ');
assert(h.matchesShortcut('g', 'G'));
assert(h.matchesShortcut('Escape', 'esc'));
assert.equal(h.getConfiguredShortcuts({ toggle_tracking: '', emergency_stop: null }).toggle_tracking, 'Space');
const stick = h.normalizeLiveStick([110, 210], [100, 200], 100, .5, 2);
assert.equal(stick.x, .1); assert.equal(stick.y, -.1);
assert.equal(stick.dx, 5); assert.equal(stick.dy, 20);
const noStick = h.normalizeLiveStick(null, [100, 200], 100, .5, 2);
assert.equal(noStick.x, 0); assert.equal(noStick.dy, 0);

const snapshotKeys = between('    if (snap.keys &&', '    state.phoneConnected');
ctx.snap = { keys: { toggle_tracking: 'T', emergency_stop: 'X', blackbox_bookmark: 'B', rth_toggle: 'H' } };
vm.runInContext(snapshotKeys, ctx);
assert.equal(state.shortcuts.blackbox_bookmark, 'B');
vm.runInContext(between("window.addEventListener('keydown'", '// Clear stuck Manual flight keys'), ctx);
const press = (key, opts = {}) => ctx.keydown({ key, repeat: false, ctrlKey: false, altKey: false, metaKey: false, target: { tagName: 'BODY' }, preventDefault() {}, ...opts });
press('b'); press('B', { repeat: true }); press('h'); press('t'); press('x'); press('Escape');
assert.deepEqual(calls.splice(0), ['bookmark', 'toggle_rth', 'liveTrack', 'estop', 'estop']);
press('b', { target: { tagName: 'INPUT', type: 'text' } });
assert.deepEqual(calls.splice(0), []);
state.shortcuts = h.getConfiguredShortcuts({});
press(' '); press('g'); press('r');
assert.deepEqual(calls.splice(0), ['liveTrack', 'bookmark', 'toggle_rth']);
state.shortcuts.toggle_tracking = 'V'; press('v');
assert.deepEqual(calls.splice(0), ['liveTrack']);
state.operatingMode = 'simulator'; press('v'); press('r');
assert.deepEqual(calls.splice(0), ['simTrack', 'simRth']);

vm.runInContext(between('function setProfileUi(', 'function setInspectorOpen('), ctx);
state.operatingMode = 'live_ws'; state.maxSpeedPct = 42; ctx.maxSpeedSlider.value = '42';
ctx.setProfileUi('Sinematik', true);
assert.equal(state.maxSpeedPct, 42); assert.equal(ctx.maxSpeedSlider.value, '42');
assert.deepEqual(calls.splice(0), ['set_flight_profile']);
state.operatingMode = 'simulator'; ctx.setProfileUi('Sinematik', true);
assert.equal(state.maxSpeedPct, 35); assert.equal(ctx.maxSpeedSlider.value, '35');

vm.runInContext(between('async function handleResetAll()', '// ============================================================================\n// Event Listeners'), ctx);
state.operatingMode = 'live_ws';
await ctx.handleResetAll();
assert.deepEqual(calls.splice(0), []);
ctx.window.confirm = () => true;
await ctx.handleResetAll();
assert.equal(calls[0][0], 'fetch'); assert.equal(calls[0][1], '/api/shutdown');
assert.equal(calls[0][2].method, 'POST');

let now = 100;
class FakeWebSocket {
  static OPEN = 1;
  constructor(url) { this.url = url; this.readyState = 1; this.sent = []; FakeWebSocket.last = this; }
  send(msg) { this.sent.push(JSON.parse(msg)); }
  close() {}
}
const wctx = vm.createContext({ WebSocket: FakeWebSocket, location: { protocol: 'http:', host: 'localhost:8000' },
  performance: { now: () => now }, window: { setInterval: () => 1, setTimeout: () => 1 }, clearInterval() {}, clearTimeout() {}, Date, Math, Map, JSON });
vm.runInContext(wsSource.replace('export class GcsWsClient', 'class GcsWsClient') + '\nthis.Client = GcsWsClient;', wctx);
const rtts = [];
const client = new wctx.Client({ onStatusChange() {}, onRtt: n => rtts.push(n) });
client.connect();
const ws = FakeWebSocket.last;
ws.onopen();
assert.equal(ws.sent[0].t, 'ping'); assert.equal('rtt_ms' in ws.sent[0], false);
now = 137;
ws.onmessage({ data: JSON.stringify({ t: 'pong', n: ws.sent[0].n }) });
assert.equal(client.lastRttMs, 37); assert.deepEqual(rtts, [37]);
client._sendPing();
assert.equal(ws.sent[1].rtt_ms, 37);
client.disconnect();
assert.equal(client.lastRttMs, null); assert.equal(client.pingSentAt.size, 0);

// Phase 1 Audit Regressions: no undefined ldx/ldy/rdx/rdy in live blackbox push
assert(!main.includes('adb_left_x: ldx'), 'Undefined ldx regression in main.js');
assert(main.includes('adb_left_x: state.liveLeftStick.dx'), 'Expected state.liveLeftStick.dx');

// Phase 1 Audit Regressions: emergency_stop bypasses modeSwitchPending & uses HTTP fallback when WS fails
const estopCalls = [];
const estopState = {
  operatingMode: 'live_ws',
  isTracking: true,
  liveRth: { active: false },
  keys: { w: true },
  simState: { manualStickOverride: null },
  calibrationPickMode: null,
  bookmarkCount: 0,
  liveLeftStick: { x: 0.5, y: 0.5, dx: 50, dy: 50 },
  liveRightStick: { x: 0.5, y: 0.5, dx: 50, dy: 50 },
};
let httpShouldSucceed = true;
const estopCtx = vm.createContext({
  state: estopState,
  modeSwitchPending: true,
  wsClient: {
    sendCommand: (cmd) => {
      estopCalls.push(['ws', cmd]);
      return false; // Simulate WS disconnected
    },
  },
  setCalibrationPickMode: () => {},
  syncTrackingButtonUi: () => {},
  blackbox: { addBookmarkToLatest: () => {} },
  valBookmarkCount: { textContent: '' },
  showToast: (msg, isErr) => estopCalls.push(['toast', msg, Boolean(isErr)]),
  fetch: async (url, opts) => {
    estopCalls.push(['fetch', url, opts.method]);
    return { ok: httpShouldSucceed, json: async () => ({ ok: httpShouldSucceed }) };
  },
});
vm.runInContext(between('function sendWs(', '// ============================================================================\n// UI Helpers'), estopCtx);
vm.runInContext(between('function handleEmergencyStop()', 'function handleBookmark()'), estopCtx);
// 1. sendWs allows emergency_stop during modeSwitchPending
estopCtx.sendWs('emergency_stop');
assert.deepEqual(estopCalls.splice(0), [['ws', 'emergency_stop']]);
// 2. When WS is offline, handleEmergencyStop fires /api/emergency_hover HTTP fallback & shows HOVER toast
estopCtx.handleEmergencyStop();
await new Promise((r) => setTimeout(r, 15));
assert(estopCalls.some((c) => c[0] === 'fetch' && c[1] === '/api/emergency_hover' && c[2] === 'POST'));
assert(estopCalls.some((c) => c[0] === 'toast' && c[1].includes('HOVER') && c[2] === false));
// 3. When BOTH WS and HTTP fail, show critical error toast (not green HOVER)
estopCalls.length = 0;
httpShouldSucceed = false;
estopCtx.handleEmergencyStop();
await new Promise((r) => setTimeout(r, 15));
assert(estopCalls.some((c) => c[0] === 'toast' && c[1].includes('iletilemedi') && c[2] === true));
assert(!estopCalls.some((c) => c[0] === 'toast' && c[1].includes('HOVER')));

console.log('Faz 5 + Faz 1 güvenlik JavaScript testleri başarılı.');
