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
console.log('Faz 5 JavaScript testleri: kısayollar, çubuklar, profil, kapatma ve RTT başarılı.');
