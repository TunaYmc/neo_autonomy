/** Browser self-tests for Liquid Glass UI & Flight Simulator modules. */

import { computeHudTransform, clientToLogical } from "./js/canvasHud.js";
import {
  VIEWPORT_WIDTH,
  VIEWPORT_HEIGHT,
  createInitialSimState,
  stepSimulator,
  triggerEmergencyStop,
  PROFILE_PRESETS,
} from "./js/flightEngine.js";
import { GcsWsClient } from "./js/wsClient.js";
import { BlackboxBuffer, generateTelemetryCsv } from "./js/blackbox.js";

const results = [];

function test(name, fn) {
  try {
    fn();
    results.push({ name, ok: true, msg: "OK" });
  } catch (err) {
    results.push({ name, ok: false, msg: err && err.message ? err.message : String(err) });
  }
}

function assert(cond, msg) {
  if (!cond) throw new Error(msg || "Assertion failed");
}

function approx(a, b, eps = 0.05) {
  assert(Math.abs(a - b) <= eps, `Expected ${a} ≈ ${b}`);
}

test("canvasHud.computeHudTransform & clientToLogical map logical 1280x576", () => {
  const tf = computeHudTransform(1440, 900, false);
  assert(tf.scale > 0, "scale > 0");
  const mockCanvas = {
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 1440, height: 900 }),
  };
  const centerClientX = tf.offsetX + (VIEWPORT_WIDTH / 2) * tf.scale;
  const centerClientY = tf.offsetY + (VIEWPORT_HEIGHT / 2) * tf.scale;
  const pt = clientToLogical(mockCanvas, centerClientX, centerClientY, false);
  approx(pt.x, VIEWPORT_WIDTH / 2);
  approx(pt.y, VIEWPORT_HEIGHT / 2);
});

test("flightEngine.createInitialSimState & stepSimulator step cleanly", () => {
  const s = createInitialSimState();
  assert(s.active === false, "initial active=false");
  s.active = true;
  const params = {
    mode: "FOLLOW",
    profile: "BALANCED",
    followDistanceScale: 1.0,
    maxSpeedPct: PROFILE_PRESETS.BALANCED.maxSpeedPct,
    orbitDir: 1,
    orbitSpeed: 0.15,
    noiseDeadband: 0.035,
    circleDistDeadzone: 0.08,
    minStick: 0.15,
    circleYawFfGain: 0.32,
  };
  const keys = new Set();
  stepSimulator(s, params, keys, 1 / 60, false);
  assert(Number.isFinite(s.sticks.rightX) && Number.isFinite(s.sticks.leftY), "finite sticks");
});

test("flightEngine.triggerEmergencyStop zeros sticks and halts tracking", () => {
  const s = createInitialSimState();
  s.active = true;
  s.sticks.leftX = 0.5;
  s.sticks.rightY = -0.4;
  triggerEmergencyStop(s, performance.now());
  assert(s.active === false, "active=false after estop");
  assert(s.emergencyUntilMs > 0, "emergencyUntilMs set");
  approx(s.sticks.leftX, 0);
  approx(s.sticks.rightY, 0);
});

test("wsClient.GcsWsClient resolves relative /ws URL", () => {
  const client = new GcsWsClient({});
  const resolved = client._resolveWsUrl("/ws");
  assert(resolved.endsWith("/ws"), `Expected /ws suffix, got ${resolved}`);
  assert(resolved.startsWith("ws://") || resolved.startsWith("wss://"), "ws protocol");
});

test("blackbox.BlackboxBuffer & generateTelemetryCsv format rows", () => {
  const buf = new BlackboxBuffer();
  buf.push({ tMs: 100, mode: "FOLLOW", active: true, targetLocked: true, errX: 0.01, errY: 0.0, errDist: 0.0, leftX: 0, leftY: 0, rightX: 0, rightY: 0 });
  const csv = generateTelemetryCsv(buf.getAll());
  assert(csv.includes("FOLLOW") && csv.split("\n").length >= 2, "CSV has header and row");
});

const listEl = document.getElementById("selftestList");
const sumEl = document.getElementById("selftestSummary");
const badgeEl = document.getElementById("selftestBadge");

let passed = 0;
for (const r of results) {
  if (r.ok) passed += 1;
  const li = document.createElement("li");
  li.textContent = `${r.ok ? "PASS" : "FAIL"} — ${r.name}${r.ok ? "" : `: ${r.msg}`}`;
  li.style.color = r.ok ? "#30D158" : "#FF453A";
  listEl.appendChild(li);
}

const allOk = passed === results.length;
sumEl.className = `alert-box ${allOk ? "alert-ok" : "alert-critical"}`;
sumEl.textContent = `${passed}/${results.length} öz-test geçti.`;
badgeEl.className = `badge ${allOk ? "badge-ok" : "badge-crit"}`;
badgeEl.textContent = allOk ? "TÜMÜ GEÇTİ" : "HATA VAR";
