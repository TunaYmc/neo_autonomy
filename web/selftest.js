/** Browser self-tests for Liquid Glass UI & Flight Simulator modules. */

import { computeHudTransform, clientToLogical } from "./js/canvasHud.js";
import {
  VIEWPORT_WIDTH,
  VIEWPORT_HEIGHT,
  createInitialSimState,
  isPointOccludedBy3DWorld,
  projectWorldToScreen,
  computePDControl,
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
  assert(s.trackState === "IDLE", "initial trackState=IDLE");
  const params = {
    flightMode: "Follow",
    profile: "Dengeli",
    followDistanceMultiplier: 1.0,
    maxSpeedPct: PROFILE_PRESETS.Dengeli.maxSpeedPct,
    allowedClasses: new Set(["person"]),
    isTracking: true,
    orbitDir: 1,
    orbitSpeed: 0.15,
    noiseDeadband: 0.035,
    circleDistDeadzone: 0.08,
    minStick: 0.15,
    circleYawFfGain: 0.32,
  };
  const { nextState } = stepSimulator(s, params, {}, 1 / 60, false);
  assert(Number.isFinite(nextState.pitch) && Number.isFinite(nextState.yaw), "finite sticks");
  assert(Number.isFinite(nextState.distance3dM) && nextState.distance3dM > 0, "finite 3D distance");
});

test("flightEngine 3D FOV projection & 4-axis PD throttle", () => {
  const behind = projectWorldToScreen({ x: 0, y: -5, z: 0.875 }, { x: 0, y: 0, z: 3.2 }, 0);
  assert(behind.visible === false, "target behind drone is hidden");

  const pd = computePDControl(0, 0, 0, 0, 0.016, {
    isTracking: true,
    flightMode: "Follow",
    profile: "Dengeli",
    maxSpeedPct: 60,
  }, "LOCKED", 0.5, 0.5);
  assert(pd.rawThrottle > 0.1, "errY > 0 produces positive throttle");
});

test("flightEngine simulated RTH climbs and transitions cleanly", () => {
  const s = createInitialSimState();
  s.dronePos = { x: 10, y: 10, z: 3.0 };
  const { nextState } = stepSimulator(s, {
    flightMode: "Follow",
    profile: "Dengeli",
    followDistanceMultiplier: 1.0,
    maxSpeedPct: 60,
    simRthActive: true,
  }, new Set(), 0.02, false);
  assert(nextState.simRthState === "ASCENDING", "RTH starts ASCENDING");
  assert(nextState.throttle > 0, "RTH climb produces positive throttle");
});

test("flightEngine CIRCLE mode holds target smoothly near center without oscillation", () => {
  let s = createInitialSimState();
  s.trackState = "LOCKED";
  s.emaBbox = { ...s.targets[0].bbox };
  const params = {
    flightMode: "Circle",
    profile: "Dengeli",
    followDistanceMultiplier: 1.0,
    maxSpeedPct: 60,
    orbitDirection: 1,
    orbitSpeedPct: 20,
    isTracking: true,
    scenario: "idle",
  };
  for (let i = 0; i < 180; i++) {
    params.externalDetections = [{ ...s.targets[0].bbox, className: 'person', conf: .9 }];
    s = stepSimulator(s, params, {}, 1 / 60, false).nextState;
  }
  assert(Math.abs(s.errX) < 0.05, `Expected |errX| < 0.05 in CIRCLE, got ${s.errX}`);
  assert(s.droneYawDeg > 5 && s.droneYawDeg < 355, `Expected continuous yaw rotation, got ${s.droneYawDeg}`);
});

test("flightEngine 3D ray-box occlusion & 3 multi-targets", () => {
  const s = createInitialSimState();
  assert(Array.isArray(s.targets) && s.targets.length === 3, "3 multi-targets seeded");
  // Target placed behind building at (0, 24)
  const blocked = isPointOccludedBy3DWorld({ x: 0, y: 0, z: 3.2 }, { x: 0, y: 30, z: 0.9 });
  assert(blocked === true, "building blocks line-of-sight");
  const clear = isPointOccludedBy3DWorld({ x: 0, y: 0, z: 3.2 }, { x: 0, y: 6.5, z: 0.9 });
  assert(clear === false, "clear line-of-sight");
});

test("flightEngine externalDetections overrides 3D ground-truth bbox when YOLO misses", () => {
  const s = createInitialSimState();
  s.trackState = "LOCKED";
  s.emaBbox = { ...s.targets[0].bbox };
  const { nextState } = stepSimulator(s, {
    flightMode: "Follow",
    profile: "Dengeli",
    followDistanceMultiplier: 1.0,
    maxSpeedPct: 55,
    isTracking: true,
    externalDetections: [],
  }, {}, 1 / 60, false);
  assert(nextState.trackState === "KALMAN_COAST", "empty YOLO detections trigger KALMAN_COAST");
  assert(nextState.rawBbox === null, "rawBbox is null when YOLO returns nothing");
});

test("simulation does not replace a person with a different YOLO class", () => {
  const s = createInitialSimState();
  s.trackState = "LOCKED";
  s.emaBbox = { ...s.targets[0].bbox };
  const { nextState } = stepSimulator(s, {
    flightMode: "Follow", profile: "Dengeli", isTracking: true,
    allowedClasses: new Set(["person", "car"]),
    externalDetections: [{ ...s.targets[0].bbox, className: "car", conf: 0.9 }],
  }, {}, 1 / 60, false);
  assert(nextState.rawBbox === null, "different class must not replace locked person");
  assert(nextState.trackState === "KALMAN_COAST", "unmatched person enters coast");
});

test("flightEngine.triggerEmergencyStop zeros sticks and halts tracking", () => {
  const s = createInitialSimState();
  s.yaw = 0.5;
  s.pitch = -0.4;
  const stopped = triggerEmergencyStop(s, performance.now());
  assert(stopped.lastEmergencyAtMs !== null, "emergency time set");
  approx(stopped.yaw, 0);
  approx(stopped.pitch, 0);
});

test("simulator uses supplied Python controller output", () => {
  const sim = createInitialSimState();
  const params = { flightMode: "Follow", profile: "Dengeli", maxSpeedPct: 40, followDistanceMultiplier: 1, isTracking: true, allowedClasses: new Set(["person"]), externalControl: { yaw: 0.12, pitch: -0.08, roll: 0, throttle: 0 } };
  const { nextState } = stepSimulator(sim, params, {}, 1 / 60, false);
  approx(nextState.yaw, 0.12, 0.001);
  approx(nextState.pitch, -0.08, 0.001);
});

test("flightEngine.stepSimulator updates 4-axis camera motion (Yaw/Throttle + Roll/Pitch)", () => {
  let s = createInitialSimState();
  const startAlt = s.altitudeM;
  s.manualStickOverride = { leftX: 0.8, leftY: 0.6, rightX: 0.7, rightY: 0.9 };
  const params = {
    flightMode: "Manual",
    profile: "Dengeli",
    maxSpeedPct: 80,
    followDistanceMultiplier: 1.0,
    orbitDirection: 1,
    orbitSpeedPct: 20,
    isTracking: false,
    preApproachActive: false,
  };
  for (let i = 0; i < 10; i++) {
    s = stepSimulator(s, params, {}, 1 / 60, false).nextState;
  }
  assert(s.droneYawDeg > 0, "Left stick Yaw rotates camera heading");
  assert(s.altitudeM > startAlt, "Left stick Throttle climbs altitude");
  assert(s.worldLateralM > 0 && s.droneRollDeg > 0, "Right stick Roll strafes and banks");
  assert(s.worldForwardM > 0 && s.dronePitchDeg > 0, "Right stick Pitch moves forward and pitches");
});

test("wsClient.GcsWsClient resolves relative /ws URL", () => {
  const client = new GcsWsClient({});
  const resolved = client._resolveWsUrl("/ws");
  assert(resolved.endsWith("/ws"), `Expected /ws suffix, got ${resolved}`);
  assert(resolved.startsWith("ws://") || resolved.startsWith("wss://"), "ws protocol");
});

test("blackbox.BlackboxBuffer & generateTelemetryCsv format rows", () => {
  const buf = new BlackboxBuffer();
  buf.push({ timestamp_ms: 100, dt_ms: 16, flight_mode: "FOLLOW", track_state: "LOCKED", err_x: 0.01, err_dist: 0, post_slew_yaw: 0, post_slew_pitch: 0, post_slew_roll: 0, cmd_jerk: 0, adb_left_x: 0, adb_left_y: 0, adb_right_x: 0, adb_right_y: 0 });
  const csv = generateTelemetryCsv(buf.getFrames());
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
