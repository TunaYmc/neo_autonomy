/** Browser self-tests for Liquid Glass UI & Flight Simulator modules. */

import { computeHudTransform, clientToLogical } from "./js/canvasHud.js";
import {
  VIEWPORT_WIDTH,
  VIEWPORT_HEIGHT,
  createInitialSimState,
  isPointOccludedBy3DWorld,
  projectWorldToScreen,
  unprojectScreenToGround,
  rayIntersectsAABB,
  computePDControl,
  stepSimulator,
  triggerEmergencyStop,
  PROFILE_PRESETS,
} from "./js/flightEngine.js";
import { GcsWsClient } from "./js/wsClient.js";
import { BlackboxBuffer, generateTelemetryCsv } from "./js/blackbox.js";
import {
  DEFAULT_SCENE_CAMERA,
  computeMjpegWarmupState,
  isBoxExcludedByHudZones,
  projectBboxToGround,
} from "./js/sceneview/math.js";
import { SceneObjectTracker } from "./js/sceneview/tracker.js";
import { FALLBACK_MANIFEST } from "./js/sceneview/assets.js";
import { SCENE_VIEW_ENABLED } from "./js/sceneview/index.js";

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

test("sceneview.math round-trip 3D->2D->ground projection within tolerance", () => {
  const drone = { x: 0, y: 0, z: 3.5 };
  const worldPt = { x: 2.4, y: 9.0, z: 0.0 };
  const p = projectWorldToScreen(worldPt, drone, 0);
  assert(p.visible, "world point should be visible");
  const box = [p.x - 25, p.y - 120, p.x + 25, p.y];
  const g = projectBboxToGround(box, VIEWPORT_WIDTH, VIEWPORT_HEIGHT, DEFAULT_SCENE_CAMERA, "person");
  assert(g !== null, "ground projection succeeds");
  approx(g.x, 2.4, 0.25);
  approx(g.z, 9.0, 0.35);
});

test("sceneview.math cropRect, HUD exclusion zones, height cross-check, horizon/NaN safety", () => {
  const gFull = projectBboxToGround([610, 180, 670, 380], 1280, 576, DEFAULT_SCENE_CAMERA, "person");
  const gCrop = projectBboxToGround(
    [610, 180, 670, 380],
    1280,
    576,
    { ...DEFAULT_SCENE_CAMERA, cropRect: { x: 0.1, y: 0.1, w: 0.8, h: 0.8 } },
    "person",
  );
  assert(gFull && gCrop && gFull.z !== gCrop.z, "cropRect shifts projection");
  const excluded = isBoxExcludedByHudZones(
    [20, 420, 110, 520],
    1280,
    576,
    { x: 0, y: 0, w: 1, h: 1 },
    [{ x: 0, y: 0.7, w: 0.15, h: 0.3 }],
  );
  assert(excluded === true, "box inside HUD exclusion zone is filtered");
  const mismatch = projectBboxToGround([600, 490, 680, 520], 1280, 576, DEFAULT_SCENE_CAMERA, "person");
  assert(mismatch && mismatch.confidence < 1.0, "height mismatch lowers confidence");
  const horizon = projectBboxToGround([620, 20, 660, 80], 1280, 576, { ...DEFAULT_SCENE_CAMERA, pitchRad: 0.0 }, "person");
  assert(horizon && horizon.horizonFallback && Number.isFinite(horizon.z) && horizon.z > 0, "horizon ray safe fallback");
  assert(projectBboxToGround([0, 0, 0, 0], 1280, 576, DEFAULT_SCENE_CAMERA, "person") === null, "zero-area rejected");
  assert(projectBboxToGround([-100, -100, -10, -10], 1280, 576, DEFAULT_SCENE_CAMERA, "person") === null, "out-of-frame rejected");
});

test("sceneview.tracker teleport guard, -1 association, 1.5s fade & heading hysteresis", () => {
  const tr = new SceneObjectTracker();
  const det1 = [{ track_id: 42, cls_id: 0, bbox: [610, 200, 670, 380] }];
  let out = tr.update(det1, 1280, 576, DEFAULT_SCENE_CAMERA, 1000, null);
  assert(out.length === 1, "detection tracked");
  const origX = out[0].x;
  // Teleport > 8m ignored on first strike (position stays near origX)
  out = tr.update([{ track_id: 42, cls_id: 0, bbox: [20, 140, 80, 220] }], 1280, 576, DEFAULT_SCENE_CAMERA, 1050, null);
  assert(out.length === 1 && Math.abs(out[0].x - origX) < 1.0, "teleport guard ignores single-frame jump");
  // Loss tolerance 1.5s fade
  out = tr.update([], 1280, 576, DEFAULT_SCENE_CAMERA, 1800, null);
  assert(out.length === 1 && out[0].fadeAlpha < 1.0 && out[0].fadeAlpha > 0.0, "fades during 1.5s tolerance");
  out = tr.update([], 1280, 576, DEFAULT_SCENE_CAMERA, 3000, null);
  assert(out.length === 0, "removed after >1.5s");
});

test("sceneview.tracker prevents cloning on ID switch and highlights lockedBox", () => {
  const tr = new SceneObjectTracker();
  let out = tr.update([{ track_id: 1, cls_id: 0, bbox: [610, 200, 670, 380] }], 1280, 576, DEFAULT_SCENE_CAMERA, 1000, null, { x1: 610, y1: 200, x2: 670, y2: 380 });
  assert(out.length === 1 && out[0].isLocked === true, "lockedBox marks target as locked");
  // ByteTrack switches ID 1 -> 4 at almost same position: must adopt instead of cloning
  out = tr.update([{ track_id: 4, cls_id: 0, bbox: [612, 200, 672, 380] }], 1280, 576, DEFAULT_SCENE_CAMERA, 1050, null, { x1: 612, y1: 200, x2: 672, y2: 380 });
  assert(out.length === 1 && out[0].trackId === 4 && out[0].isLocked === true, "ID switch must not clone person");
  const pred = tr.predictStep(0.016);
  assert(pred.length === 1 && Number.isFinite(pred[0].x) && Number.isFinite(pred[0].z), "predictStep keeps valid coordinates");
});

test("sceneview manifest fallback, warmup window & SCENE_VIEW_ENABLED flag", () => {
  assert(Boolean(FALLBACK_MANIFEST.classes.car && FALLBACK_MANIFEST.classes.person), "fallback manifest has core classes");
  assert(computeMjpegWarmupState(1000, 1500, 1500) === true, "warmup active inside 1.5s");
  assert(computeMjpegWarmupState(1000, 2600, 1500) === false, "warmup ends after 1.5s");
  assert(typeof SCENE_VIEW_ENABLED === "boolean", "SCENE_VIEW_ENABLED flag exported");
});

test("sceneview.tracker syncOffsetMs forward prediction & flightEngine emergency/car fixes", () => {
  const tr = new SceneObjectTracker();
  tr.update([{ track_id: 7, cls_id: 2, bbox: [580, 220, 700, 340] }], 1280, 576, DEFAULT_SCENE_CAMERA, 1000, 7);
  const moved = tr.update([{ track_id: 7, cls_id: 2, bbox: [590, 210, 710, 330] }], 1280, 576, DEFAULT_SCENE_CAMERA, 1100, 7);
  const lead = tr.getSortedTracks(250);
  assert(moved.length === 1 && lead.length === 1 && lead[0].isLocked === true, "locked track kept with syncOffsetMs");
  assert(lead[0].z !== moved[0].z || lead[0].x !== moved[0].x, "syncOffsetMs shifts predicted position");

  let sim = createInitialSimState();
  sim.scenario = "car";
  sim.lockedTargetId = "person_1";
  const carRes = stepSimulator(sim, { flightMode: "Follow", profile: "Dengeli", scenario: "car", isTracking: false }, {}, 1 / 60, false);
  assert(carRes.nextState.lockedTargetId === "person_1", "car scenario preserves manual target lock");

  sim.cmdDelayQueue = [{ yaw: 0.5, pitch: 0.5, roll: 0, throttle: 0 }];
  sim.droneYawRate = 45;
  const estop = triggerEmergencyStop(sim, 2000);
  assert(Array.isArray(estop.cmdDelayQueue) && estop.cmdDelayQueue.length === 0, "emergency stop clears cmdDelayQueue");
  assert(estop.droneYawRate === 0, "emergency stop zeros droneYawRate");
});

test("deep audit: unprojectScreenToGround, roll sign, diagonal wall AABB, NaN guard & world-frame tracker", () => {
  const unproj = unprojectScreenToGround(VIEWPORT_WIDTH / 2, VIEWPORT_HEIGHT / 2, { x: 0, y: 0, z: 3.2 }, 0, 0.875);
  assert(unproj.y > 5.5 && unproj.y < 8.5, `center unproject depth should be ~6.97m, got ${unproj.y}`);

  const p0 = projectWorldToScreen({ x: 3, y: 8, z: 1 }, { x: 0, y: 0, z: 3.2 }, 0, -0.34, 0, 0);
  const pRoll = projectWorldToScreen({ x: 3, y: 8, z: 1 }, { x: 0, y: 0, z: 3.2 }, 0, -0.34, 0, 15);
  assert(pRoll.y < p0.y, "positive droneRollDeg lifts right-side target up on screen (smaller sy)");

  const wallHit = rayIntersectsAABB({ x: 0, y: 0, z: 1 }, { x: 8, y: 8, z: 1 }, 4, 4, 1, 2.2, 0.45, 2.5, Math.PI / 4);
  assert(wallHit === true, "diagonal occlusion wall intersects LOS");

  const nanProj = projectBboxToGround([580, 220, 700, 340], 1280, 576, { camHeightM: NaN, pitchRad: NaN, focalPx: NaN, k1: NaN }, "person");
  assert(nanProj !== null && Number.isFinite(nanProj.x) && Number.isFinite(nanProj.z), "NaN camCfg falls back safely");

  const tr = new SceneObjectTracker();
  tr.update([{ track_id: 9, cls_id: 0, bbox: [610, 220, 670, 360] }], 1280, 576, DEFAULT_SCENE_CAMERA, 1000, null, null, { x: 0, y: 0, yawRad: 0 });
  const predLead = tr.predictStep(0.016, 200, { x: 0, y: 0, yawRad: 0.2 }, 1050);
  assert(predLead.length === 1 && Number.isFinite(predLead[0].x), "predictStep with syncOffsetMs and dronePose succeeds");

  // Phase 3 regressions: above-horizon unproject clamps to 38m (no 2.5m nose teleport) & missing followDistanceMultiplier never produces NaN
  const skyPt = unprojectScreenToGround(VIEWPORT_WIDTH / 2, 10, { x: 0, y: 0, z: 3.5 }, 0, 0);
  assert(Number.isFinite(skyPt.y) && skyPt.y >= 30.0, `above-horizon unproject must stay far, got ${skyPt.y}`);
  const sNoDist = createInitialSimState();
  sNoDist.trackState = "LOCKED";
  const rNoDist = stepSimulator(sNoDist, { flightMode: "Follow", profile: "Dengeli", isTracking: true }, {}, 1 / 60, false);
  assert(Number.isFinite(rNoDist.nextState.errDist) && Number.isFinite(rNoDist.nextState.dronePos.x), "missing followDistanceMultiplier must not poison physics with NaN");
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
