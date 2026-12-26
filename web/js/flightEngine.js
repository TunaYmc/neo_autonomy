// ============================================================================
// DJI Neo Autonomy — 60 FPS Closed-Loop 3D Flight Physics & PD Control Engine
// ============================================================================

export const VIEWPORT_WIDTH = 1280;
export const VIEWPORT_HEIGHT = 576;
export const FOCAL_PX = 816;
export const GIMBAL_PITCH_RAD = -0.34;

export const INPUT_NOISE_DEADBAND = 0.035;
export const CIRCLE_DIST_DEADZONE = 0.08;
export const MIN_EFFECTIVE_STICK = 0.15;
export const CIRCLE_YAW_FF_GAIN = 0.32;
export const BASE_BBOX_HEIGHT_PX = 210;
export const BASE_BBOX_WIDTH_PX = 96;

export const DEFAULT_CALIBRATION = {
  left: { centerX: 256, centerY: 428, radius: 105 },
  right: { centerX: 1024, centerY: 428, radius: 105 },
};

export const PROFILE_PRESETS = {
  Sinematek: {
    name: 'Sinematek',
    maxSpeedPct: 35,
    maxHorizMs: 3.5,
    maxVertMs: 0.5,
    expo: 0.35,
    accelSlew: 1.65,
    decelSlew: 5.2,
    description: 'Pürüzsüz film takibi · Cine 0.5 m/s gaz · 3.5 m/s yatay',
  },
  Dengeli: {
    name: 'Dengeli',
    maxSpeedPct: 55,
    maxHorizMs: 6.0,
    maxVertMs: 2.0,
    expo: 0.28,
    accelSlew: 2.35,
    decelSlew: 7.2,
    description: 'DJI Neo Normal · 2.0 m/s gaz · 6.0 m/s yatay limit',
  },
  Dinamik: {
    name: 'Dinamik',
    maxSpeedPct: 80,
    maxHorizMs: 6.0,
    maxVertMs: 2.0,
    expo: 0.2,
    accelSlew: 3.4,
    decelSlew: 10.5,
    description: 'Yüksek çeviklik · 2.0 m/s gaz · 6.0 m/s DJI Fly tavanı',
  },
};

export const CLASS_LABELS_TR = {
  person: 'İnsan',
  car: 'Otomobil',
  motorcycle: 'Motosiklet',
  bicycle: 'Bisiklet',
  truck: 'Kamyon',
  bus: 'Otobüs',
  boat: 'Tekne',
};

export const WIND_MODES = {
  off: { label: 'Kapalı', speedMs: 0 },
  light: { label: 'Hafif (3 m/s)', speedMs: 3.0 },
  strong: { label: 'Sert (7 m/s)', speedMs: 7.0 },
};

export const SIM_SCENARIOS = {
  idle: { label: 'Durgun' },
  walk: { label: 'Yürüyüş' },
  sprint: { label: 'Hızlı Koşu' },
  zigzag: { label: 'Ani Dönüş' },
  car: { label: 'Araç Takibi' },
};

export const WORLD_LANDMARKS = [
  { x: -16, y: 18, sx: 4.5, sy: 4.5, sz: 7.5, type: 'building' },
  { x: 18, y: 20, sx: 5.2, sy: 4.0, sz: 9.0, type: 'building' },
  { x: 20, y: -12, sx: 4.0, sy: 5.0, sz: 6.5, type: 'building' },
  { x: -18, y: -14, sx: 5.0, sy: 4.2, sz: 8.2, type: 'building' },
  { x: 0, y: 24, sx: 6.0, sy: 3.6, sz: 5.5, type: 'building' },
  { x: -12, y: 8, sx: 1.4, sy: 1.4, sz: 3.6, type: 'tree' },
  { x: 13, y: 6, sx: 1.4, sy: 1.4, sz: 3.4, type: 'tree' },
  { x: 11, y: -6, sx: 1.4, sy: 1.4, sz: 3.8, type: 'tree' },
  { x: -10, y: -8, sx: 1.4, sy: 1.4, sz: 3.2, type: 'tree' },
];

export function rayIntersectsAABB(origin, target, cx, cy, cz, sx, sy, sz, yawRad = 0) {
  const cos = Math.cos(yawRad);
  const sin = Math.sin(yawRad);
  const ox0 = origin.x - cx;
  const oy0 = origin.y - cy;
  const tx0 = target.x - cx;
  const ty0 = target.y - cy;
  const o = {
    x: ox0 * cos - oy0 * sin,
    y: ox0 * sin + oy0 * cos,
    z: origin.z - cz,
  };
  const p = {
    x: tx0 * cos - ty0 * sin,
    y: tx0 * sin + ty0 * cos,
    z: target.z - cz,
  };
  const d = { x: p.x - o.x, y: p.y - o.y, z: p.z - o.z };
  const half = { x: sx / 2, y: sy / 2, z: sz / 2 };

  let tMin = 0.02;
  let tMax = 0.98;
  for (const axis of ['x', 'y', 'z']) {
    const dir = d[axis];
    const orig = o[axis];
    const h = half[axis];
    if (Math.abs(dir) < 1e-6) {
      if (orig < -h || orig > h) return false;
    } else {
      let t1 = (-h - orig) / dir;
      let t2 = (h - orig) / dir;
      if (t1 > t2) {
        const tmp = t1;
        t1 = t2;
        t2 = tmp;
      }
      tMin = Math.max(tMin, t1);
      tMax = Math.min(tMax, t2);
      if (tMin > tMax) return false;
    }
  }
  return tMin <= tMax;
}

export function isPointOccludedBy3DWorld(dronePos, targetPos, occlusionWall = null) {
  for (const lm of WORLD_LANDMARKS) {
    const w = lm.type === 'tree' ? lm.sx * 2 : lm.sx;
    const d = lm.type === 'tree' ? lm.sy * 2 : lm.sy;
    if (rayIntersectsAABB(dronePos, targetPos, lm.x, lm.y, lm.sz / 2, w, d, lm.sz, 0)) {
      return true;
    }
  }
  if (occlusionWall) {
    if (
      rayIntersectsAABB(
        dronePos,
        targetPos,
        occlusionWall.x,
        occlusionWall.y,
        occlusionWall.z,
        occlusionWall.sx,
        occlusionWall.sy,
        occlusionWall.sz,
        occlusionWall.yaw || 0,
      )
    ) {
      return true;
    }
  }
  return false;
}

export function clamp(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

export function projectWorldToScreen(
  worldPt,
  dronePos,
  droneYawRad,
  gimbalPitchRad = GIMBAL_PITCH_RAD,
  dronePitchDeg = 0,
  droneRollDeg = 0,
) {
  const dx = worldPt.x - dronePos.x;
  const dy = worldPt.y - dronePos.y;
  const dz = worldPt.z - dronePos.z;

  const sinY = Math.sin(droneYawRad);
  const cosY = Math.cos(droneYawRad);
  const forward = dx * sinY + dy * cosY;
  const right = dx * cosY - dy * sinY;
  const up = dz;

  const camPitch = gimbalPitchRad + (dronePitchDeg * Math.PI) / 180 * 0.35;
  const cosP = Math.cos(camPitch);
  const sinP = Math.sin(camPitch);
  const depth = forward * cosP + up * sinP;
  const camUp = -forward * sinP + up * cosP;

  const rollRad = ((droneRollDeg * Math.PI) / 180) * 0.45;
  const cosR = Math.cos(rollRad);
  const sinR = Math.sin(rollRad);
  const rotRight = right * cosR - camUp * sinR;
  const rotUp = right * sinR + camUp * cosR;

  if (depth <= 0.65) {
    return { x: VIEWPORT_WIDTH / 2, y: VIEWPORT_HEIGHT / 2, depth: 0.65, visible: false, scale: 0 };
  }

  const sx = VIEWPORT_WIDTH / 2 + (rotRight / depth) * FOCAL_PX;
  const sy = VIEWPORT_HEIGHT / 2 - (rotUp / depth) * FOCAL_PX;
  const visible =
    sx >= -50 &&
    sx <= VIEWPORT_WIDTH + 50 &&
    sy >= -50 &&
    sy <= VIEWPORT_HEIGHT + 50;

  return {
    x: sx,
    y: sy,
    depth,
    visible,
    scale: clamp(6.8 / depth, 0.25, 2.4),
  };
}

export function unprojectScreenToGround(sx, sy, dronePos, droneYawRad, targetZ = 0.875) {
  const dZ = targetZ - dronePos.z;
  const normX = (sx - VIEWPORT_WIDTH / 2) / FOCAL_PX;
  const normY = (VIEWPORT_HEIGHT / 2 - sy) / FOCAL_PX;
  const cosP = Math.cos(GIMBAL_PITCH_RAD);
  const sinP = Math.sin(GIMBAL_PITCH_RAD);
  const denom = normY * cosP + sinP;
  // Below-horizon rays have denom < -0.08 when dZ < 0; clamp above-horizon rays to max range (38m)
  const depth =
    dZ < 0
      ? (denom < -0.08 ? clamp(dZ / denom, 2.5, 38.0) : 38.0)
      : (Math.abs(denom) > 0.08 ? clamp(dZ / denom, 2.5, 38.0) : 38.0);
  const forward = depth * cosP - normY * depth * sinP;
  const right = normX * depth;
  const sinY = Math.sin(droneYawRad);
  const cosY = Math.cos(droneYawRad);
  return {
    x: dronePos.x + forward * sinY + right * cosY,
    y: dronePos.y + forward * cosY - right * sinY,
    z: targetZ,
  };
}

export function computeTargetBbox(cx, cy, scale, targetClass = 'person') {
  const isVehicle = targetClass === 'car' || targetClass === 'truck' || targetClass === 'bus';
  const w = (isVehicle ? BASE_BBOX_WIDTH_PX * 1.95 : BASE_BBOX_WIDTH_PX) * scale;
  const h = (isVehicle ? BASE_BBOX_HEIGHT_PX * 0.72 : BASE_BBOX_HEIGHT_PX) * scale;
  return {
    x1: cx - w / 2,
    y1: cy - h / 2,
    x2: cx + w / 2,
    y2: cy + h / 2,
    className: targetClass,
    label: CLASS_LABELS_TR[targetClass] || targetClass,
    conf: 0.92,
    hsvScore: 0.98,
  };
}

export function createInitialSimState() {
  const dronePos = { x: 0, y: 0, z: 3.2 };
  const homePos = { x: 0, y: 0, z: 0 };
  const seedTargets = [
    {
      id: 'person_1',
      className: 'person',
      label: 'İnsan #1',
      jacketColor: '#0A84FF',
      pantsColor: '#1B365D',
      shoeColor: '#E5E7EB',
      armColor: '#409CFF',
      pos: { x: 0, y: 6.5, z: 0.875 },
      vx: 0,
      vy: 0,
    },
    {
      id: 'person_2',
      className: 'person',
      label: 'İnsan #2',
      jacketColor: '#FF9F0A',
      pantsColor: '#272A30',
      shoeColor: '#E5E7EB',
      armColor: '#FFD60A',
      pos: { x: -4.2, y: 9.5, z: 0.875 },
      vx: 0,
      vy: 0,
    },
    {
      id: 'car_1',
      className: 'car',
      label: 'Otomobil #3',
      jacketColor: '#30D158',
      armColor: '#30D158',
      pos: { x: 5.8, y: 12.0, z: 0.68 },
      vx: 0,
      vy: 0,
    },
  ];
  const targets = seedTargets.map((t) => {
    const p = projectWorldToScreen(t.pos, dronePos, 0);
    return {
      ...t,
      screenX: p.x,
      screenY: p.y,
      scale: p.scale,
      visible: p.visible,
      occluded: false,
      bbox: p.visible ? computeTargetBbox(p.x, p.y, p.scale, t.className) : null,
    };
  });
  const primary = targets[0];
  return {
    dronePos,
    targetPos: { ...primary.pos },
    homePos,
    targets,
    lockedTargetId: 'person_1',
    droneYawRad: 0,
    targetX: primary.screenX,
    targetY: primary.screenY,
    targetScale: primary.scale,
    targetVisible: true,
    targetClass: 'person',
    targetVx: 0,
    targetVy: 0,
    autoWalk: false,
    scenario: 'idle',
    windMode: 'off',
    windSpeedMs: 0,
    walkPhase: 0,
    occlusionRemainingSec: 0,
    occlusionObstacleX: -200,
    occlusionWall: null,
    trackState: 'IDLE',
    simRthState: 'INACTIVE',
    simRthScanTimer: 0,
    coastElapsedSec: 0,
    lostElapsedSec: 0,
    emaBbox: null,
    rawBbox: null,
    kalmanPredBbox: null,
    kalmanVx: 0,
    kalmanVy: 0,
    prevErrX: 0,
    prevErrY: 0,
    prevErrDist: 0,
    yaw: 0,
    throttle: 0,
    roll: 0,
    pitch: 0,
    prevYaw: 0,
    prevPitch: 0,
    prevRoll: 0,
    cmdJerk: 0,
    dronePitchDeg: 0,
    droneRollDeg: 0,
    droneYawDeg: 0,
    droneYawRate: 0,
    worldForwardM: 0,
    worldLateralM: 0,
    distance3dM: 6.9,
    homeDistanceM: 0,
    batteryPct: 88.0,
    altitudeM: 3.2,
    speedMs: 0.0,
    errX: 0,
    errY: 0,
    errDist: 0,
    yoloInfMs: 11.4,
    frameAgeMs: 4.2,
    manualStickOverride: null,
    cmdDelayQueue: [],
    lastEmergencyAtMs: null,
  };
}

export function applySoftDeadzone(rawSignal, noiseDeadband, maxScale, expo) {
  const absVal = Math.abs(rawSignal);
  if (absVal < noiseDeadband) {
    return 0;
  }
  const sign = Math.sign(rawSignal);
  const norm = clamp((absVal - noiseDeadband) / (1 - noiseDeadband), 0, 1);
  const curved = (1 - expo) * norm + expo * norm * norm * norm;
  const compensated = MIN_EFFECTIVE_STICK + curved * (1 - MIN_EFFECTIVE_STICK);
  return sign * clamp(compensated * maxScale, 0, maxScale);
}

export function applyAsymmetricSlew(current, target, dtSec, accelSlewPerSec, decelSlewPerSec) {
  const diff = target - current;
  const isReturningOrReversing =
    Math.abs(target) < Math.abs(current) || Math.sign(target) !== Math.sign(current);
  const rate = isReturningOrReversing ? decelSlewPerSec : accelSlewPerSec;
  const maxStep = rate * dtSec;

  if (Math.abs(diff) <= maxStep) {
    return target;
  }
  return current + Math.sign(diff) * maxStep;
}

export function computePDControl(
  errX,
  errDist,
  prevErrX,
  prevErrDist,
  dtSec,
  params,
  trackState,
  errY = 0,
  prevErrY = 0,
) {
  const safeDt = Math.max(dtSec, 0.008);
  const preset = PROFILE_PRESETS[params.profile] || PROFILE_PRESETS.Dengeli;
  const speedScale = clamp(params.maxSpeedPct / 100, 0.1, 1.0);

  const dErrX = clamp((errX - prevErrX) / safeDt, -3, 3);
  const dErrY = clamp((errY - prevErrY) / safeDt, -3, 3);
  const dErrDist = clamp((errDist - prevErrDist) / safeDt, -3, 3);

  if (!params.isTracking) {
    if (params.preApproachActive && trackState === 'LOCKED') {
      if (Math.abs(errDist) <= INPUT_NOISE_DEADBAND) {
        return {
          rawYaw: 0,
          rawPitch: 0,
          rawRoll: 0,
          rawThrottle: 0,
          preApproachSettled: true,
        };
      }
      const pPitch = errDist * 1.45;
      const dPitch = dErrDist * 0.14;
      const pitchCmd = applySoftDeadzone(
        clamp(pPitch + dPitch, -1, 1),
        INPUT_NOISE_DEADBAND,
        speedScale,
        preset.expo,
      );
      return {
        rawYaw: 0,
        rawPitch: pitchCmd,
        rawRoll: 0,
        rawThrottle: 0,
        preApproachSettled: false,
      };
    }

    return {
      rawYaw: 0,
      rawPitch: 0,
      rawRoll: 0,
      rawThrottle: 0,
      preApproachSettled: false,
    };
  }

  if (trackState === 'IDLE' || trackState === 'LOST') {
    return {
      rawYaw: 0,
      rawPitch: 0,
      rawRoll: 0,
      rawThrottle: 0,
      preApproachSettled: false,
    };
  }

  if (trackState === 'RTH_SCAN') {
    return {
      rawYaw: 0.28 * speedScale,
      rawPitch: 0,
      rawRoll: 0,
      rawThrottle: 0,
      preApproachSettled: false,
    };
  }

  if (params.flightMode === 'Manual') {
    return {
      rawYaw: 0,
      rawPitch: 0,
      rawRoll: 0,
      rawThrottle: 0,
      preApproachSettled: false,
    };
  }

  const coastDamp = trackState === 'KALMAN_COAST' ? 0.72 : 1.0;

  const pYaw = errX * 1.65;
  const dYaw = dErrX * 0.16;
  const pdYaw = applySoftDeadzone(
    clamp(pYaw + dYaw, -1, 1),
    INPUT_NOISE_DEADBAND,
    speedScale,
    preset.expo,
  );

  // 4th axis: Vertical centering (errY -> Throttle / altitude)
  const pThr = errY * 1.15;
  const dThr = dErrY * 0.12;
  const thrCmd = applySoftDeadzone(
    clamp(pThr + dThr, -1, 1),
    INPUT_NOISE_DEADBAND * 1.4,
    speedScale * 0.65,
    preset.expo,
  );

  if (params.flightMode === 'Follow') {
    const pPitch = errDist * 1.45;
    const dPitch = dErrDist * 0.14;
    const pitchCmd = applySoftDeadzone(
      clamp(pPitch + dPitch, -1, 1),
      INPUT_NOISE_DEADBAND,
      speedScale,
      preset.expo,
    );

    return {
      rawYaw: pdYaw * coastDamp,
      rawPitch: pitchCmd * coastDamp,
      rawRoll: 0,
      rawThrottle: thrCmd * coastDamp,
      preApproachSettled: false,
    };
  }

  // Circle mode: continuous smooth PD + exact 3D kinematic yaw feedforward (no bang-bang step jump)
  const orbitMag = clamp(params.orbitSpeedPct / 100, 0.05, 0.5);
  const rawRoll = clamp(params.orbitDirection * orbitMag * clamp(speedScale / 0.55, 0.5, 1.35), -0.65, 0.65);

  const horizDist = Math.max(2.5, Number.isFinite(params.horizDistM) ? params.horizDistM : 6.5);
  const maxHoriz = preset.maxHorizMs || 6.0;
  const kinematicYawFf = -(rawRoll * maxHoriz) / (horizDist * ((72 * Math.PI) / 180));
  const smoothPdYaw = clamp(errX * 2.15 + dErrX * 0.24, -0.65, 0.65);

  const pPitchCircle = errDist * 1.45;
  const dPitchCircle = dErrDist * 0.16;
  const pitchCircle =
    Math.abs(errDist) < 0.012
      ? 0
      : clamp(pPitchCircle + dPitchCircle, -0.6, 0.6) * speedScale;

  return {
    rawYaw: clamp((smoothPdYaw + kinematicYawFf) * coastDamp, -speedScale, speedScale),
    rawPitch: pitchCircle * coastDamp,
    rawRoll: rawRoll * coastDamp,
    rawThrottle: thrCmd * coastDamp,
    preApproachSettled: false,
  };
}

export function stepSimulator(state, params, _keys, dtSecRaw, isTargetDragging) {
  const dtSec = clamp(dtSecRaw, 0.004, 0.05);
  const preset = PROFILE_PRESETS[params.profile] || PROFILE_PRESETS.Dengeli;
  const fallbackTargets = createInitialSimState().targets;
  const next = {
    ...state,
    dronePos: { ...(state.dronePos || { x: 0, y: 0, z: 3.2 }) },
    targetPos: { ...(state.targetPos || { x: 0, y: 6.5, z: 0.875 }) },
    homePos: { ...(state.homePos || { x: 0, y: 0, z: 0 }) },
    targets: (Array.isArray(state.targets) && state.targets.length > 0 ? state.targets : fallbackTargets).map(
      (t) => ({ ...t, pos: { ...t.pos } }),
    ),
  };
  let preApproachCompleted = false;

  const scenario = params.scenario || next.scenario || (next.autoWalk ? 'walk' : 'idle');
  next.scenario = scenario;
  next.autoWalk = scenario !== 'idle';
  if (scenario === 'car' && state.scenario !== 'car' && next.targets.some((t) => t.id === 'car_1')) {
    next.lockedTargetId = 'car_1';
  }
  const lockedId = next.lockedTargetId || next.targets[0].id;
  next.lockedTargetId = lockedId;

  const windMode = params.windMode || next.windMode || 'off';
  next.windMode = windMode;
  const windInfo = WIND_MODES[windMode] || WIND_MODES.off;
  next.windSpeedMs = windInfo.speedMs;

  // 1. Update all 3D targets' movement
  next.walkPhase = (next.walkPhase || 0) + dtSec;
  const t = next.walkPhase;
  for (const tgt of next.targets) {
    const isLockedTgt = tgt.id === lockedId;
    if (isLockedTgt && isTargetDragging) {
      const worldDrag = unprojectScreenToGround(
        next.targetX,
        next.targetY,
        next.dronePos,
        next.droneYawRad || 0,
        tgt.pos.z,
      );
      tgt.vx = (worldDrag.x - tgt.pos.x) / dtSec;
      tgt.vy = (worldDrag.y - tgt.pos.y) / dtSec;
      tgt.pos.x = worldDrag.x;
      tgt.pos.y = worldDrag.y;
    } else if (scenario !== 'idle') {
      let vx = 0;
      let vy = 0;
      if (tgt.id === 'person_1') {
        if (scenario === 'walk') {
          vx = Math.cos(t * 0.65) * 1.45;
          vy = Math.sin(t * 1.3) * 0.75;
        } else if (scenario === 'sprint') {
          vx = Math.cos(t * 0.95) * 3.8;
          vy = Math.sin(t * 0.55) * 1.9;
        } else if (scenario === 'zigzag') {
          vx = (Math.floor(t / 1.8) % 2 === 0 ? 1 : -1) * 3.1;
          vy = 1.1;
        } else if (scenario === 'car') {
          vx = Math.cos(t * 0.5) * 1.2;
          vy = Math.sin(t * 0.8) * 0.6;
        }
      } else if (tgt.id === 'person_2') {
        // Crowd crossing path for Re-ID testing
        vx = -Math.cos(t * 0.55 + 0.9) * 1.7;
        vy = Math.sin(t * 0.9 + 0.4) * 0.95;
      } else if (tgt.id === 'car_1') {
        vx = Math.cos(t * 0.35) * (scenario === 'car' ? 5.8 : 2.8);
        vy = Math.sin(t * 0.35) * (scenario === 'car' ? 3.6 : 1.6);
      }
      tgt.pos.x += vx * dtSec;
      tgt.pos.y += vy * dtSec;
      tgt.vx = vx;
      tgt.vy = vy;
    } else {
      tgt.vx *= 0.85;
      tgt.vy *= 0.85;
    }
  }

  const activeTgt = next.targets.find((tgt) => tgt.id === lockedId) || next.targets[0];
  next.targetPos = { ...activeTgt.pos };
  next.targetClass = activeTgt.className;
  next.targetVx = activeTgt.vx;
  next.targetVy = activeTgt.vy;

  // 2. 3D Occlusion wall test timer (slides across midpoint between drone and locked target)
  if (next.occlusionRemainingSec > 0) {
    next.occlusionRemainingSec = Math.max(0, next.occlusionRemainingSec - dtSec);
    const progress = 1 - next.occlusionRemainingSec / 1.5;
    const midX = (next.dronePos.x + activeTgt.pos.x) / 2;
    const midY = (next.dronePos.y + activeTgt.pos.y) / 2;
    const losYaw = Math.atan2(activeTgt.pos.x - next.dronePos.x, activeTgt.pos.y - next.dronePos.y);
    const latOffset = (progress - 0.5) * 5.0;
    next.occlusionWall = {
      x: midX + Math.cos(losYaw) * latOffset,
      y: midY - Math.sin(losYaw) * latOffset,
      z: 1.6,
      sx: 2.2,
      sy: 0.45,
      sz: 3.2,
      yaw: losYaw,
    };
  } else {
    next.occlusionWall = null;
  }

  // 3. Project all 3D targets & test 3D ray-AABB occlusion against buildings/trees/wall
  for (const tgt of next.targets) {
    const p = projectWorldToScreen(
      tgt.pos,
      next.dronePos,
      next.droneYawRad || 0,
      GIMBAL_PITCH_RAD,
      next.dronePitchDeg || 0,
      next.droneRollDeg || 0,
    );
    const occluded = p.visible ? isPointOccludedBy3DWorld(next.dronePos, tgt.pos, next.occlusionWall) : false;
    tgt.screenX = p.x;
    tgt.screenY = p.y;
    tgt.scale = p.scale;
    tgt.visible = p.visible;
    tgt.occluded = occluded;
    const allowed = !params.allowedClasses || params.allowedClasses.has(tgt.className);
    tgt.bbox =
      allowed && p.visible && !occluded
        ? computeTargetBbox(p.x, p.y, p.scale, tgt.className)
        : null;
    if (tgt.bbox) tgt.bbox.targetId = tgt.id;
  }

  next.targetX = activeTgt.screenX;
  next.targetY = activeTgt.screenY;
  next.targetScale = activeTgt.scale;
  next.targetVisible = activeTgt.visible;
  next.distance3dM = Math.hypot(
    activeTgt.pos.x - next.dronePos.x,
    activeTgt.pos.y - next.dronePos.y,
    activeTgt.pos.z - next.dronePos.z,
  );
  next.homeDistanceM = Math.hypot(
    next.homePos.x - next.dronePos.x,
    next.homePos.y - next.dronePos.y,
  );

  // 4. Detection & class filter check for locked target
  // Track only detections produced from the rendered image by Python YOLO.
  let detectedBbox = null;
  if (Array.isArray(params.externalDetections)) {
    let best = null;
    if (params.lockedTrackId != null) {
      best = params.externalDetections.find(
        (det) => Number(det.track_id) === Number(params.lockedTrackId)
          && (!params.allowedClasses || !det.className || params.allowedClasses.has(det.className)),
      ) || null;
    } else {
      const refBox = next.emaBbox || next.rawBbox || next.kalmanPredBbox || activeTgt.bbox;
      let bestScore = -1;
      for (const det of params.externalDetections) {
        if (params.allowedClasses && det.className && !params.allowedClasses.has(det.className)) continue;
        if (det.className && activeTgt.className && det.className !== activeTgt.className) continue;
        if (!refBox) {
          const score = det.conf || 0.5;
          if (score > bestScore) {
            bestScore = score;
            best = det;
          }
          continue;
        }
        const rCx = (refBox.x1 + refBox.x2) / 2;
        const rCy = (refBox.y1 + refBox.y2) / 2;
        const dCx = (det.x1 + det.x2) / 2;
        const dCy = (det.y1 + det.y2) / 2;
        const dist = Math.hypot(dCx - rCx, dCy - rCy);
        if (dist > 220) continue;
        const score = 1 / (1 + dist * 0.02) + (det.conf || 0) * 0.25;
        if (score > bestScore) {
          bestScore = score;
          best = det;
        }
      }
    }
    detectedBbox = best
      ? {
          ...best,
          label: CLASS_LABELS_TR[best.className] || best.label || best.className || 'Hedef',
          detectorSource: 'YOLOv8',
        }
      : null;
  }

  next.activeDetector = detectedBbox ? 'YOLOv8' : 'YOLO bulunamadı';

  if (!detectedBbox) {
    next.rawBbox = null;
    if (next.trackState === 'LOCKED' || next.trackState === 'KALMAN_COAST') {
      next.trackState = 'KALMAN_COAST';
      next.coastElapsedSec += dtSec;
      const basePred = next.kalmanPredBbox || next.emaBbox;
      if (!basePred) {
        next.trackState = 'LOST';
      } else {
        const predW = basePred.x2 - basePred.x1;
        const predH = basePred.y2 - basePred.y1;
        const predCx = (basePred.x1 + basePred.x2) / 2 + next.kalmanVx * dtSec;
        const predCy = (basePred.y1 + basePred.y2) / 2 + next.kalmanVy * dtSec;
        next.kalmanPredBbox = {
          x1: predCx - predW / 2,
          y1: predCy - predH / 2,
          x2: predCx + predW / 2,
          y2: predCy + predH / 2,
          label: 'Kalman Tahmini',
          conf: 0.78,
        };
        if (next.coastElapsedSec > 2.2) {
          next.trackState = 'LOST';
        }
      }
    }
  } else {
    next.rawBbox = detectedBbox;
    next.coastElapsedSec = 0;
    next.kalmanPredBbox = null;

    if (
      next.trackState === 'KALMAN_COAST' ||
      next.trackState === 'LOST' ||
      next.trackState === 'RTH_SCAN'
    ) {
      next.trackState = 'LOCKED';
      next.lostElapsedSec = 0;
    }

    if (next.trackState === 'LOCKED') {
      // Light 0.55 EMA suppresses 20 Hz YOLO bbox quantization spikes without adding sluggishness
      const alpha = Array.isArray(params.externalDetections) ? 0.55 : 0.35;
      if (!next.emaBbox) {
        next.emaBbox = { ...detectedBbox };
      } else {
        const prevCx = (next.emaBbox.x1 + next.emaBbox.x2) / 2;
        const prevCy = (next.emaBbox.y1 + next.emaBbox.y2) / 2;
        const newEma = {
          x1: next.emaBbox.x1 * (1 - alpha) + detectedBbox.x1 * alpha,
          y1: next.emaBbox.y1 * (1 - alpha) + detectedBbox.y1 * alpha,
          x2: next.emaBbox.x2 * (1 - alpha) + detectedBbox.x2 * alpha,
          y2: next.emaBbox.y2 * (1 - alpha) + detectedBbox.y2 * alpha,
          className: detectedBbox.className,
          label: detectedBbox.label,
          conf: detectedBbox.conf,
        };
        next.emaBbox = newEma;
        const newCx = (newEma.x1 + newEma.x2) / 2;
        const newCy = (newEma.y1 + newEma.y2) / 2;
        next.kalmanVx = next.kalmanVx * 0.6 + ((newCx - prevCx) / dtSec) * 0.4;
        next.kalmanVy = next.kalmanVy * 0.6 + ((newCy - prevCy) / dtSec) * 0.4;
      }
    }
  }

  // 5. Compute 4-axis tracking errors
  const activeBox =
    next.trackState === 'LOCKED'
      ? next.emaBbox || detectedBbox
      : next.trackState === 'KALMAN_COAST'
        ? next.kalmanPredBbox
        : null;

  if (activeBox) {
    const cx = (activeBox.x1 + activeBox.x2) / 2;
    const cy = (activeBox.y1 + activeBox.y2) / 2;
    const h = activeBox.y2 - activeBox.y1;
    const distMult =
      Number.isFinite(params.followDistanceMultiplier) && params.followDistanceMultiplier > 0.1
        ? params.followDistanceMultiplier
        : 1.0;
    const desiredHeight = BASE_BBOX_HEIGHT_PX / distMult;
    next.errX = Number.isFinite(cx) ? clamp((cx - VIEWPORT_WIDTH / 2) / (VIEWPORT_WIDTH / 2), -1, 1) : 0;
    next.errY = Number.isFinite(cy) ? clamp((VIEWPORT_HEIGHT / 2 - cy) / (VIEWPORT_HEIGHT / 2), -1, 1) : 0;
    next.errDist = Number.isFinite(h) && h > 0 ? clamp((desiredHeight - h) / desiredHeight, -1, 1) : 0;
  } else {
    next.errX = 0;
    next.errY = 0;
    next.errDist = 0;
  }

  // 6. Compute raw stick commands (Manual gamepad/touch, Simulated RTH, Backend PD, or Local 4-axis PD)
  let rawYaw = 0;
  let rawThrottle = 0;
  let rawRoll = 0;
  let rawPitch = 0;
  let rthDriving = false;

  if (params.flightMode === 'Manual') {
    next.simRthState = 'INACTIVE';
    rawYaw = next.manualStickOverride?.leftX ?? 0;
    rawThrottle = next.manualStickOverride?.leftY ?? 0;
    rawRoll = next.manualStickOverride?.rightX ?? 0;
    rawPitch = next.manualStickOverride?.rightY ?? 0;
  } else if (params.simRthActive && params.externalControl) {
    rthDriving = true;
    next.simRthState = params.simRthState || next.simRthState || 'STEP_SCAN';
    rawYaw = params.externalControl.yaw || 0;
    rawPitch = params.externalControl.pitch || 0;
    rawRoll = params.externalControl.roll || 0;
    rawThrottle = params.externalControl.throttle || 0;
  } else if (params.simRthActive) {
    rthDriving = true;
    const rthAlt = 10.0;
    if (next.simRthState === 'INACTIVE' || next.simRthState === 'COMPLETE') {
      next.simRthState = next.dronePos.z < rthAlt - 0.5 ? 'ASCENDING' : 'RETURNING';
      next.simRthScanTimer = 0;
    }
    if (next.simRthState === 'ASCENDING') {
      rawThrottle = clamp((rthAlt - next.dronePos.z) * 0.45, 0.2, 0.7);
      if (next.dronePos.z >= rthAlt - 0.35) next.simRthState = 'RETURNING';
    } else if (next.simRthState === 'RETURNING') {
      const toHomeX = next.homePos.x - next.dronePos.x;
      const toHomeY = next.homePos.y - next.dronePos.y;
      const homeDist = Math.hypot(toHomeX, toHomeY);
      if (homeDist < 0.75) {
        next.simRthState = 'SCANNING';
        next.simRthScanTimer = 0;
      } else {
        const targetBearing = Math.atan2(toHomeX, toHomeY);
        let angleDiff = targetBearing - (next.droneYawRad || 0);
        while (angleDiff > Math.PI) angleDiff -= 2 * Math.PI;
        while (angleDiff < -Math.PI) angleDiff += 2 * Math.PI;
        rawYaw = clamp(angleDiff * 0.85, -0.6, 0.6);
        rawPitch = Math.abs(angleDiff) < 0.5 ? clamp(homeDist * 0.25, 0.2, 0.75) : 0;
      }
    } else if (next.simRthState === 'SCANNING') {
      next.simRthScanTimer += dtSec;
      rawYaw = 0.28;
      if (detectedBbox) {
        next.simRthState = 'COMPLETE';
        next.trackState = 'LOCKED';
      } else if (next.simRthScanTimer >= 4.0) {
        next.simRthState = 'COMPLETE';
      }
    }
  } else {
    next.simRthState = 'INACTIVE';
    if (params.externalControl) {
      rawYaw = params.externalControl.yaw;
      rawPitch = params.externalControl.pitch;
      rawRoll = params.externalControl.roll;
      rawThrottle = params.externalControl.throttle;
    } else {
      const pd = computePDControl(
        next.errX,
        next.errDist,
        state.prevErrX,
        state.prevErrDist,
        dtSec,
        {
          ...params,
          horizDistM: Math.hypot(
            next.targetPos.x - next.dronePos.x,
            next.targetPos.y - next.dronePos.y,
          ),
        },
        next.trackState,
        next.errY,
        state.prevErrY || 0,
      );
      rawYaw = pd.rawYaw;
      rawPitch = pd.rawPitch;
      rawRoll = pd.rawRoll;
      rawThrottle = pd.rawThrottle;
      preApproachCompleted = pd.preApproachSettled;
    }
  }

  next.prevErrX = next.errX;
  next.prevErrY = next.errY;
  next.prevErrDist = next.errDist;

  // 7. Asymmetric slew-rate limiting
  next.prevYaw = state.yaw;
  next.prevPitch = state.pitch;
  next.prevRoll = state.roll;

  const useExternal = !rthDriving && Boolean(params.externalControl) && params.flightMode !== 'Manual';
  const hoverBrake = !params.isTracking && !params.preApproachActive && !rthDriving && params.flightMode !== 'Manual';
  const effDecelSlew = hoverBrake ? preset.decelSlew * 2.5 : preset.decelSlew;
  const slewedYaw = useExternal ? rawYaw : applyAsymmetricSlew(state.yaw, rawYaw, dtSec, preset.accelSlew, effDecelSlew);
  const slewedPitch = useExternal ? rawPitch : applyAsymmetricSlew(state.pitch, rawPitch, dtSec, preset.accelSlew, effDecelSlew);
  const slewedRoll = useExternal ? rawRoll : applyAsymmetricSlew(state.roll, rawRoll, dtSec, preset.accelSlew, effDecelSlew);
  const slewedThr = useExternal
    ? rawThrottle
    : applyAsymmetricSlew(state.throttle, rawThrottle, dtSec, preset.accelSlew, effDecelSlew);

  next.yaw = Number.isFinite(slewedYaw) ? slewedYaw : 0;
  next.pitch = Number.isFinite(slewedPitch) ? slewedPitch : 0;
  next.roll = Number.isFinite(slewedRoll) ? slewedRoll : 0;
  next.throttle = Number.isFinite(slewedThr) ? slewedThr : 0;

  const dYaw = next.yaw - next.prevYaw;
  const dPitch = next.pitch - next.prevPitch;
  const dRoll = next.roll - next.prevRoll;
  const instantJerk = Math.sqrt(dYaw * dYaw + dPitch * dPitch + dRoll * dRoll) / dtSec;
  next.cmdJerk = clamp(state.cmdJerk * 0.8 + instantJerk * 0.14 * 0.2, 0, 2.5);

  // 8. Closed-loop 3D DJI Neo kinematics (DJI Fly app speed envelope: 6 m/s horiz, 0.5–2.0 m/s vert, no geofence)
  const inertia = 1 - Math.pow(1 - 0.22, dtSec * 60);
  const gustX = windInfo.speedMs > 0 ? windInfo.speedMs * (0.7 + 0.3 * Math.sin(next.walkPhase * 1.4)) : 0;
  const gustY = windInfo.speedMs > 0 ? windInfo.speedMs * 0.35 * Math.cos(next.walkPhase * 1.1) : 0;

  const maxHorizMs = preset.maxHorizMs || 6.0;
  const maxVertMs = preset.maxVertMs || 2.0;

  let linkCmd = { yaw: next.yaw, pitch: next.pitch, roll: next.roll, throttle: next.throttle };
  if (params.realisticLink) {
    const q = Array.isArray(state.cmdDelayQueue) ? [...state.cmdDelayQueue] : [];
    q.push(linkCmd);
    if (q.length > 2) {
      linkCmd = q.shift();
    } else {
      linkCmd = q[0];
    }
    next.cmdDelayQueue = q;
    const applyDjiDz = (v, dz) =>
      Math.abs(v) <= dz ? 0 : Math.sign(v) * ((Math.abs(v) - dz) / (1 - dz));
    if (params.flightMode !== 'Circle' && !rthDriving) {
      linkCmd = {
        yaw: applyDjiDz(linkCmd.yaw, 0.09),
        pitch: applyDjiDz(linkCmd.pitch, 0.09),
        roll: applyDjiDz(linkCmd.roll, 0.09),
        throttle: applyDjiDz(linkCmd.throttle, 0.06),
      };
    }
  }

  const thrNorm = Math.abs(linkCmd.throttle) <= 0.05 ? 0 : Math.sign(linkCmd.throttle) * Math.pow(Math.abs(linkCmd.throttle), 1.18);

  next.dronePitchDeg = state.dronePitchDeg * (1 - inertia) + linkCmd.pitch * 4.5 * inertia;
  next.droneRollDeg =
    state.droneRollDeg * (1 - inertia) +
    (linkCmd.roll * 5.5 + (windInfo.speedMs > 0 ? Math.sin(next.walkPhase * 2.1) * windInfo.speedMs * 0.22 : 0)) *
      inertia;
  const yawRateScale = rthDriving ? 165 : 72;
  next.droneYawRate = (state.droneYawRate || 0) * (1 - inertia) + linkCmd.yaw * yawRateScale * inertia;
  next.droneYawRad = ((state.droneYawRad || 0) + (next.droneYawRate * Math.PI) / 180 * dtSec + 2 * Math.PI) % (2 * Math.PI);
  next.droneYawDeg = (next.droneYawRad * 180) / Math.PI;

  const effPitch = next.dronePitchDeg / 4.5;
  const effRoll = next.droneRollDeg / 5.5;
  const bodyForwardSpeed = effPitch * maxHorizMs;
  const bodyRightSpeed = effRoll * maxHorizMs;
  const sinY = Math.sin(next.droneYawRad);
  const cosY = Math.cos(next.droneYawRad);

  const worldVx = bodyForwardSpeed * sinY + bodyRightSpeed * cosY + gustX * 0.25;
  const worldVy = bodyForwardSpeed * cosY - bodyRightSpeed * sinY + gustY * 0.25;
  const worldVz = thrNorm * maxVertMs;

  next.dronePos.x += worldVx * dtSec;
  next.dronePos.y += worldVy * dtSec;
  next.dronePos.z = Math.max(0.8, next.dronePos.z + worldVz * dtSec);

  next.worldForwardM = next.dronePos.y;
  next.worldLateralM = next.dronePos.x;
  next.altitudeM = next.dronePos.z;

  const horizSpeed = Math.hypot(worldVx, worldVy);
  next.speedMs = state.speedMs * 0.88 + horizSpeed * 0.12;
  next.batteryPct = Math.max(5, next.batteryPct - dtSec * (0.09 + horizSpeed * 0.015));

  const phase = next.walkPhase + dtSec * 3.1;
  next.yoloInfMs = 11.2 + Math.sin(phase * 1.7) * 1.4;
  next.frameAgeMs = 4.1 + Math.cos(phase * 2.3) * 0.7;

  return { nextState: next, preApproachCompleted };
}

export function triggerEmergencyStop(state, nowMs) {
  return {
    ...state,
    yaw: 0,
    throttle: 0,
    roll: 0,
    pitch: 0,
    prevYaw: 0,
    prevPitch: 0,
    prevRoll: 0,
    cmdJerk: 0,
    speedMs: 0,
    dronePitchDeg: 0,
    droneRollDeg: 0,
    droneYawRate: 0,
    cmdDelayQueue: [],
    simRthState: 'INACTIVE',
    manualStickOverride: null,
    lastEmergencyAtMs: nowMs,
    emergencyUntilMs: nowMs + 900,
  };
}

export function stickToPixelOffset(xNorm, yNorm, geometry) {
  const x = clamp(xNorm, -1, 1);
  const y = clamp(yNorm, -1, 1);
  return {
    x,
    y,
    dx: Math.round(x * geometry.radius),
    dy: Math.round(-y * geometry.radius),
  };
}

export function isPointInBBox(px, py, bbox, pad = 14) {
  return (
    px >= bbox.x1 - pad &&
    px <= bbox.x2 + pad &&
    py >= bbox.y1 - pad &&
    py <= bbox.y2 + pad
  );
}
