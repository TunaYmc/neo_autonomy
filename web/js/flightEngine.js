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

  const rollRad = (-(droneRollDeg * Math.PI) / 180) * 0.45;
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
  const denom = normY * cosP - sinP;
  const depth = Math.abs(denom) > 0.08 ? clamp(dZ / denom, 2.5, 38.0) : 6.8;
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
  const targetPos = { x: 0, y: 6.5, z: 0.875 };
  const homePos = { x: 0, y: 0, z: 0 };
  const proj = projectWorldToScreen(targetPos, dronePos, 0);
  const initialBbox = computeTargetBbox(proj.x, proj.y, proj.scale, 'person');
  return {
    dronePos,
    targetPos,
    homePos,
    droneYawRad: 0,
    targetX: proj.x,
    targetY: proj.y,
    targetScale: proj.scale,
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
    trackState: 'IDLE',
    simRthState: 'INACTIVE',
    simRthScanTimer: 0,
    coastElapsedSec: 0,
    lostElapsedSec: 0,
    emaBbox: null,
    rawBbox: initialBbox,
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
  const next = {
    ...state,
    dronePos: { ...(state.dronePos || { x: 0, y: 0, z: 3.2 }) },
    targetPos: { ...(state.targetPos || { x: 0, y: 6.5, z: 0.875 }) },
    homePos: { ...(state.homePos || { x: 0, y: 0, z: 0 }) },
  };
  let preApproachCompleted = false;

  const scenario = params.scenario || next.scenario || (next.autoWalk ? 'walk' : 'idle');
  next.scenario = scenario;
  next.autoWalk = scenario !== 'idle';
  if (scenario === 'car') next.targetClass = 'car';
  else if (next.targetClass === 'car' && scenario !== 'idle') next.targetClass = 'person';

  const windMode = params.windMode || next.windMode || 'off';
  next.windMode = windMode;
  const windInfo = WIND_MODES[windMode] || WIND_MODES.off;
  next.windSpeedMs = windInfo.speedMs;

  // 1. Update 3D target movement by scenario
  next.walkPhase = (next.walkPhase || 0) + dtSec;
  if (isTargetDragging) {
    const worldDrag = unprojectScreenToGround(
      next.targetX,
      next.targetY,
      next.dronePos,
      next.droneYawRad || 0,
      next.targetPos.z,
    );
    next.targetVx = (worldDrag.x - next.targetPos.x) / dtSec;
    next.targetVy = (worldDrag.y - next.targetPos.y) / dtSec;
    next.targetPos.x = worldDrag.x;
    next.targetPos.y = worldDrag.y;
  } else if (scenario !== 'idle') {
    const t = next.walkPhase;
    let vx = 0;
    let vy = 0;
    if (scenario === 'walk') {
      vx = Math.cos(t * 0.65) * 1.45;
      vy = Math.sin(t * 1.3) * 0.75;
    } else if (scenario === 'sprint') {
      vx = Math.cos(t * 0.95) * 3.8;
      vy = Math.sin(t * 0.55) * 1.9;
    } else if (scenario === 'zigzag') {
      const period = Math.floor(t / 1.8) % 2 === 0 ? 1 : -1;
      vx = period * 3.1;
      vy = 1.1;
    } else if (scenario === 'car') {
      vx = Math.cos(t * 0.35) * 5.8;
      vy = Math.sin(t * 0.35) * 3.6;
    }
    next.targetPos.x += vx * dtSec;
    next.targetPos.y += vy * dtSec;
    next.targetVx = vx;
    next.targetVy = vy;
  } else {
    next.targetVx *= 0.85;
    next.targetVy *= 0.85;
  }

  // 2. Occlusion test timer
  const isOccluded = next.occlusionRemainingSec > 0;
  if (isOccluded) {
    next.occlusionRemainingSec = Math.max(0, next.occlusionRemainingSec - dtSec);
    const progress = 1 - next.occlusionRemainingSec / 1.5;
    next.occlusionObstacleX = next.targetX - 110 + progress * 220;
  }

  // 3. Project 3D target into drone camera FOV
  const proj = projectWorldToScreen(
    next.targetPos,
    next.dronePos,
    next.droneYawRad || 0,
    GIMBAL_PITCH_RAD,
    next.dronePitchDeg || 0,
    next.droneRollDeg || 0,
  );
  next.targetX = proj.x;
  next.targetY = proj.y;
  next.targetScale = proj.scale;
  next.targetVisible = proj.visible;
  next.distance3dM = Math.hypot(
    next.targetPos.x - next.dronePos.x,
    next.targetPos.y - next.dronePos.y,
    next.targetPos.z - next.dronePos.z,
  );
  next.homeDistanceM = Math.hypot(
    next.homePos.x - next.dronePos.x,
    next.homePos.y - next.dronePos.y,
  );

  // 4. Detection & class filter check
  const classAllowed = !params.allowedClasses || params.allowedClasses.has(next.targetClass);
  const detectedBbox =
    classAllowed && proj.visible && !isOccluded
      ? computeTargetBbox(proj.x, proj.y, proj.scale, next.targetClass)
      : null;

  if (!detectedBbox) {
    next.rawBbox = null;
    if (next.trackState === 'LOCKED' || next.trackState === 'KALMAN_COAST') {
      next.trackState = 'KALMAN_COAST';
      next.coastElapsedSec += dtSec;
      const fallback = computeTargetBbox(proj.x, proj.y, Math.max(0.45, proj.scale), next.targetClass);
      const basePred = next.kalmanPredBbox || next.emaBbox || fallback;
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
      const alpha = 0.35;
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
          conf: 0.92,
          hsvScore: 0.98,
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
    const desiredHeight = BASE_BBOX_HEIGHT_PX / params.followDistanceMultiplier;
    next.errX = clamp((cx - VIEWPORT_WIDTH / 2) / (VIEWPORT_WIDTH / 2), -1, 1);
    next.errY = clamp((VIEWPORT_HEIGHT / 2 - cy) / (VIEWPORT_HEIGHT / 2), -1, 1);
    next.errDist = clamp((desiredHeight - h) / desiredHeight, -1, 1);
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
  next.yaw = useExternal ? rawYaw : applyAsymmetricSlew(state.yaw, rawYaw, dtSec, preset.accelSlew, effDecelSlew);
  next.pitch = useExternal ? rawPitch : applyAsymmetricSlew(state.pitch, rawPitch, dtSec, preset.accelSlew, effDecelSlew);
  next.roll = useExternal ? rawRoll : applyAsymmetricSlew(state.roll, rawRoll, dtSec, preset.accelSlew, effDecelSlew);
  next.throttle = useExternal
    ? rawThrottle
    : applyAsymmetricSlew(state.throttle, rawThrottle, dtSec, preset.accelSlew, effDecelSlew);

  const dYaw = next.yaw - next.prevYaw;
  const dPitch = next.pitch - next.prevPitch;
  const dRoll = next.roll - next.prevRoll;
  const instantJerk = Math.sqrt(dYaw * dYaw + dPitch * dPitch + dRoll * dRoll) / dtSec;
  next.cmdJerk = clamp(state.cmdJerk * 0.8 + instantJerk * 0.14 * 0.2, 0, 2.5);

  // 8. Closed-loop 3D DJI Neo kinematics (DJI Fly app speed envelope: 6 m/s horiz, 0.5–2.0 m/s vert, no geofence)
  const inertia = 0.22;
  const gustX = windInfo.speedMs > 0 ? windInfo.speedMs * (0.7 + 0.3 * Math.sin(next.walkPhase * 1.4)) : 0;
  const gustY = windInfo.speedMs > 0 ? windInfo.speedMs * 0.35 * Math.cos(next.walkPhase * 1.1) : 0;

  const maxHorizMs = preset.maxHorizMs || 6.0;
  const maxVertMs = preset.maxVertMs || 2.0;
  const thrNorm = Math.abs(next.throttle) <= 0.05 ? 0 : Math.sign(next.throttle) * Math.pow(Math.abs(next.throttle), 1.18);

  next.dronePitchDeg = state.dronePitchDeg * (1 - inertia) + next.pitch * 4.5 * inertia;
  next.droneRollDeg =
    state.droneRollDeg * (1 - inertia) +
    (next.roll * 5.5 + (windInfo.speedMs > 0 ? Math.sin(next.walkPhase * 2.1) * windInfo.speedMs * 0.22 : 0)) *
      inertia;
  next.droneYawRate = (state.droneYawRate || 0) * (1 - inertia) + next.yaw * 72 * inertia;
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
    simRthState: 'INACTIVE',
    manualStickOverride: null,
    lastEmergencyAtMs: nowMs,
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
