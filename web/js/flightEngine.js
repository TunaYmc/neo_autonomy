// ============================================================================
// DJI Neo Autonomy — Pure ES Module Flight Control & Physics Engine
// ============================================================================

export const VIEWPORT_WIDTH = 1280;
export const VIEWPORT_HEIGHT = 576;

export const INPUT_NOISE_DEADBAND = 0.035;
export const CIRCLE_DIST_DEADZONE = 0.08;
export const MIN_EFFECTIVE_STICK = 0.15;
export const CIRCLE_YAW_FF_GAIN = 0.32;
export const BASE_BBOX_HEIGHT_PX = 210;
export const BASE_BBOX_WIDTH_PX = 96;

export const DEFAULT_CALIBRATION = {
  left: { centerX: 348, centerY: 430, radius: 104 },
  right: { centerX: 1003, centerY: 434, radius: 104 },
};

export const PROFILE_PRESETS = {
  Sinematek: {
    id: 'Sinematek',
    label: 'Sinematek',
    maxSpeedPct: 35,
    accelSlew: 0.95,
    decelSlew: 2.85,
    expo: 1.55,
    description: 'Yumuşak sinematik kavisler, düşük jerk ve sarsıntısız ivmelenme.',
  },
  Dengeli: {
    id: 'Dengeli',
    label: 'Dengeli',
    maxSpeedPct: 55,
    accelSlew: 1.65,
    decelSlew: 4.95,
    expo: 1.25,
    description: 'Günlük takip ve yörünge çekimleri için optimize edilmiş denge.',
  },
  Dinamik: {
    id: 'Dinamik',
    label: 'Dinamik',
    maxSpeedPct: 85,
    accelSlew: 2.8,
    decelSlew: 8.4,
    expo: 1.0,
    description: 'Hızlı hareket eden hedefler için yüksek çeviklik ve anlık tepki.',
  },
};

export const CLASS_LABELS_TR = {
  person: 'İnsan',
  bicycle: 'Bisiklet',
  car: 'Araç',
  dog: 'Evcil',
};

/**
 * @param {number} val
 * @param {number} min
 * @param {number} max
 */
export function clamp(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

export function computeTargetBbox(cx, cy, scale, targetClass = 'person') {
  const w = BASE_BBOX_WIDTH_PX * scale;
  const h = BASE_BBOX_HEIGHT_PX * scale;
  return {
    x1: cx - w / 2,
    y1: cy - h / 2,
    x2: cx + w / 2,
    y2: cy + h / 2,
    className: targetClass,
    label: CLASS_LABELS_TR[targetClass] || 'İnsan',
    conf: 0.92,
    hsvScore: 0.98,
  };
}

export function createInitialSimState() {
  const initialBbox = computeTargetBbox(VIEWPORT_WIDTH * 0.5, VIEWPORT_HEIGHT * 0.52, 0.95);
  return {
    targetX: VIEWPORT_WIDTH * 0.5,
    targetY: VIEWPORT_HEIGHT * 0.52,
    targetScale: 0.95,
    targetClass: 'person',
    targetVx: 0,
    targetVy: 0,
    autoWalk: false,
    walkPhase: 0,
    occlusionRemainingSec: 0,
    occlusionObstacleX: -200,
    trackState: 'IDLE',
    coastElapsedSec: 0,
    lostElapsedSec: 0,
    emaBbox: null,
    rawBbox: initialBbox,
    kalmanPredBbox: null,
    kalmanVx: 0,
    kalmanVy: 0,
    prevErrX: 0,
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
    batteryPct: 88.0,
    altitudeM: 12.4,
    speedMs: 0.0,
    errX: 0,
    errDist: 0,
    yoloInfMs: 11.4,
    frameAgeMs: 4.2,
    manualStickOverride: null,
    lastEmergencyAtMs: null,
  };
}

export function applySoftDeadzone(rawSignal, noiseDeadband, maxScale, expo) {
  const absVal = Math.abs(rawSignal);
  if (absVal <= noiseDeadband) {
    return 0;
  }
  const sign = rawSignal >= 0 ? 1 : -1;
  const normalized = clamp((absVal - noiseDeadband) / (1 - noiseDeadband), 0, 1);
  const shaped = Math.pow(normalized, expo);
  const effective = MIN_EFFECTIVE_STICK + (1 - MIN_EFFECTIVE_STICK) * shaped;
  return sign * clamp(effective * maxScale, 0, maxScale);
}

export function applyAsymmetricSlew(current, target, dtSec, accelSlewPerSec, decelSlewPerSec) {
  const diff = target - current;
  if (Math.abs(diff) < 1e-5) {
    return target;
  }
  const isZeroCrossing = current !== 0 && target !== 0 && Math.sign(current) !== Math.sign(target);
  const isDecelerating = Math.abs(target) < Math.abs(current);
  const rate = isZeroCrossing || isDecelerating ? decelSlewPerSec : accelSlewPerSec;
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
) {
  const safeDt = Math.max(dtSec, 0.008);
  const preset = PROFILE_PRESETS[params.profile] || PROFILE_PRESETS.Dengeli;
  const speedScale = clamp(params.maxSpeedPct / 100, 0.1, 1.0);

  const dErrX = clamp((errX - prevErrX) / safeDt, -3, 3);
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
      rawThrottle: 0,
      preApproachSettled: false,
    };
  }

  // Circle mode
  const orbitMag = clamp(params.orbitSpeedPct / 100, 0.05, 0.5);
  const rawRoll = params.orbitDirection * orbitMag * clamp(speedScale / 0.55, 0.5, 1.35);

  const ffAttenuation =
    Math.abs(errX) > 0.08 ? clamp(1 - (Math.abs(errX) - 0.08) * 3.0, 0.15, 1) : 1.0;
  const yawFeedforward = -params.orbitDirection * orbitMag * CIRCLE_YAW_FF_GAIN * ffAttenuation;

  const pPitchCircle = errDist * 1.3;
  const dPitchCircle = dErrDist * 0.12;
  const pitchCircle = applySoftDeadzone(
    clamp(pPitchCircle + dPitchCircle, -1, 1),
    CIRCLE_DIST_DEADZONE,
    speedScale,
    preset.expo,
  );

  return {
    rawYaw: clamp((pdYaw + yawFeedforward) * coastDamp, -speedScale, speedScale),
    rawPitch: pitchCircle * coastDamp,
    rawRoll: clamp(rawRoll * coastDamp, -0.65, 0.65),
    rawThrottle: 0,
    preApproachSettled: false,
  };
}

export function stepSimulator(state, params, keys, dtSecRaw, isTargetDragging) {
  const dtSec = clamp(dtSecRaw, 0.004, 0.05);
  const preset = PROFILE_PRESETS[params.profile] || PROFILE_PRESETS.Dengeli;
  const speedScale = clamp(params.maxSpeedPct / 100, 0.1, 1.0);
  const next = { ...state };
  let preApproachCompleted = false;

  // 1. Update autonomous target walk
  if (next.autoWalk && !isTargetDragging) {
    next.walkPhase += dtSec * 0.85;
    const prevX = next.targetX;
    const prevY = next.targetY;
    const centerX = VIEWPORT_WIDTH * 0.5 + Math.sin(next.walkPhase) * 260;
    const centerY = VIEWPORT_HEIGHT * 0.5 + Math.sin(next.walkPhase * 2) * 58;
    const targetDepth = 0.95 + Math.cos(next.walkPhase * 0.7) * 0.18;
    next.targetX = clamp(centerX, 120, VIEWPORT_WIDTH - 120);
    next.targetY = clamp(centerY, 130, VIEWPORT_HEIGHT - 130);
    next.targetScale = clamp(targetDepth, 0.55, 1.65);
    next.targetVx = (next.targetX - prevX) / dtSec;
    next.targetVy = (next.targetY - prevY) / dtSec;
  } else if (!isTargetDragging) {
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

  // 3. Detection & class filter check
  const classAllowed = !params.allowedClasses || params.allowedClasses.has(next.targetClass);
  const detectedBbox = classAllowed
    ? computeTargetBbox(next.targetX, next.targetY, next.targetScale, next.targetClass)
    : null;

  if (isOccluded || !detectedBbox) {
    next.rawBbox = null;
    if (next.trackState === 'LOCKED' || next.trackState === 'KALMAN_COAST') {
      next.trackState = 'KALMAN_COAST';
      next.coastElapsedSec += dtSec;
      const fallback = computeTargetBbox(
        next.targetX,
        next.targetY,
        next.targetScale,
        next.targetClass,
      );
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

  // 4. Compute tracking errors
  const activeBox =
    next.trackState === 'LOCKED'
      ? next.emaBbox || detectedBbox
      : next.trackState === 'KALMAN_COAST'
        ? next.kalmanPredBbox
        : null;

  if (activeBox) {
    const cx = (activeBox.x1 + activeBox.x2) / 2;
    const h = activeBox.y2 - activeBox.y1;
    const desiredHeight = BASE_BBOX_HEIGHT_PX / params.followDistanceMultiplier;
    next.errX = clamp((cx - VIEWPORT_WIDTH / 2) / (VIEWPORT_WIDTH / 2), -1, 1);
    next.errDist = clamp((desiredHeight - h) / desiredHeight, -1, 1);
  } else {
    next.errX = 0;
    next.errDist = 0;
  }

  // 5. Compute raw stick commands
  let rawYaw = 0;
  let rawThrottle = 0;
  let rawRoll = 0;
  let rawPitch = 0;

  if (params.flightMode === 'Manual') {
    rawYaw = next.manualStickOverride?.leftX ?? 0;
    rawThrottle = next.manualStickOverride?.leftY ?? 0;
    rawRoll = next.manualStickOverride?.rightX ?? 0;
    rawPitch = next.manualStickOverride?.rightY ?? 0;
  } else if (params.externalControl) {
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
      params,
      next.trackState,
    );
    rawYaw = pd.rawYaw;
    rawPitch = pd.rawPitch;
    rawRoll = pd.rawRoll;
    rawThrottle = pd.rawThrottle;
    preApproachCompleted = pd.preApproachSettled;
  }

  next.prevErrX = next.errX;
  next.prevErrDist = next.errDist;

  // 6. Asymmetric slew-rate limiting
  next.prevYaw = state.yaw;
  next.prevPitch = state.pitch;
  next.prevRoll = state.roll;

  const useExternal = params.externalControl && params.flightMode !== 'Manual';
  next.yaw = useExternal ? rawYaw : applyAsymmetricSlew(state.yaw, rawYaw, dtSec, preset.accelSlew, preset.decelSlew);
  next.pitch = useExternal ? rawPitch : applyAsymmetricSlew(state.pitch, rawPitch, dtSec, preset.accelSlew, preset.decelSlew);
  next.roll = useExternal ? rawRoll : applyAsymmetricSlew(state.roll, rawRoll, dtSec, preset.accelSlew, preset.decelSlew);
  next.throttle = useExternal ? rawThrottle : applyAsymmetricSlew(
    state.throttle,
    rawThrottle,
    dtSec,
    preset.accelSlew,
    preset.decelSlew,
  );

  const dYaw = next.yaw - next.prevYaw;
  const dPitch = next.pitch - next.prevPitch;
  const dRoll = next.roll - next.prevRoll;
  const instantJerk = Math.sqrt(dYaw * dYaw + dPitch * dPitch + dRoll * dRoll) / dtSec;
  next.cmdJerk = clamp(state.cmdJerk * 0.8 + instantJerk * 0.14 * 0.2, 0, 2.5);

  // 7. Closed-loop drone motion & telemetry (DJI Fly Virtual Joystick / Cine envelope)
  const inertia = 0.22; // DJI Neo fiziksel ivmelenme/frenleme ataleti
  next.dronePitchDeg = state.dronePitchDeg * (1 - inertia) + next.pitch * 4.5 * inertia;
  next.droneRollDeg = state.droneRollDeg * (1 - inertia) + next.roll * 5.5 * inertia;
  next.droneYawRate = (state.droneYawRate || 0) * (1 - inertia) + next.yaw * 75 * inertia;
  next.droneYawDeg = ((state.droneYawDeg || 0) + next.droneYawRate * dtSec + 360) % 360;

  const effPitch = next.dronePitchDeg / 4.5;
  const effRoll = next.droneRollDeg / 5.5;
  next.worldForwardM = (state.worldForwardM || 0) + effPitch * 3.2 * dtSec;
  next.worldLateralM = (state.worldLateralM || 0) + effRoll * 3.2 * dtSec;

  if (!isTargetDragging) {
    next.targetX = clamp(next.targetX - next.yaw * 145 * dtSec, 70, VIEWPORT_WIDTH - 70);
    next.targetX = clamp(next.targetX - effRoll * 80 * dtSec, 70, VIEWPORT_WIDTH - 70);
    next.targetScale = clamp(next.targetScale + effPitch * 0.20 * dtSec, 0.42, 1.85);
    next.targetY = clamp(next.targetY + next.throttle * 84 * dtSec, 100, VIEWPORT_HEIGHT - 100);
  }

  // Altitude, ground speed & realistic Neo battery drain (~14-18 min)
  next.altitudeM = clamp(next.altitudeM + next.throttle * 0.8 * dtSec, 1.2, 60.0);
  const horizSpeed = Math.hypot(effPitch, effRoll) * 2.0;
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
