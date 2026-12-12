// ============================================================================
// DJI Neo Autonomy — 2D Canvas HUD (iPhone Focus Brackets + Liquid Glass Sticks)
// ============================================================================

import {
  GIMBAL_PITCH_RAD,
  projectWorldToScreen,
  VIEWPORT_HEIGHT,
  VIEWPORT_WIDTH,
  WORLD_LANDMARKS,
} from './flightEngine.js';

const targetSprites = {};
function loadTargetSprite(key, src) {
  if (typeof Image === 'undefined') return;
  const img = new Image();
  img.onload = () => {
    targetSprites[key] = { img, ready: true };
  };
  img.src = src;
}
loadTargetSprite('person_1', '/static/assets/targets/person_1.png');
loadTargetSprite('person_2', '/static/assets/targets/person_2.png');
loadTargetSprite('car_1', '/static/assets/targets/car_1.png');

/**
 * Computes responsive transform mapping logical 1280x576 HUD coordinates
 * cleanly onto the full-bleed 100vw x 100vh canvas without clipping.
 */
export function computeHudTransform(cssW, cssH, inspectorOpen) {
  const safeRightMargin = inspectorOpen && cssW >= 1100 ? 372 : 16;
  const safeLeftMargin = 16;
  const safeTopMargin = cssW <= 640 ? 104 : 78;
  const safeBottomMargin = cssW <= 640 ? 72 : 64;

  const availW = Math.max(240, cssW - safeLeftMargin - safeRightMargin);
  const availH = Math.max(180, cssH - safeTopMargin - safeBottomMargin);

  const scale = Math.min(availW / VIEWPORT_WIDTH, availH / VIEWPORT_HEIGHT);
  const drawW = VIEWPORT_WIDTH * scale;
  const drawH = VIEWPORT_HEIGHT * scale;

  const offsetX = safeLeftMargin + (availW - drawW) / 2;
  const offsetY = safeTopMargin + (availH - drawH) / 2;

  return { scale, offsetX, offsetY };
}

export function clientToLogical(canvas, clientX, clientY, inspectorOpen) {
  const rect = canvas.getBoundingClientRect();
  const cssX = clientX - rect.left;
  const cssY = clientY - rect.top;
  const { scale, offsetX, offsetY } = computeHudTransform(rect.width, rect.height, inspectorOpen);
  return {
    x: (cssX - offsetX) / scale,
    y: (cssY - offsetY) / scale,
  };
}

export function renderCleanSimFrame(offCanvas, offCtx, simState, allowedClasses) {
  if (!offCanvas || !offCtx || !simState) return;
  const w = offCanvas.width || 960;
  const h = offCanvas.height || 432;
  const sx = w / VIEWPORT_WIDTH;
  const sy = h / VIEWPORT_HEIGHT;
  offCtx.save();
  offCtx.clearRect(0, 0, w, h);
  // High-contrast daylight backdrop ONLY on offscreen YOLOv8 inference frame
  const horizonY = h * 0.44;
  const skyGrad = offCtx.createLinearGradient(0, 0, 0, horizonY);
  skyGrad.addColorStop(0, '#DCE8F5');
  skyGrad.addColorStop(1, '#F1F6FA');
  offCtx.fillStyle = skyGrad;
  offCtx.fillRect(0, 0, w, horizonY);
  const gndGrad = offCtx.createLinearGradient(0, horizonY, 0, h);
  gndGrad.addColorStop(0, '#96A891');
  gndGrad.addColorStop(1, '#6C7D68');
  offCtx.fillStyle = gndGrad;
  offCtx.fillRect(0, horizonY, w, h - horizonY);
  offCtx.scale(sx, sy);
  drawSimulatedHomePad(offCtx, simState);
  draw3DSceneObjects(offCtx, simState, allowedClasses);
  offCtx.restore();
}

export function renderHudCanvas(canvas, ctx, frameState) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cssW = window.innerWidth;
  const cssH = window.innerHeight;

  if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
  }

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, cssW, cssH);

  // 1. Edge-to-Edge Video / Simulated Background Layer
  const { scale, offsetX, offsetY } = computeHudTransform(cssW, cssH, frameState.inspectorOpen);

  let hasLiveVideo = false;
  if (frameState.operatingMode === 'live_ws') {
    const activeImg = frameState.mjpegReady
      ? frameState.mjpegImg
      : frameState.liveImg;

    if (activeImg && activeImg.naturalWidth > 0) {
      hasLiveVideo = true;
      ctx.fillStyle = '#05070B';
      ctx.fillRect(0, 0, cssW, cssH);
      ctx.drawImage(activeImg, offsetX, offsetY, VIEWPORT_WIDTH * scale, VIEWPORT_HEIGHT * scale);
    } else {
      const stageCenterX = offsetX + (VIEWPORT_WIDTH * scale) / 2;
      const stageCenterY = offsetY + (VIEWPORT_HEIGHT * scale) * 0.42;
      drawLiveWaitingBackdrop(ctx, cssW, cssH, stageCenterX, stageCenterY);
    }
  } else {
    drawFullBleedSimBackground(ctx, cssW, cssH, frameState.simState);
  }

  // 2. Logical 1280x576 HUD Layer (Targets, Focus Brackets, Reticle, Joysticks)
  ctx.save();
  ctx.translate(offsetX, offsetY);
  ctx.scale(scale, scale);

  if (frameState.operatingMode === 'simulator') {
    draw3DWorldGrid(ctx, frameState.simState);
    drawSimulatedHomePad(ctx, frameState.simState);
    draw3DSceneObjects(ctx, frameState.simState, frameState.allowedClasses);
  }

  if (frameState.operatingMode === 'simulator' || hasLiveVideo) {
    drawAppleCenterReticle(
      ctx,
      frameState.operatingMode === 'simulator' ? frameState.simState.dronePitchDeg : 0,
      frameState.operatingMode === 'simulator' ? frameState.simState.droneRollDeg : 0,
    );
  }

  const rawBox = frameState.operatingMode === 'simulator'
    ? frameState.simState.rawBbox
    : frameState.liveBbox;
  const emaBox = frameState.operatingMode === 'simulator'
    ? frameState.simState.emaBbox
    : frameState.liveEmaBbox;
  const kalmanBox = frameState.operatingMode === 'simulator'
    ? frameState.simState.kalmanPredBbox
    : frameState.liveKalmanPred;

  const tState = frameState.trackState;

  if (frameState.operatingMode === 'simulator') {
    if (frameState.simYoloActive && Array.isArray(frameState.simYoloDetections)) {
      for (const det of frameState.simYoloDetections) {
        const isLocked =
          rawBox &&
          Math.abs((det.x1 + det.x2) / 2 - (rawBox.x1 + rawBox.x2) / 2) < 35 &&
          Math.abs((det.y1 + det.y2) / 2 - (rawBox.y1 + rawBox.y2) / 2) < 45;
        if (isLocked) continue;
        drawFocusBrackets(
          ctx,
          det,
          'rgba(245, 245, 247, 0.72)',
          `YOLO ${det.className || 'hedef'} ${(det.conf ?? 0.5).toFixed(2)} · Kilitle`,
          true,
        );
      }
    } else if (Array.isArray(frameState.simState.targets)) {
      for (const tgt of frameState.simState.targets) {
        if (tgt.id === frameState.simState.lockedTargetId) continue;
        if (tgt.bbox && !tgt.occluded) {
          drawFocusBrackets(
            ctx,
            tgt.bbox,
            'rgba(245, 245, 247, 0.72)',
            `${tgt.label || tgt.className} · Kilitle`,
            true,
          );
        }
      }
    }
  }

  if (frameState.operatingMode === 'live_ws' && Array.isArray(frameState.liveDetections)) {
    for (const det of frameState.liveDetections) {
      if (det.track_id === frameState.liveLockedId) continue;
      drawFocusBrackets(
        ctx,
        det.box,
        'rgba(245, 245, 247, 0.72)',
        `${det.label || 'Hedef'} ${(det.conf ?? 0.85).toFixed(2)}`,
        true,
      );
    }
    if (frameState.livePilotCandidateBbox) {
      drawFocusBrackets(ctx, frameState.livePilotCandidateBbox, '#30D158', 'PİLOT ADAYI', true);
    }
    if (frameState.liveRthCandidate) {
      const p = frameState.liveRthCandidate;
      drawFocusBrackets(ctx, p, p.confirmed ? '#30D158' : '#FFD60A', `${p.confirmed ? 'HOME · Pilot onaylandı' : 'Pilot adayı'} · ${p.reason}`, true);
    }
  }

  if (tState === 'IDLE' && rawBox) {
    drawFocusBrackets(
      ctx,
      rawBox,
      'rgba(245, 245, 247, 0.85)',
      `${rawBox.label || 'İnsan'} ${(rawBox.conf ?? 0.92).toFixed(2)} · Kilitle`,
      true,
    );
  } else if (tState === 'LOCKED' && (emaBox || rawBox)) {
    const box = emaBox || rawBox;
    const conf = (box.conf ?? 0.92).toFixed(2);
    const hsv = (box.hsvScore ?? 0.98).toFixed(2);
    drawFocusBrackets(
      ctx,
      box,
      '#30D158',
      `${box.label || 'İnsan'} ${conf} · HSV ${hsv}`,
      false,
    );
    drawErrorVector(ctx, box, frameState.errX, frameState.errDist, '#30D158');
  } else if (tState === 'KALMAN_COAST' && kalmanBox) {
    drawFocusBrackets(ctx, kalmanBox, '#FFD60A', 'KALMAN TAHMİNİ', true);
    drawErrorVector(ctx, kalmanBox, frameState.errX, frameState.errDist, '#FFD60A');
    if (frameState.operatingMode === 'simulator') {
      drawVelocityArrow(ctx, kalmanBox, frameState.simState.kalmanVx, frameState.simState.kalmanVy);
    }
  } else if (tState === 'LOST') {
    drawLostBanner(ctx);
  }

  // Dual Liquid Glass Virtual Joysticks
  drawLiquidStick(
    ctx,
    frameState.calibration.left.centerX,
    frameState.calibration.left.centerY,
    frameState.calibration.left.radius,
    frameState.leftStick,
    '#30D158',
    'Sol · Yaw / Gaz',
    ['↑', '↓', '↺', '↻'],
    frameState.calibrationPickMode === 'left',
  );

  drawLiquidStick(
    ctx,
    frameState.calibration.right.centerX,
    frameState.calibration.right.centerY,
    frameState.calibration.right.radius,
    frameState.rightStick,
    '#0A84FF',
    'Sağ · Roll / Pitch',
    ['▲', '▼', '◀', '▶'],
    frameState.calibrationPickMode === 'right',
  );

  if (frameState.flightStatusLabel) {
    drawFlightStatusPill(ctx, frameState.flightStatusKey || 'HOVER', frameState.flightStatusLabel);
  }

  ctx.restore();
  ctx.restore();
}

function drawFlightStatusPill(ctx, statusKey, label) {
  const palette = {
    HOVER: { border: 'rgba(100, 210, 255, 0.55)', text: '#64D2FF', dot: '#64D2FF' },
    FOLLOW: { border: 'rgba(48, 209, 88, 0.6)', text: '#30D158', dot: '#30D158' },
    CIRCLE: { border: 'rgba(90, 200, 250, 0.65)', text: '#5AC8FA', dot: '#0A84FF' },
    MANUAL: { border: 'rgba(255, 159, 10, 0.65)', text: '#FF9F0A', dot: '#FF9F0A' },
    ESTOP: { border: 'rgba(255, 69, 58, 0.72)', text: '#FF453A', dot: '#FF453A' },
  };
  const pal = palette[statusKey] || palette.HOVER;

  ctx.save();
  ctx.font = '700 11px -apple-system, BlinkMacSystemFont, system-ui, sans-serif';
  const textW = ctx.measureText(label).width;
  const pillW = textW + 30;
  const pillH = 26;
  const x = 18;
  const y = 16;

  ctx.fillStyle = 'rgba(20, 22, 26, 0.78)';
  ctx.beginPath();
  ctx.roundRect(x, y, pillW, pillH, 999);
  ctx.fill();

  ctx.strokeStyle = pal.border;
  ctx.lineWidth = 1.25;
  ctx.stroke();

  ctx.fillStyle = pal.dot;
  ctx.beginPath();
  ctx.arc(x + 12, y + pillH / 2, 3.5, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = pal.text;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, x + 20, y + pillH / 2 + 0.5);
  ctx.restore();
}

function drawCoverImage(ctx, img, w, h) {
  const imgRatio = img.naturalWidth / img.naturalHeight;
  const canvasRatio = w / h;
  let drawW = w;
  let drawH = h;
  let dx = 0;
  let dy = 0;

  if (imgRatio > canvasRatio) {
    drawH = h;
    drawW = h * imgRatio;
    dx = (w - drawW) / 2;
  } else {
    drawW = w;
    drawH = w / imgRatio;
    dy = (h - drawH) / 2;
  }
  ctx.drawImage(img, dx, dy, drawW, drawH);
}

function drawLiveWaitingBackdrop(ctx, w, h, centerX, centerY) {
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, '#07090E');
  grad.addColorStop(1, '#020305');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  ctx.save();
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.045)';
  ctx.lineWidth = 1;
  for (let i = -8; i <= 8; i++) {
    ctx.beginPath();
    ctx.moveTo(w / 2 + i * 24, h * 0.44);
    ctx.lineTo(w / 2 + i * 160, h);
    ctx.stroke();
  }
  ctx.restore();

  const cx = centerX ?? w / 2;
  const cy = centerY ?? h * 0.42;

  ctx.save();
  const cardW = Math.min(440, w - 32);
  const cardH = 66;
  ctx.fillStyle = 'rgba(28, 28, 30, 0.72)';
  ctx.beginPath();
  ctx.roundRect(cx - cardW / 2, cy - cardH / 2, cardW, cardH, 16);
  ctx.fill();
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.14)';
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.fillStyle = 'rgba(245, 245, 247, 0.9)';
  ctx.font = '600 15px -apple-system, BlinkMacSystemFont, system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('Canlı Video Akışı Bekleniyor', cx, cy - 11);

  ctx.fillStyle = 'rgba(235, 235, 245, 0.56)';
  ctx.font = '11px "SF Mono", ui-monospace, monospace';
  ctx.fillText('frame_b64 veya MJPEG akışı bağlandığında burada görünür', cx, cy + 12);
  ctx.restore();
}

function drawFullBleedSimBackground(ctx, w, h, sim) {
  ctx.save();
  const cx = w / 2;
  const cy = h / 2;
  ctx.translate(cx, cy);
  ctx.rotate((-sim.droneRollDeg * Math.PI) / 180);
  const horizonShift = sim.dronePitchDeg * (h / 80);
  ctx.translate(-cx, -cy + horizonShift);

  const alt = Number.isFinite(sim.altitudeM) ? sim.altitudeM : 12.4;
  const altOffset = Math.max(-22, Math.min(48, (alt - 12.4) * 1.4));
  const altScale = Math.max(0.38, Math.min(2.1, 12.4 / Math.max(2.5, alt)));
  const horizonY = h * 0.42 - altOffset;

  const skyGrad = ctx.createLinearGradient(0, -140, 0, horizonY);
  skyGrad.addColorStop(0, '#050811');
  skyGrad.addColorStop(0.65, '#0F1729');
  skyGrad.addColorStop(1, '#1B273B');
  ctx.fillStyle = skyGrad;
  ctx.fillRect(-160, -160, w + 320, horizonY + 180);

  const groundGrad = ctx.createLinearGradient(0, horizonY, 0, h + 160);
  groundGrad.addColorStop(0, '#131A24');
  groundGrad.addColorStop(1, '#040609');
  ctx.fillStyle = groundGrad;
  ctx.fillRect(-160, horizonY, w + 320, h + 240);

  ctx.strokeStyle = 'rgba(255, 255, 255, 0.16)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(-160, horizonY);
  ctx.lineTo(w + 160, horizonY);
  ctx.stroke();

  drawHorizonCompass(ctx, w, horizonY, sim.droneYawDeg || 0);
  ctx.restore();
}

function drawHorizonCompass(ctx, w, horizonY, yawDeg) {
  ctx.save();
  const pxPerDeg = 6;
  const cx = w / 2;
  const cardinals = { 0: 'K', 90: 'D', 180: 'G', 270: 'B' };
  ctx.font = '600 10px "SF Mono", ui-monospace, monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'bottom';

  for (let deg = 0; deg < 360; deg += 15) {
    let diff = ((deg - yawDeg + 540) % 360) - 180;
    const x = cx + diff * pxPerDeg;
    if (x < -40 || x > w + 40) continue;
    const isCardinal = deg % 90 === 0;
    const tickH = isCardinal ? 8 : deg % 45 === 0 ? 5 : 3;
    ctx.strokeStyle = isCardinal ? 'rgba(100, 210, 255, 0.55)' : 'rgba(255, 255, 255, 0.22)';
    ctx.beginPath();
    ctx.moveTo(x, horizonY);
    ctx.lineTo(x, horizonY - tickH);
    ctx.stroke();
    if (isCardinal) {
      ctx.fillStyle = 'rgba(100, 210, 255, 0.72)';
      ctx.fillText(cardinals[deg], x, horizonY - 10);
    }
  }
  ctx.restore();
}

function project3DPoint(pt, sim) {
  const dronePos = sim.dronePos || { x: 0, y: 0, z: 3.2 };
  const yaw = sim.droneYawRad || 0;
  const dx = pt.x - dronePos.x;
  const dy = pt.y - dronePos.y;
  const dz = pt.z - dronePos.z;

  const sinY = Math.sin(yaw);
  const cosY = Math.cos(yaw);
  const forward = dx * sinY + dy * cosY;
  const right = dx * cosY - dy * sinY;
  const up = dz;

  const camPitch = GIMBAL_PITCH_RAD + ((sim.dronePitchDeg || 0) * Math.PI) / 180 * 0.35;
  const cosP = Math.cos(camPitch);
  const sinP = Math.sin(camPitch);
  const depth = forward * cosP + up * sinP;
  const camUp = -forward * sinP + up * cosP;

  const rollRad = (-((sim.droneRollDeg || 0) * Math.PI) / 180) * 0.45;
  const cosR = Math.cos(rollRad);
  const sinR = Math.sin(rollRad);
  const rotRight = right * cosR - camUp * sinR;
  const rotUp = right * sinR + camUp * cosR;

  return {
    depth,
    camRight: rotRight,
    camUp: rotUp,
    x: VIEWPORT_WIDTH / 2 + (rotRight / Math.max(0.2, depth)) * 816,
    y: VIEWPORT_HEIGHT / 2 - (rotUp / Math.max(0.2, depth)) * 816,
  };
}

function draw3DLine(ctx, sim, p1, p2) {
  const a = project3DPoint(p1, sim);
  const b = project3DPoint(p2, sim);
  const near = 0.8;
  if (a.depth <= near && b.depth <= near) return;

  let ax = a.camRight, ay = a.camUp, az = a.depth;
  let bx = b.camRight, by = b.camUp, bz = b.depth;
  if (az <= near) {
    const t = (near - az) / (bz - az);
    ax += (bx - ax) * t;
    ay += (by - ay) * t;
    az = near;
  } else if (bz <= near) {
    const t = (near - bz) / (az - bz);
    bx += (ax - bx) * t;
    by += (ay - by) * t;
    bz = near;
  }

  ctx.beginPath();
  ctx.moveTo(VIEWPORT_WIDTH / 2 + (ax / az) * 816, VIEWPORT_HEIGHT / 2 - (ay / az) * 816);
  ctx.lineTo(VIEWPORT_WIDTH / 2 + (bx / bz) * 816, VIEWPORT_HEIGHT / 2 - (by / bz) * 816);
  ctx.stroke();
}

function draw3DWorldGrid(ctx, sim) {
  if (!sim?.dronePos) return;
  ctx.save();
  const baseX = Math.round(sim.dronePos.x / 4) * 4;
  const baseY = Math.round(sim.dronePos.y / 4) * 4;
  const half = 36;
  const step = 4;

  ctx.lineWidth = 1;
  ctx.strokeStyle = 'rgba(100, 210, 255, 0.12)';
  for (let x = baseX - half; x <= baseX + half; x += step) {
    draw3DLine(ctx, sim, { x, y: baseY - half, z: 0 }, { x, y: baseY + half, z: 0 });
  }
  for (let y = baseY - half; y <= baseY + half; y += step) {
    draw3DLine(ctx, sim, { x: baseX - half, y, z: 0 }, { x: baseX + half, y, z: 0 });
  }

  // Concentric 3D orbit rings around target
  if (sim.targetPos) {
    ctx.strokeStyle = 'rgba(48, 209, 88, 0.18)';
    for (const r of [4, 8]) {
      const segs = 32;
      for (let i = 0; i < segs; i++) {
        const a1 = (i / segs) * Math.PI * 2;
        const a2 = ((i + 1) / segs) * Math.PI * 2;
        draw3DLine(
          ctx,
          sim,
          { x: sim.targetPos.x + Math.cos(a1) * r, y: sim.targetPos.y + Math.sin(a1) * r, z: 0.02 },
          { x: sim.targetPos.x + Math.cos(a2) * r, y: sim.targetPos.y + Math.sin(a2) * r, z: 0.02 },
        );
      }
    }
  }
  ctx.restore();
}

function draw3DBox(ctx, sim, cx, cy, cz, sx, sy, sz, yawRad, palette) {
  const hx = sx / 2;
  const hy = sy / 2;
  const hz = sz / 2;
  const cos = Math.cos(yawRad);
  const sin = Math.sin(yawRad);
  const localVerts = [
    [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
    [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
  ];
  const worldVerts = localVerts.map(([lx, ly, lz]) => ({
    x: cx + lx * cos - ly * sin,
    y: cy + lx * sin + ly * cos,
    z: cz + lz,
  }));
  const projVerts = worldVerts.map((v) => project3DPoint(v, sim));
  if (projVerts.some((p) => p.depth <= 0.7)) return;

  const faces = [
    { idx: [4, 5, 6, 7], color: palette.top },
    { idx: [0, 1, 5, 4], color: palette.front },
    { idx: [1, 2, 6, 5], color: palette.side },
    { idx: [2, 3, 7, 6], color: palette.back || palette.front },
    { idx: [3, 0, 4, 7], color: palette.side },
  ];

  // Painter's algorithm: sort faces back-to-front by average depth
  const sorted = faces
    .map((f) => ({
      ...f,
      avgDepth: f.idx.reduce((s, i) => s + projVerts[i].depth, 0) / 4,
    }))
    .sort((a, b) => b.avgDepth - a.avgDepth);

  for (const f of sorted) {
    ctx.fillStyle = f.color;
    ctx.beginPath();
    f.idx.forEach((vi, k) => {
      const p = projVerts[vi];
      if (k === 0) ctx.moveTo(p.x, p.y);
      else ctx.lineTo(p.x, p.y);
    });
    ctx.closePath();
    ctx.fill();
    if (palette.stroke) {
      ctx.strokeStyle = palette.stroke;
      ctx.lineWidth = 0.8;
      ctx.stroke();
    }
  }
}

function draw3DSceneObjects(ctx, sim, allowedClasses) {
  if (!sim?.dronePos) return;
  const items = [];
  for (const lm of WORLD_LANDMARKS) {
    items.push({
      kind: 'landmark',
      dist: Math.hypot(lm.x - sim.dronePos.x, lm.y - sim.dronePos.y),
      lm,
    });
  }
  if (sim.occlusionWall) {
    const w = sim.occlusionWall;
    items.push({
      kind: 'wall',
      dist: Math.hypot(w.x - sim.dronePos.x, w.y - sim.dronePos.y),
      wall: w,
    });
  }
  const targets = Array.isArray(sim.targets) && sim.targets.length > 0
    ? sim.targets
    : [{
        id: 'primary',
        className: sim.targetClass,
        pos: sim.targetPos,
        vx: sim.targetVx,
        vy: sim.targetVy,
        visible: sim.targetVisible,
        jacketColor: '#0A84FF',
      }];
  for (const tgt of targets) {
    if (!tgt.pos || tgt.visible === false) continue;
    if (allowedClasses && !allowedClasses.has(tgt.className)) continue;
    items.push({
      kind: 'target',
      dist: Math.hypot(tgt.pos.x - sim.dronePos.x, tgt.pos.y - sim.dronePos.y),
      tgt,
    });
  }
  items.sort((a, b) => b.dist - a.dist);

  ctx.save();
  for (const item of items) {
    if (item.kind === 'landmark') {
      const lm = item.lm;
      if (lm.type === 'building') {
        draw3DBox(ctx, sim, lm.x, lm.y, lm.sz / 2, lm.sx, lm.sy, lm.sz, 0, {
          top: 'rgba(44, 56, 74, 0.92)',
          front: 'rgba(28, 36, 48, 0.94)',
          side: 'rgba(20, 26, 36, 0.96)',
          stroke: 'rgba(120, 170, 220, 0.18)',
        });
      } else {
        draw3DBox(ctx, sim, lm.x, lm.y, 0.7, 0.4, 0.4, 1.4, 0, {
          top: '#4A3525',
          front: '#3B2A1E',
          side: '#2D2017',
        });
        draw3DBox(ctx, sim, lm.x, lm.y, 2.3, lm.sx, lm.sy, 2.0, 0.4, {
          top: '#2E7D4F',
          front: '#22633D',
          side: '#194D2F',
        });
      }
    } else if (item.kind === 'wall') {
      const w = item.wall;
      draw3DBox(ctx, sim, w.x, w.y, w.z, w.sx, w.sy, w.sz, w.yaw || 0, {
        top: 'rgba(255, 214, 10, 0.35)',
        front: 'rgba(31, 36, 46, 0.96)',
        side: 'rgba(18, 22, 28, 0.96)',
        stroke: 'rgba(255, 214, 10, 0.75)',
      });
    } else {
      draw3DTarget(ctx, sim, item.tgt);
    }
  }
  ctx.restore();
}

function drawSimulatedHomePad(ctx, sim) {
  if (!sim?.homePos || !sim?.dronePos) return;
  const proj = projectWorldToScreen(
    sim.homePos,
    sim.dronePos,
    sim.droneYawRad || 0,
    GIMBAL_PITCH_RAD,
    sim.dronePitchDeg || 0,
    sim.droneRollDeg || 0,
  );
  if (!proj.visible || proj.scale <= 0) return;
  const r = Math.max(10, 34 * proj.scale);
  ctx.save();
  ctx.translate(proj.x, proj.y);
  ctx.scale(1, 0.42);
  ctx.strokeStyle = 'rgba(255, 159, 10, 0.72)';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(0, 0, r, 0, Math.PI * 2);
  ctx.stroke();
  ctx.fillStyle = 'rgba(255, 159, 10, 0.16)';
  ctx.fill();
  ctx.fillStyle = 'rgba(255, 159, 10, 0.9)';
  ctx.font = `700 ${Math.max(10, Math.round(r * 0.95))}px -apple-system, system-ui, sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('H', 0, 1);
  ctx.restore();
}

function draw3DTarget(ctx, sim, tgt) {
  const tp = tgt.pos;
  const speed = Math.hypot(tgt.vx || 0, tgt.vy || 0);
  const heading = speed > 0.25 ? Math.atan2(tgt.vx || 0, tgt.vy || 0) : 0;

  ctx.save();
  const shadowP = project3DPoint({ x: tp.x, y: tp.y, z: 0.02 }, sim);
  if (shadowP.depth > 0.7) {
    const shScale = 6.8 / shadowP.depth;
    ctx.fillStyle = 'rgba(0, 0, 0, 0.42)';
    ctx.beginPath();
    ctx.ellipse(
      shadowP.x,
      shadowP.y,
      (tgt.className === 'car' ? 92 : 34) * shScale,
      (tgt.className === 'car' ? 38 : 12) * shScale,
      0,
      0,
      Math.PI * 2,
    );
    ctx.fill();
  }

  const spriteKey =
    tgt.id && targetSprites[tgt.id]?.ready
      ? tgt.id
      : tgt.className === 'car' && targetSprites.car_1?.ready
        ? 'car_1'
        : tgt.className !== 'car' && targetSprites.person_1?.ready
          ? 'person_1'
          : null;
  if (spriteKey) {
    const baseP = project3DPoint({ x: tp.x, y: tp.y, z: 0 }, sim);
    const topP = project3DPoint({ x: tp.x, y: tp.y, z: tgt.className === 'car' ? 1.55 : 1.75 }, sim);
    if (baseP.depth > 0.7 && topP.depth > 0.7) {
      const img = targetSprites[spriteKey].img;
      const spriteH = Math.max(12, Math.abs(baseP.y - topP.y));
      const aspect = (img.naturalWidth || 1) / Math.max(1, img.naturalHeight || 1);
      const spriteW = spriteH * aspect;
      ctx.translate(baseP.x, baseP.y);
      if ((tgt.vx || 0) < -0.25) ctx.scale(-1, 1);
      ctx.drawImage(img, -spriteW / 2, -spriteH, spriteW, spriteH);
      ctx.restore();
      return;
    }
  }

  if (tgt.className === 'car') {
    const cosH = Math.cos(heading);
    const sinH = Math.sin(heading);
    for (const [wx, wy] of [[-0.86, 1.15], [0.86, 1.15], [-0.86, -1.15], [0.86, -1.15]]) {
      draw3DBox(
        ctx,
        sim,
        tp.x + wx * cosH - wy * sinH,
        tp.y + wx * sinH + wy * cosH,
        0.24,
        0.28,
        0.62,
        0.48,
        heading,
        { top: '#18181B', front: '#09090B', side: '#111113' },
      );
    }
    draw3DBox(ctx, sim, tp.x, tp.y, 0.48, 1.85, 3.8, 0.72, heading, {
      top: '#30D158',
      front: '#248A3D',
      side: '#1A6B2E',
      stroke: 'rgba(255,255,255,0.22)',
    });
    draw3DBox(ctx, sim, tp.x, tp.y, 1.08, 1.5, 2.0, 0.55, heading, {
      top: '#2C2C2E',
      front: '#1C1C1E',
      side: '#121214',
      stroke: 'rgba(100,210,255,0.32)',
    });
    ctx.restore();
    return;
  }

  const stride = speed > 0.35 ? Math.sin((sim.walkPhase || 0) * 7.5) * 0.24 : 0;
  const cosH = Math.cos(heading);
  const sinH = Math.sin(heading);
  const legOffset = 0.14;
  draw3DBox(
    ctx,
    sim,
    tp.x - legOffset * cosH + stride * sinH,
    tp.y - legOffset * sinH + stride * cosH,
    0.42,
    0.18,
    0.2,
    0.84,
    heading,
    { top: '#48484A', front: '#3A3A3C', side: '#2C2C2E' },
  );
  draw3DBox(
    ctx,
    sim,
    tp.x + legOffset * cosH - stride * sinH,
    tp.y + legOffset * sinH - stride * cosH,
    0.42,
    0.18,
    0.2,
    0.84,
    heading,
    { top: '#48484A', front: '#3A3A3C', side: '#2C2C2E' },
  );
  const torsoMain = tgt.jacketColor || '#0A84FF';
  const torsoTop = tgt.armColor || '#409CFF';
  const armOffset = 0.32;
  draw3DBox(
    ctx,
    sim,
    tp.x - armOffset * cosH - stride * 0.7 * sinH,
    tp.y - armOffset * sinH - stride * 0.7 * cosH,
    1.12,
    0.15,
    0.18,
    0.62,
    heading,
    { top: torsoTop, front: torsoMain, side: torsoMain },
  );
  draw3DBox(
    ctx,
    sim,
    tp.x + armOffset * cosH + stride * 0.7 * sinH,
    tp.y + armOffset * sinH + stride * 0.7 * cosH,
    1.12,
    0.15,
    0.18,
    0.62,
    heading,
    { top: torsoTop, front: torsoMain, side: torsoMain },
  );
  draw3DBox(ctx, sim, tp.x, tp.y, 1.15, 0.48, 0.28, 0.68, heading, {
    top: torsoTop,
    front: torsoMain,
    side: torsoMain,
    stroke: 'rgba(255,255,255,0.18)',
  });
  draw3DBox(ctx, sim, tp.x, tp.y, 1.66, 0.26, 0.26, 0.28, heading, {
    top: '#1C1C1E',
    front: '#E5C6B0',
    side: '#D2AE96',
  });
  ctx.restore();
}

function drawOcclusionObstacle(ctx, obstacleX) {
  ctx.save();
  const grad = ctx.createLinearGradient(obstacleX - 65, 0, obstacleX + 65, 0);
  grad.addColorStop(0, '#0B0D12');
  grad.addColorStop(0.5, '#1F242E');
  grad.addColorStop(1, '#080A0E');
  ctx.fillStyle = grad;
  ctx.fillRect(obstacleX - 65, 0, 130, VIEWPORT_HEIGHT);

  ctx.strokeStyle = 'rgba(255, 214, 10, 0.42)';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(obstacleX - 65, 1, 130, VIEWPORT_HEIGHT - 2);

  ctx.fillStyle = 'rgba(255, 214, 10, 0.9)';
  ctx.font = '600 11px "SF Mono", ui-monospace, monospace';
  ctx.textAlign = 'center';
  ctx.fillText('ENGEL / GÖRÜŞ KESİNTİSİ', obstacleX, 34);
  ctx.restore();
}

function drawAppleCenterReticle(ctx, pitchDeg, rollDeg) {
  const cx = VIEWPORT_WIDTH / 2;
  const cy = VIEWPORT_HEIGHT / 2;

  ctx.save();
  ctx.translate(cx, cy);

  // Subtle horizon attitude ticks
  ctx.save();
  ctx.rotate((-rollDeg * Math.PI) / 180);
  ctx.translate(0, pitchDeg * 3.5);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.24)';
  ctx.lineWidth = 1.25;
  ctx.beginPath();
  ctx.moveTo(-64, 0);
  ctx.lineTo(-28, 0);
  ctx.moveTo(28, 0);
  ctx.lineTo(64, 0);
  ctx.stroke();
  ctx.restore();

  // Soft center crosshair (+)
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.72)';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(-11, 0);
  ctx.lineTo(-3.5, 0);
  ctx.moveTo(3.5, 0);
  ctx.lineTo(11, 0);
  ctx.moveTo(0, -11);
  ctx.lineTo(0, -3.5);
  ctx.moveTo(0, 3.5);
  ctx.lineTo(0, 11);
  ctx.stroke();

  ctx.restore();
}

/**
 * iPhone Camera Focus-Style Corner Brackets + Frosted Glass Pill Label
 */
function drawFocusBrackets(ctx, box, color, label, dashed) {
  const w = box.x2 - box.x1;
  const h = box.y2 - box.y1;
  const len = Math.min(22, w * 0.28, h * 0.22);
  const r = 6;

  ctx.save();

  // Optional delicate dashed guide between brackets
  if (dashed) {
    ctx.strokeStyle = color;
    ctx.globalAlpha = 0.35;
    ctx.lineWidth = 1;
    ctx.setLineDash([5, 5]);
    ctx.strokeRect(box.x1, box.y1, w, h);
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
  }

  // Crisp rounded corner brackets (no harsh full-rect outline)
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.5;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // Top-left
  ctx.beginPath();
  ctx.moveTo(box.x1, box.y1 + len);
  ctx.lineTo(box.x1, box.y1 + r);
  ctx.quadraticCurveTo(box.x1, box.y1, box.x1 + r, box.y1);
  ctx.lineTo(box.x1 + len, box.y1);
  ctx.stroke();

  // Top-right
  ctx.beginPath();
  ctx.moveTo(box.x2 - len, box.y1);
  ctx.lineTo(box.x2 - r, box.y1);
  ctx.quadraticCurveTo(box.x2, box.y1, box.x2, box.y1 + r);
  ctx.lineTo(box.x2, box.y1 + len);
  ctx.stroke();

  // Bottom-left
  ctx.beginPath();
  ctx.moveTo(box.x1, box.y2 - len);
  ctx.lineTo(box.x1, box.y2 - r);
  ctx.quadraticCurveTo(box.x1, box.y2, box.x1 + r, box.y2);
  ctx.lineTo(box.x1 + len, box.y2);
  ctx.stroke();

  // Bottom-right
  ctx.beginPath();
  ctx.moveTo(box.x2 - len, box.y2);
  ctx.lineTo(box.x2 - r, box.y2);
  ctx.quadraticCurveTo(box.x2, box.y2, box.x2, box.y2 - r);
  ctx.lineTo(box.x2, box.y2 - len);
  ctx.stroke();

  // Frosted Glass Pill Label above bracket
  ctx.font = '600 11px -apple-system, BlinkMacSystemFont, system-ui, sans-serif';
  const textW = ctx.measureText(label).width;
  const pillW = textW + 18;
  const pillH = 22;
  const pillX = box.x1 + w / 2 - pillW / 2;
  const pillY = Math.max(6, box.y1 - 30);

  ctx.fillStyle = 'rgba(28, 28, 30, 0.78)';
  ctx.beginPath();
  ctx.roundRect(pillX, pillY, pillW, pillH, 999);
  ctx.fill();

  ctx.strokeStyle = 'rgba(255, 255, 255, 0.18)';
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.fillStyle = color;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, pillX + pillW / 2, pillY + pillH / 2 + 0.5);

  ctx.restore();
}

function drawErrorVector(ctx, box, errX, errDist, color) {
  const cx = VIEWPORT_WIDTH / 2;
  const cy = VIEWPORT_HEIGHT / 2;
  const tx = (box.x1 + box.x2) / 2;
  const ty = (box.y1 + box.y2) / 2;

  ctx.save();
  ctx.strokeStyle = color;
  ctx.globalAlpha = 0.75;
  ctx.lineWidth = 1.4;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(tx, ty);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.globalAlpha = 1;

  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(tx, ty, 3.5, 0, Math.PI * 2);
  ctx.fill();

  const label = `ex ${errX.toFixed(2)} · ed ${errDist.toFixed(2)}`;
  ctx.font = '10px "SF Mono", ui-monospace, monospace';
  const w = ctx.measureText(label).width + 14;
  const badgeX = tx;
  const badgeY = Math.min(VIEWPORT_HEIGHT - 14, box.y2 + 15);

  ctx.fillStyle = 'rgba(28, 28, 30, 0.78)';
  ctx.beginPath();
  ctx.roundRect(badgeX - w / 2, badgeY - 9, w, 18, 999);
  ctx.fill();
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.14)';
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.fillStyle = '#F5F5F7';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, badgeX, badgeY + 0.5);
  ctx.restore();
}

function drawVelocityArrow(ctx, box, vx, vy) {
  const tx = (box.x1 + box.x2) / 2;
  const ty = (box.y1 + box.y2) / 2;
  const dx = Math.max(-90, Math.min(90, vx * 0.35));
  const dy = Math.max(-90, Math.min(90, vy * 0.35));
  if (Math.hypot(dx, dy) < 4) return;

  ctx.save();
  ctx.strokeStyle = '#FFD60A';
  ctx.fillStyle = '#FFD60A';
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.moveTo(tx, ty);
  ctx.lineTo(tx + dx, ty + dy);
  ctx.stroke();

  const angle = Math.atan2(dy, dx);
  ctx.beginPath();
  ctx.moveTo(tx + dx, ty + dy);
  ctx.lineTo(tx + dx - 9 * Math.cos(angle - 0.45), ty + dy - 9 * Math.sin(angle - 0.45));
  ctx.lineTo(tx + dx - 9 * Math.cos(angle + 0.45), ty + dy - 9 * Math.sin(angle + 0.45));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawLostBanner(ctx) {
  ctx.save();
  const w = 260;
  const h = 32;
  const x = VIEWPORT_WIDTH / 2 - w / 2;
  const y = 32;
  ctx.fillStyle = 'rgba(255, 69, 58, 0.22)';
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, 999);
  ctx.fill();
  ctx.strokeStyle = 'rgba(255, 69, 58, 0.65)';
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.fillStyle = '#FF6961';
  ctx.font = '600 12px -apple-system, BlinkMacSystemFont, system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('HEDEF KAYIP — ARAMA BEKLENİYOR', VIEWPORT_WIDTH / 2, y + h / 2);
  ctx.restore();
}

function drawLiquidStick(
  ctx,
  cx,
  cy,
  radius,
  stick,
  accentColor,
  title,
  arrows,
  isPicking,
) {
  ctx.save();

  // Translucent Liquid Glass circle
  ctx.fillStyle = 'rgba(28, 28, 30, 0.56)';
  ctx.beginPath();
  ctx.arc(cx, cy, radius, 0, Math.PI * 2);
  ctx.fill();

  ctx.strokeStyle = isPicking ? '#FFD60A' : 'rgba(255, 255, 255, 0.16)';
  ctx.lineWidth = isPicking ? 2.5 : 1.25;
  ctx.stroke();

  // Subtle accent rim
  ctx.strokeStyle = isPicking ? '#FFD60A' : accentColor;
  ctx.globalAlpha = 0.65;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(cx, cy, radius - 2, 0, Math.PI * 2);
  ctx.stroke();
  ctx.globalAlpha = 1;

  // Inner 15% deadzone ring
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.24)';
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.arc(cx, cy, radius * 0.15, 0, Math.PI * 2);
  ctx.stroke();
  ctx.setLineDash([]);

  // Crosshair axes
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.1)';
  ctx.beginPath();
  ctx.moveTo(cx - radius + 12, cy);
  ctx.lineTo(cx + radius - 12, cy);
  ctx.moveTo(cx, cy - radius + 12);
  ctx.lineTo(cx, cy + radius - 12);
  ctx.stroke();

  // Directional glyphs
  ctx.fillStyle = 'rgba(235, 235, 245, 0.55)';
  ctx.font = '600 12px -apple-system, BlinkMacSystemFont, system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(arrows[0], cx, cy - radius + 14);
  ctx.fillText(arrows[1], cx, cy + radius - 14);
  ctx.fillText(arrows[2], cx - radius + 14, cy);
  ctx.fillText(arrows[3], cx + radius - 14, cy);

  const thumbX = cx + stick.dx;
  const thumbY = cy + stick.dy;

  ctx.strokeStyle = accentColor;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(thumbX, thumbY);
  ctx.stroke();

  ctx.fillStyle = accentColor;
  ctx.beginPath();
  ctx.arc(thumbX, thumbY, 10, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = '#FFFFFF';
  ctx.beginPath();
  ctx.arc(thumbX, thumbY, 4, 0, Math.PI * 2);
  ctx.fill();

  // Frosted pill badge beneath stick
  const pillW = 152;
  const pillH = 30;
  const pillX = cx - pillW / 2;
  const pillY = cy + radius + 8;

  ctx.fillStyle = 'rgba(28, 28, 30, 0.72)';
  ctx.beginPath();
  ctx.roundRect(pillX, pillY, pillW, pillH, 12);
  ctx.fill();
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.12)';
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.textBaseline = 'alphabetic';
  ctx.fillStyle = '#F5F5F7';
  ctx.font = '600 10px -apple-system, BlinkMacSystemFont, system-ui, sans-serif';
  ctx.fillText(title, cx, pillY + 12);

  ctx.fillStyle = accentColor;
  ctx.font = '10px "SF Mono", ui-monospace, monospace';
  const dxStr = stick.dx >= 0 ? `+${stick.dx}` : `${stick.dx}`;
  const dyStr = stick.dy >= 0 ? `+${stick.dy}` : `${stick.dy}`;
  ctx.fillText(`dx ${dxStr} · dy ${dyStr}`, cx, pillY + 24);

  ctx.restore();
}
