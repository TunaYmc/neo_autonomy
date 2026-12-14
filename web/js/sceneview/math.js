// Pure math & pinhole projection helpers for Sahne Görünümü (zero DOM/Three.js deps)

export const DEFAULT_SCENE_CAMERA = {
  camHeightM: 3.5,
  pitchRad: -0.34,
  focalPx: 816,
  k1: 0.0,
  syncOffsetMs: 0,
  cropRect: { x: 0, y: 0, w: 1, h: 1 },
  hudExclusionZones: [],
};

export const CLASS_HEIGHT_PRIORS = {
  person: 1.72,
  bicycle: 1.1,
  car: 1.52,
  motorcycle: 1.18,
  bus: 2.95,
  truck: 2.6,
  boat: 1.35,
  chair: 0.9,
  default: 1.4,
};

export const CLS_ID_TO_NAME = {
  0: 'person',
  1: 'bicycle',
  2: 'car',
  3: 'motorcycle',
  5: 'bus',
  7: 'truck',
  8: 'boat',
  56: 'chair',
};

export function clamp(val, lo, hi) {
  return Math.max(lo, Math.min(hi, val));
}

export function normalizeClassName(det) {
  if (!det) return 'default';
  if (typeof det.cls_id === 'number' && CLS_ID_TO_NAME[det.cls_id]) {
    return CLS_ID_TO_NAME[det.cls_id];
  }
  const raw = String(det.className || det.label || 'default').toLowerCase().trim();
  if (raw === 'kişi' || raw === 'kisi' || raw === 'insan') return 'person';
  if (raw === 'araç' || raw === 'arac') return 'car';
  return raw in CLASS_HEIGHT_PRIORS ? raw : 'default';
}

export function normalizeCropRect(rect) {
  if (!rect || typeof rect !== 'object') return { x: 0, y: 0, w: 1, h: 1 };
  const x = clamp(Number(rect.x) || 0, 0, 0.85);
  const y = clamp(Number(rect.y) || 0, 0, 0.85);
  const w = clamp(Number(rect.w) || 1, 0.15, 1 - x);
  const h = clamp(Number(rect.h) || 1, 0.15, 1 - y);
  return { x, y, w, h };
}

export function extractBoxTuple(det) {
  if (!det) return null;
  if (Array.isArray(det.bbox) && det.bbox.length >= 4) {
    return [Number(det.bbox[0]), Number(det.bbox[1]), Number(det.bbox[2]), Number(det.bbox[3])];
  }
  if (det.box && typeof det.box === 'object') {
    const b = det.box;
    if (Number.isFinite(b.x1)) return [b.x1, b.y1, b.x2, b.y2];
    if (Number.isFinite(b.x) && Number.isFinite(b.w)) return [b.x, b.y, b.x + b.w, b.y + b.h];
  }
  if (Number.isFinite(det.x1)) {
    return [Number(det.x1), Number(det.y1), Number(det.x2), Number(det.y2)];
  }
  return null;
}

export function isBoxExcludedByHudZones(box, frameW, frameH, cropRect, zones) {
  if (!Array.isArray(zones) || zones.length === 0 || !box || frameW <= 0 || frameH <= 0) {
    return false;
  }
  const crop = normalizeCropRect(cropRect);
  const cw = crop.w * frameW;
  const ch = crop.h * frameH;
  const cx0 = crop.x * frameW;
  const cy0 = crop.y * frameH;
  if (cw <= 1 || ch <= 1) return false;

  const [x1, y1, x2, y2] = box;
  const boxArea = Math.max(1, (x2 - x1) * (y2 - y1));
  const midX = (x1 + x2) * 0.5;
  const midY = (y1 + y2) * 0.5;

  for (const z of zones) {
    if (!z || typeof z !== 'object') continue;
    const zx1 = cx0 + clamp(Number(z.x) || 0, 0, 1) * cw;
    const zy1 = cy0 + clamp(Number(z.y) || 0, 0, 1) * ch;
    const zx2 = cx0 + clamp((Number(z.x) || 0) + (Number(z.w) || 0), 0, 1) * cw;
    const zy2 = cy0 + clamp((Number(z.y) || 0) + (Number(z.h) || 0), 0, 1) * ch;
    if (zx2 <= zx1 || zy2 <= zy1) continue;
    if (midX >= zx1 && midX <= zx2 && midY >= zy1 && midY <= zy2) return true;
    const ix1 = Math.max(x1, zx1);
    const iy1 = Math.max(y1, zy1);
    const ix2 = Math.min(x2, zx2);
    const iy2 = Math.min(y2, zy2);
    if (ix2 > ix1 && iy2 > iy1) {
      const inter = (ix2 - ix1) * (iy2 - iy1);
      if (inter / boxArea >= 0.45) return true;
    }
  }
  return false;
}

/**
 * Project a 2D detection bbox [x1, y1, x2, y2] to ground coordinates (x lateral right, z forward).
 * Returns null if the bbox is malformed or out of frame. Never returns NaN/Infinity/negative z.
 */
export function projectBboxToGround(box, frameW, frameH, camCfg = DEFAULT_SCENE_CAMERA, className = 'default') {
  if (!box || !Number.isFinite(frameW) || !Number.isFinite(frameH) || frameW <= 4 || frameH <= 4) {
    return null;
  }
  const [x1, y1, x2, y2] = box;
  if (![x1, y1, x2, y2].every(Number.isFinite)) return null;
  const bw = x2 - x1;
  const bh = y2 - y1;
  if (bw < 2 || bh < 2) return null;
  if (x2 < 0 || y2 < 0 || x1 > frameW || y1 > frameH) return null;

  const crop = normalizeCropRect(camCfg?.cropRect);
  const cx0 = crop.x * frameW;
  const cy0 = crop.y * frameH;
  const cw = crop.w * frameW;
  const ch = crop.h * frameH;
  const px0 = cx0 + cw * 0.5;
  const py0 = cy0 + ch * 0.5;

  const rawFocal = Number(camCfg?.focalPx);
  const baseFocal = clamp(Number.isFinite(rawFocal) ? rawFocal : 816, 220, 2400);
  const f = baseFocal * (ch / 576);
  const rawCamH = Number(camCfg?.camHeightM);
  const camHeightM = clamp(Number.isFinite(rawCamH) ? rawCamH : 3.5, 0.5, 60);
  const rawPitch = Number(camCfg?.pitchRad);
  const pitchRad = clamp(Number.isFinite(rawPitch) ? rawPitch : -0.34, -1.35, 0.45);
  const rawK1 = Number(camCfg?.k1);
  const k1 = clamp(Number.isFinite(rawK1) ? rawK1 : 0, -0.5, 0.5);

  const u = (x1 + x2) * 0.5;
  const v = y2; // bottom-center touches ground

  let nx = (u - px0) / f;
  let ny = (py0 - v) / f; // camera-up positive
  if (Math.abs(k1) > 1e-6) {
    const r2 = nx * nx + ny * ny;
    const radialScale = 1 / Math.max(0.45, 1 + k1 * r2);
    nx *= radialScale;
    ny *= radialScale;
  }

  const cosP = Math.cos(pitchRad);
  const sinP = Math.sin(pitchRad);
  const dirRight = nx;
  const dirUp = sinP + ny * cosP;
  const dirForward = cosP - ny * sinP;

  const priorH = CLASS_HEIGHT_PRIORS[className] || CLASS_HEIGHT_PRIORS.default;
  let x = 0;
  let z = 0;
  let horizonFallback = false;

  if (dirUp < -0.02 && dirForward > 0.02) {
    const t = camHeightM / -dirUp;
    z = clamp(dirForward * t, 0.8, 110);
    x = clamp(dirRight * t, -95, 95);
  } else {
    horizonFallback = true;
    z = clamp((priorH * f) / Math.max(8, bh), 2.0, 95);
    x = clamp(nx * z, -85, 85);
  }

  if (!Number.isFinite(x) || !Number.isFinite(z) || z <= 0) return null;

  // Cross-check with class height prior
  const expectedPxH = (priorH * f) / Math.max(1.0, z);
  const ratio = Math.max(expectedPxH / bh, bh / Math.max(1, expectedPxH));
  let confidence = horizonFallback ? 0.52 : 1.0;
  if (ratio > 1.85) {
    confidence = clamp(1.85 / ratio, 0.28, 0.78);
  }

  return {
    x,
    z,
    distM: Math.hypot(x, z),
    confidence,
    horizonFallback,
    heightRatio: ratio,
  };
}

export function computeMjpegWarmupState(transitionAtMs, nowMs, windowMs = 1500) {
  if (!Number.isFinite(transitionAtMs) || transitionAtMs <= 0) return false;
  return nowMs - transitionAtMs >= 0 && nowMs - transitionAtMs < windowMs;
}
