import {
  clamp,
  extractBoxTuple,
  isBoxExcludedByHudZones,
  normalizeClassName,
  projectBboxToGround,
} from './math.js';

const MAX_RENDER_OBJECTS = 40;
const LOST_TOLERANCE_MS = 1500;
const TELEPORT_JUMP_M = 8.0;
const MIN_HEADING_SPEED_MS = 0.45;

export class SceneObjectTracker {
  constructor() {
    this.tracks = new Map();
    this.nextTempId = -1000;
  }

  reset() {
    this.tracks.clear();
  }

  /**
   * Update ground tracks from raw detections.
   * @param {Array} detections - [{track_id, cls_id, label, conf, bbox:[x1,y1,x2,y2]}]
   * @param {number} frameW
   * @param {number} frameH
   * @param {object} camCfg
   * @param {number} nowMs
   * @param {number|null} lockedTrackId
   */
  update(detections, frameW, frameH, camCfg, nowMs = performance.now(), lockedTrackId = null, lockedBox = null) {
    const dtSec = 0.05;
    const matchedKeys = new Set();
    const list = Array.isArray(detections) ? detections : [];
    const lockedBoxTuple = lockedBox ? extractBoxTuple(lockedBox) : null;
    const lockedProj = lockedBoxTuple ? projectBboxToGround(lockedBoxTuple, frameW, frameH, camCfg) : null;

    for (const det of list) {
      const box = extractBoxTuple(det);
      if (!box) continue;
      if (isBoxExcludedByHudZones(box, frameW, frameH, camCfg?.cropRect, camCfg?.hudExclusionZones)) {
        continue;
      }
      const className = normalizeClassName(det);
      const proj = projectBboxToGround(box, frameW, frameH, camCfg, className);
      if (!proj) continue;

      const rawId = Number.isFinite(det.track_id) ? Number(det.track_id) : -1;
      let key = rawId >= 0 ? `id:${rawId}` : null;

      // Spatial deduplication: if a ByteTrack ID switched or -1 reused, adopt nearby unclaimed same-class track
      if (key && !this.tracks.has(key)) {
        let adoptKey = null;
        let adoptDist = 1.8;
        for (const [k, tr] of this.tracks) {
          if (matchedKeys.has(k) || tr.className !== className) continue;
          const d = Math.hypot(tr.x - proj.x, tr.z - proj.z);
          if (d < adoptDist) {
            adoptDist = d;
            adoptKey = k;
          }
        }
        if (adoptKey) {
          const adopted = this.tracks.get(adoptKey);
          this.tracks.delete(adoptKey);
          adopted.key = key;
          adopted.trackId = rawId;
          this.tracks.set(key, adopted);
        }
      }

      // Associate unassigned (-1) detections by nearest active ground position & class
      if (!key) {
        let bestKey = null;
        let bestDist = 3.2;
        for (const [k, tr] of this.tracks) {
          if (matchedKeys.has(k) || tr.className !== className) continue;
          const d = Math.hypot(tr.x - proj.x, tr.z - proj.z);
          if (d < bestDist) {
            bestDist = d;
            bestKey = k;
          }
        }
        key = bestKey || `tmp:${this.nextTempId--}`;
      }

      matchedKeys.add(key);
      const prev = this.tracks.get(key);
      let isLocked = lockedTrackId !== null && rawId >= 0 && rawId === lockedTrackId;
      if (!isLocked && lockedProj && Math.hypot(proj.x - lockedProj.x, proj.z - lockedProj.z) < 1.8) {
        isLocked = true;
      }

      if (!prev) {
        this.tracks.set(key, {
          key,
          trackId: rawId,
          className,
          x: proj.x,
          z: proj.z,
          vx: 0,
          vz: 0,
          yawRad: 0,
          hasHeading: false,
          confidence: proj.confidence,
          fadeAlpha: 1.0,
          isLocked,
          lastSeenMs: nowMs,
          firstSeenMs: nowMs,
          teleportStrike: 0,
          distM: proj.distM,
        });
        continue;
      }

      const stepDt = clamp((nowMs - prev.lastSeenMs) / 1000, 0.016, 0.35) || dtSec;
      const jumpDist = Math.hypot(proj.x - prev.x, proj.z - prev.z);

      // Teleport guard: ignore single-frame >8 m jumps unless confirmed twice consecutively
      if (jumpDist > TELEPORT_JUMP_M && prev.teleportStrike < 1) {
        prev.teleportStrike += 1;
        prev.lastSeenMs = nowMs;
        prev.isLocked = isLocked;
        continue;
      }
      prev.teleportStrike = 0;

      // Stronger smoothing when height prior cross-check shows uncertainty
      const alpha = clamp(0.18 + 0.24 * proj.confidence, 0.14, 0.42);
      const nx = prev.x * (1 - alpha) + proj.x * alpha;
      const nz = prev.z * (1 - alpha) + proj.z * alpha;
      const instVx = (nx - prev.x) / stepDt;
      const instVz = (nz - prev.z) / stepDt;
      prev.vx = prev.vx * 0.72 + instVx * 0.28;
      prev.vz = prev.vz * 0.72 + instVz * 0.28;
      prev.x = nx;
      prev.z = nz;
      prev.distM = Math.hypot(nx, nz);
      prev.className = className;
      prev.confidence = proj.confidence;
      prev.isLocked = isLocked;
      prev.lastSeenMs = nowMs;
      prev.fadeAlpha = Math.min(1.0, prev.fadeAlpha + 0.35);

      const speed = Math.hypot(prev.vx, prev.vz);
      if (speed >= MIN_HEADING_SPEED_MS) {
        const targetYaw = Math.atan2(prev.vx, prev.vz);
        if (!prev.hasHeading) {
          prev.yawRad = targetYaw;
          prev.hasHeading = true;
        } else {
          let diff = targetYaw - prev.yawRad;
          while (diff > Math.PI) diff -= 2 * Math.PI;
          while (diff < -Math.PI) diff += 2 * Math.PI;
          if (Math.abs(diff) > 0.12) {
            prev.yawRad += diff * 0.25;
          }
        }
      }
    }

    // Apply 1.5s loss tolerance & fade out missing tracks
    for (const [k, tr] of this.tracks) {
      if (matchedKeys.has(k)) continue;
      const missingMs = nowMs - tr.lastSeenMs;
      if (missingMs > LOST_TOLERANCE_MS) {
        this.tracks.delete(k);
        continue;
      }
      tr.fadeAlpha = clamp(1 - missingMs / LOST_TOLERANCE_MS, 0.05, 1.0);
    }

    // Prioritize closest objects up to MAX_RENDER_OBJECTS
    return this.getSortedTracks();
  }

  predictStep(dtSec = 0.016) {
    const dt = clamp(Number(dtSec) || 0.016, 0.004, 0.05);
    const damp = Math.pow(0.92, dt * 60);
    for (const tr of this.tracks.values()) {
      tr.x += tr.vx * dt;
      tr.z += tr.vz * dt;
      tr.vx *= damp;
      tr.vz *= damp;
      tr.distM = Math.hypot(tr.x, tr.z);
    }
    return this.getSortedTracks();
  }

  getSortedTracks() {
    const out = Array.from(this.tracks.values());
    out.sort((a, b) => (a.isLocked === b.isLocked ? a.distM - b.distM : a.isLocked ? -1 : 1));
    return out.slice(0, MAX_RENDER_OBJECTS);
  }
}
