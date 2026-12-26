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
  update(detections, frameW, frameH, camCfg, nowMs = performance.now(), lockedTrackId = null, lockedBox = null, dronePose = null) {
    const dtSec = 0.05;
    const matchedKeys = new Set();
    const list = Array.isArray(detections) ? detections : [];
    const lockedBoxTuple = lockedBox ? extractBoxTuple(lockedBox) : null;
    const lockedClass = lockedBox ? normalizeClassName(lockedBox) : 'default';
    const lockedProj = lockedBoxTuple ? projectBboxToGround(lockedBoxTuple, frameW, frameH, camCfg, lockedClass) : null;
    const hasPose = Boolean(dronePose && Number.isFinite(dronePose.x) && Number.isFinite(dronePose.y));
    const sinY = hasPose ? Math.sin(dronePose.yawRad || 0) : 0;
    const cosY = hasPose ? Math.cos(dronePose.yawRad || 0) : 1;

    let bestLockedKey = null;
    let bestLockedDist = 1.8;

    for (const det of list) {
      const box = extractBoxTuple(det);
      if (!box) continue;
      if (isBoxExcludedByHudZones(box, frameW, frameH, camCfg?.cropRect, camCfg?.hudExclusionZones)) {
        continue;
      }
      const className = normalizeClassName(det);
      const proj = projectBboxToGround(box, frameW, frameH, camCfg, className);
      if (!proj) continue;

      const worldX = hasPose ? dronePose.x + proj.x * cosY + proj.z * sinY : null;
      const worldY = hasPose ? dronePose.y - proj.x * sinY + proj.z * cosY : null;

      const rawId = Number.isFinite(det.track_id) ? Number(det.track_id) : -1;
      let key = rawId >= 0 ? `id:${rawId}` : null;

      // Spatial deduplication: if a ByteTrack ID switched or -1 reused, adopt nearby unclaimed same-class track
      if (key && !this.tracks.has(key)) {
        let adoptKey = null;
        let adoptDist = 1.8;
        for (const [k, tr] of this.tracks) {
          if (matchedKeys.has(k) || tr.className !== className) continue;
          const d = hasPose && tr.hasWorld
            ? Math.hypot(tr.wx - worldX, tr.wy - worldY)
            : Math.hypot(tr.x - proj.x, tr.z - proj.z);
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
          const d = hasPose && tr.hasWorld
            ? Math.hypot(tr.wx - worldX, tr.wy - worldY)
            : Math.hypot(tr.x - proj.x, tr.z - proj.z);
          if (d < bestDist) {
            bestDist = d;
            bestKey = k;
          }
        }
        key = bestKey || `tmp:${this.nextTempId--}`;
      }

      matchedKeys.add(key);
      const prev = this.tracks.get(key);
      const isIdLocked = lockedTrackId !== null && rawId >= 0 && rawId === lockedTrackId;
      if (lockedTrackId === null && lockedProj) {
        const ld = Math.hypot(proj.x - lockedProj.x, proj.z - lockedProj.z);
        if (ld < bestLockedDist) {
          bestLockedDist = ld;
          bestLockedKey = key;
        }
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
          wx: worldX ?? 0,
          wy: worldY ?? 0,
          wvx: 0,
          wvy: 0,
          hasWorld: hasPose,
          yawRad: 0,
          worldYawRad: 0,
          hasHeading: false,
          confidence: proj.confidence,
          fadeAlpha: 1.0,
          isLocked: isIdLocked,
          lastSeenMs: nowMs,
          firstSeenMs: nowMs,
          teleportStrike: 0,
          distM: proj.distM,
        });
        continue;
      }

      const stepDt = clamp((nowMs - prev.lastSeenMs) / 1000, 0.016, 0.35) || dtSec;
      const jumpDist = hasPose && prev.hasWorld
        ? Math.hypot(worldX - prev.wx, worldY - prev.wy)
        : Math.hypot(proj.x - prev.x, proj.z - prev.z);

      // Teleport guard: ignore single-frame >8 m jumps unless confirmed twice consecutively
      if (jumpDist > TELEPORT_JUMP_M && prev.teleportStrike < 1) {
        prev.teleportStrike += 1;
        prev.isLocked = isIdLocked;
        continue;
      }
      const wasTeleportConfirmed = prev.teleportStrike >= 1 && jumpDist > TELEPORT_JUMP_M;
      prev.teleportStrike = 0;

      // Stronger smoothing when height prior cross-check shows uncertainty
      const alpha = wasTeleportConfirmed ? 1.0 : clamp(0.18 + 0.24 * proj.confidence, 0.14, 0.42);
      if (hasPose) {
        if (!prev.hasWorld) {
          prev.wx = worldX;
          prev.wy = worldY;
          prev.wvx = 0;
          prev.wvy = 0;
          prev.hasWorld = true;
        } else {
          const nwx = prev.wx * (1 - alpha) + worldX * alpha;
          const nwy = prev.wy * (1 - alpha) + worldY * alpha;
          if (wasTeleportConfirmed) {
            prev.wvx = 0;
            prev.wvy = 0;
          } else {
            prev.wvx = prev.wvx * 0.72 + ((nwx - prev.wx) / stepDt) * 0.28;
            prev.wvy = prev.wvy * 0.72 + ((nwy - prev.wy) / stepDt) * 0.28;
          }
          prev.wx = nwx;
          prev.wy = nwy;
        }
        const dx = prev.wx - dronePose.x;
        const dy = prev.wy - dronePose.y;
        prev.x = dx * cosY - dy * sinY;
        prev.z = dx * sinY + dy * cosY;
        prev.vx = prev.wvx * cosY - prev.wvy * sinY;
        prev.vz = prev.wvx * sinY + prev.wvy * cosY;
      } else {
        prev.hasWorld = false;
        const nx = prev.x * (1 - alpha) + proj.x * alpha;
        const nz = prev.z * (1 - alpha) + proj.z * alpha;
        if (wasTeleportConfirmed) {
          prev.vx = 0;
          prev.vz = 0;
        } else {
          prev.vx = prev.vx * 0.72 + ((nx - prev.x) / stepDt) * 0.28;
          prev.vz = prev.vz * 0.72 + ((nz - prev.z) / stepDt) * 0.28;
        }
        prev.x = nx;
        prev.z = nz;
      }

      prev.distM = Math.hypot(prev.x, prev.z);
      prev.className = className;
      prev.confidence = proj.confidence;
      prev.isLocked = isIdLocked;
      prev.lastSeenMs = nowMs;
      prev.fadeAlpha = Math.min(1.0, prev.fadeAlpha + 0.35);

      const droneYawSafe = hasPose && Number.isFinite(dronePose.yawRad) ? dronePose.yawRad : 0;
      const speed = hasPose && prev.hasWorld
        ? Math.hypot(prev.wvx, prev.wvy)
        : Math.hypot(prev.vx, prev.vz);
      if (speed >= MIN_HEADING_SPEED_MS) {
        if (hasPose && prev.hasWorld) {
          const targetWorldYaw = Math.atan2(prev.wvx, prev.wvy);
          if (!prev.hasHeading) {
            prev.worldYawRad = targetWorldYaw;
            prev.hasHeading = true;
          } else {
            let diff = targetWorldYaw - prev.worldYawRad;
            while (diff > Math.PI) diff -= 2 * Math.PI;
            while (diff < -Math.PI) diff += 2 * Math.PI;
            if (Math.abs(diff) > 0.12) {
              prev.worldYawRad += diff * 0.25;
            }
          }
          let relYaw = prev.worldYawRad - droneYawSafe;
          while (relYaw > Math.PI) relYaw -= 2 * Math.PI;
          while (relYaw < -Math.PI) relYaw += 2 * Math.PI;
          prev.yawRad = relYaw;
        } else {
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
      } else if (hasPose && prev.hasWorld && prev.hasHeading) {
        let relYaw = prev.worldYawRad - droneYawSafe;
        while (relYaw > Math.PI) relYaw -= 2 * Math.PI;
        while (relYaw < -Math.PI) relYaw += 2 * Math.PI;
        prev.yawRad = relYaw;
      }
    }

    if (lockedTrackId === null && bestLockedKey && this.tracks.has(bestLockedKey)) {
      for (const [k, tr] of this.tracks) {
        tr.isLocked = k === bestLockedKey;
      }
    }

    // Apply 1.5s loss tolerance & fade out missing tracks; clear stale lock if another ID is locked
    for (const [k, tr] of this.tracks) {
      if (matchedKeys.has(k)) continue;
      if (lockedTrackId !== null && tr.trackId !== lockedTrackId) {
        tr.isLocked = false;
      }
      const missingMs = nowMs - tr.lastSeenMs;
      if (missingMs > LOST_TOLERANCE_MS) {
        this.tracks.delete(k);
        continue;
      }
      tr.fadeAlpha = clamp(1 - missingMs / LOST_TOLERANCE_MS, 0.05, 1.0);
    }

    // Prioritize closest objects up to MAX_RENDER_OBJECTS (applying optional syncOffsetMs lead)
    return this.getSortedTracks(camCfg?.syncOffsetMs ?? 0);
  }

  predictStep(dtSec = 0.016, syncOffsetMs = 0, dronePose = null, nowMs = null) {
    const dt = clamp(Number(dtSec) || 0.016, 0.004, 0.05);
    const damp = Math.pow(0.92, dt * 60);
    const hasPose = Boolean(dronePose && Number.isFinite(dronePose.x) && Number.isFinite(dronePose.y));
    const yaw = hasPose && Number.isFinite(dronePose.yawRad) ? dronePose.yawRad : 0;
    const sinY = hasPose ? Math.sin(yaw) : 0;
    const cosY = hasPose ? Math.cos(yaw) : 1;
    for (const [k, tr] of this.tracks) {
      if (nowMs !== null && Number.isFinite(nowMs)) {
        const missingMs = nowMs - tr.lastSeenMs;
        if (missingMs > LOST_TOLERANCE_MS) {
          this.tracks.delete(k);
          continue;
        }
        if (missingMs > 120) {
          tr.fadeAlpha = clamp(1 - missingMs / LOST_TOLERANCE_MS, 0.05, 1.0);
        }
      }
      if (hasPose && tr.hasWorld) {
        tr.wx += tr.wvx * dt;
        tr.wy += tr.wvy * dt;
        tr.wvx *= damp;
        tr.wvy *= damp;
        const dx = tr.wx - dronePose.x;
        const dy = tr.wy - dronePose.y;
        tr.x = dx * cosY - dy * sinY;
        tr.z = dx * sinY + dy * cosY;
        tr.vx = tr.wvx * cosY - tr.wvy * sinY;
        tr.vz = tr.wvx * sinY + tr.wvy * cosY;
        if (tr.hasHeading) {
          let relYaw = (tr.worldYawRad || 0) - yaw;
          while (relYaw > Math.PI) relYaw -= 2 * Math.PI;
          while (relYaw < -Math.PI) relYaw += 2 * Math.PI;
          tr.yawRad = relYaw;
        }
      } else {
        tr.x += tr.vx * dt;
        tr.z += tr.vz * dt;
        tr.vx *= damp;
        tr.vz *= damp;
      }
      tr.distM = Math.hypot(tr.x, tr.z);
    }
    return this.getSortedTracks(syncOffsetMs);
  }

  getSortedTracks(syncOffsetMs = 0) {
    const leadSec = clamp((Number(syncOffsetMs) || 0) / 1000, -0.5, 0.5);
    const out = Array.from(this.tracks.values(), (tr) => {
      if (Math.abs(leadSec) < 1e-4) return tr;
      const lx = tr.x + tr.vx * leadSec;
      const lz = Math.max(0.5, tr.z + tr.vz * leadSec);
      return { ...tr, x: lx, z: lz, distM: Math.hypot(lx, lz) };
    });
    out.sort((a, b) => (a.isLocked === b.isLocked ? a.distM - b.distM : a.isLocked ? -1 : 1));
    return out.slice(0, MAX_RENDER_OBJECTS);
  }
}
