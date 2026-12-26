// Sahne Görünümü entry point & isolation flag

import { DEFAULT_SCENE_CAMERA } from './math.js';
import { SceneViewRenderer } from './renderer.js';
import { SceneObjectTracker } from './tracker.js';

export const SCENE_VIEW_ENABLED = true;

export async function createSceneViewController(canvasEl, options = {}) {
  if (!SCENE_VIEW_ENABLED || !canvasEl) return null;
  const renderer = new SceneViewRenderer(canvasEl, options);
  const tracker = new SceneObjectTracker();
  try {
    await renderer.initAssets();
  } catch (err) {
    renderer.dispose();
    throw err;
  }

  let lastDetRef = null;
  let lastDetTime = 0;

  return {
    tracker,
    renderer,
    updateAndRender(detections, frameW, frameH, camCfg = DEFAULT_SCENE_CAMERA, opts = {}) {
      const nowMs = opts.nowMs ?? performance.now();
      const dtSec = opts.dtSec ?? 0.016;
      const isNew = opts.hasNewDetections !== undefined
        ? Boolean(opts.hasNewDetections)
        : (detections !== lastDetRef || nowMs - lastDetTime > 120);
      let tracks;
      if (isNew) {
        lastDetRef = detections;
        lastDetTime = nowMs;
        tracks = tracker.update(
          detections,
          frameW,
          frameH,
          camCfg,
          nowMs,
          opts.lockedTrackId ?? null,
          opts.lockedBox ?? null,
          opts.dronePose ?? null,
        );
      } else {
        tracks = tracker.predictStep(dtSec, camCfg?.syncOffsetMs ?? 0, opts.dronePose ?? null, nowMs);
      }
      renderer.setLandmarks(opts.landmarks, opts.dronePos, opts.droneYawRad, opts.showLandmarks);
      return renderer.render(tracks, camCfg, dtSec, nowMs, {
        inspectorOpen: Boolean(opts.inspectorOpen),
        videoRect: opts.videoRect || null,
        dronePitchDeg: opts.dronePitchDeg ?? 0,
        droneRollDeg: opts.droneRollDeg ?? 0,
        stickYaw: opts.stickYaw ?? 0,
        stickPitch: opts.stickPitch ?? 0,
        stickRoll: opts.stickRoll ?? 0,
        stickThrottle: opts.stickThrottle ?? 0,
        dronePos: opts.dronePos ?? null,
        droneYawRad: opts.droneYawRad ?? 0,
      });
    },
    dispose() {
      tracker.reset();
      renderer.dispose();
    },
  };
}
