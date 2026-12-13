// Sahne Görünümü entry point & isolation flag

import { DEFAULT_SCENE_CAMERA } from './math.js';
import { SceneViewRenderer } from './renderer.js';
import { SceneObjectTracker } from './tracker.js';

export const SCENE_VIEW_ENABLED = true;

export async function createSceneViewController(canvasEl, options = {}) {
  if (!SCENE_VIEW_ENABLED || !canvasEl) return null;
  const renderer = new SceneViewRenderer(canvasEl, options);
  const tracker = new SceneObjectTracker();
  await renderer.initAssets();

  return {
    tracker,
    renderer,
    updateAndRender(detections, frameW, frameH, camCfg = DEFAULT_SCENE_CAMERA, opts = {}) {
      const nowMs = opts.nowMs ?? performance.now();
      const tracks = tracker.update(
        detections,
        frameW,
        frameH,
        camCfg,
        nowMs,
        opts.lockedTrackId ?? null,
        opts.lockedBox ?? null,
      );
      renderer.setLandmarks(opts.landmarks, opts.dronePos, opts.droneYawRad, opts.showLandmarks);
      return renderer.render(tracks, camCfg, opts.dtSec ?? 0.016, nowMs, {
        inspectorOpen: Boolean(opts.inspectorOpen),
        dronePitchDeg: opts.dronePitchDeg ?? 0,
        droneRollDeg: opts.droneRollDeg ?? 0,
        stickYaw: opts.stickYaw ?? 0,
      });
    },
    dispose() {
      tracker.reset();
      renderer.dispose();
    },
  };
}
