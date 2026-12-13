// Çevre Algısı (Scene Context) client-side skeleton — safe to remove completely

let latestSceneContext = null;

export function isSceneContextAvailable() {
  return false;
}

export function handleSceneContextEvent(msg) {
  if (!msg || msg.t !== 'scene_context' || !Array.isArray(msg.polygons)) return false;
  latestSceneContext = {
    ts: Number(msg.ts) || 0,
    provider: String(msg.provider || 'null'),
    polygons: msg.polygons,
  };
  return true;
}

export function projectContextPolygonsToGround(_camCfg) {
  // Future prompt: project road/building/tree polygons onto ground plane
  return latestSceneContext ? [] : [];
}

export function clearSceneContext() {
  latestSceneContext = null;
}
