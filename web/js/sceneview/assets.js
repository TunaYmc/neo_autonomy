// Manifest-driven asset loader with shared GLB cache and uniform grey materials

export const FALLBACK_MANIFEST = {
  version: 1,
  classes: {
    person: { source: 'primitive:person', scale: 1, yawOffset: 0, yOffset: 0, color: '#9AA0AA', priorHeightM: 1.72 },
    car: { source: 'primitive:car', scale: 1, yawOffset: 0, yOffset: 0, color: '#8E949E', priorHeightM: 1.52 },
    bus: { source: 'primitive:car', scale: 1.65, yawOffset: 0, yOffset: 0, color: '#848B96', priorHeightM: 2.95 },
    truck: { source: 'primitive:car', scale: 1.45, yawOffset: 0, yOffset: 0, color: '#878D97', priorHeightM: 2.6 },
    bicycle: { source: 'primitive:bicycle', scale: 1, yawOffset: 0, yOffset: 0, color: '#969CA6', priorHeightM: 1.1 },
    motorcycle: { source: 'primitive:motorcycle', scale: 1, yawOffset: 0, yOffset: 0, color: '#9298A2', priorHeightM: 1.18 },
    boat: { source: 'primitive:boat', scale: 1, yawOffset: 0, yOffset: 0, color: '#8C939E', priorHeightM: 1.35 },
    chair: { source: 'primitive:chair', scale: 1, yawOffset: 0, yOffset: 0, color: '#9096A0', priorHeightM: 0.9 },
    default: { source: 'primitive:box', scale: 1, yawOffset: 0, yOffset: 0, color: '#8A909A', priorHeightM: 1.4 },
  },
};

const sharedGlbPromiseCache = new Map();

export function getSharedGlbCache() {
  return sharedGlbPromiseCache;
}

export async function loadSceneManifest(url = '/static/assets/sceneview/manifest.json') {
  try {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const parsed = await res.json();
    if (!parsed || typeof parsed.classes !== 'object') throw new Error('Invalid manifest');
    return parsed;
  } catch (err) {
    console.warn('[SceneView] Manifest yüklenemedi, yerleşik yedek kullanılıyor:', err);
    return FALLBACK_MANIFEST;
  }
}

export function buildPrimitiveGeometry(THREE, kind, targetHeight = 1.4) {
  let geom;
  if (kind === 'person') {
    geom = new THREE.CapsuleGeometry(0.24, Math.max(0.4, targetHeight - 0.5), 4, 8);
    geom.translate(0, targetHeight * 0.5, 0);
  } else if (kind === 'car') {
    geom = new THREE.BoxGeometry(1.85, targetHeight, 4.2);
    geom.translate(0, targetHeight * 0.5, 0);
  } else if (kind === 'bicycle' || kind === 'motorcycle') {
    geom = new THREE.BoxGeometry(0.62, targetHeight, 1.85);
    geom.translate(0, targetHeight * 0.5, 0);
  } else if (kind === 'boat') {
    geom = new THREE.BoxGeometry(2.1, targetHeight * 0.7, 4.6);
    geom.translate(0, targetHeight * 0.35, 0);
  } else if (kind === 'chair') {
    geom = new THREE.BoxGeometry(0.55, targetHeight, 0.55);
    geom.translate(0, targetHeight * 0.5, 0);
  } else {
    geom = new THREE.BoxGeometry(0.95, targetHeight, 0.95);
    geom.translate(0, targetHeight * 0.5, 0);
  }
  return geom;
}

export async function loadSceneAssets(THREE, GLTFLoader, manifest, onWarning = null) {
  const loader = new GLTFLoader();
  const classes = manifest?.classes || FALLBACK_MANIFEST.classes;
  const resolved = {};
  let fallbackCount = 0;

  for (const [clsName, spec] of Object.entries(classes)) {
    const hTarget = (Number(spec.priorHeightM) || 1.4) * (Number(spec.scale) || 1.0);
    const source = String(spec.source || 'primitive:box');
    const mat = new THREE.MeshStandardMaterial({
      color: spec.color || '#8E949E',
      roughness: 0.85,
      metalness: 0.08,
      transparent: true,
      opacity: 0.92,
    });

    let geom = null;
    if (source.startsWith('glb:')) {
      const glbPath = source.slice(4);
      try {
        if (!sharedGlbPromiseCache.has(glbPath)) {
          sharedGlbPromiseCache.set(glbPath, loader.loadAsync(glbPath));
        }
        const gltf = await sharedGlbPromiseCache.get(glbPath);
        const clone = gltf.scene.clone(true);
        clone.updateMatrixWorld(true);
        const box = new THREE.Box3().setFromObject(clone);
        const size = new THREE.Vector3();
        box.getSize(size);
        const normScale = hTarget / Math.max(0.05, size.y);
        clone.traverse((child) => {
          if (child.isMesh && !geom && child.geometry) {
            geom = child.geometry.clone();
            if (geom.attributes?.color) geom.deleteAttribute('color');
            if (!geom.attributes?.normal) geom.computeVertexNormals();
            geom.translate(-(box.min.x + box.max.x) * 0.5, -box.min.y, -(box.min.z + box.max.z) * 0.5);
            geom.scale(normScale, normScale, normScale);
          }
        });
      } catch (err) {
        fallbackCount += 1;
        console.warn(`[SceneView] Model yüklenemedi (${glbPath}), ilkel şekle düşülüyor:`, err);
        if (typeof onWarning === 'function') {
          onWarning(`Sahne modeli yüklenemedi (${clsName}); ilkel şekil kullanılıyor.`);
        }
      }
    }

    if (!geom) {
      const primKind = source.startsWith('primitive:') ? source.slice(10) : clsName;
      geom = buildPrimitiveGeometry(THREE, primKind, hTarget);
    }

    resolved[clsName] = {
      geometry: geom,
      material: mat,
      spec,
    };
  }

  return { resolved, fallbackCount };
}
