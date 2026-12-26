// Manifest-driven asset loader with shared GLB cache and uniform grey materials

export const FALLBACK_MANIFEST = {
  version: 1,
  classes: {
    person: { source: 'primitive:person', scale: 1, yawOffset: 0, yOffset: 0, color: '#9AA0AA', priorHeightM: 1.72 },
    car: { source: 'primitive:car', scale: 1, yawOffset: 0, yOffset: 0, color: '#8E949E', priorHeightM: 1.52 },
    bus: { source: 'primitive:car', scale: 1, yawOffset: 0, yOffset: 0, color: '#848B96', priorHeightM: 2.95 },
    truck: { source: 'primitive:car', scale: 1, yawOffset: 0, yOffset: 0, color: '#878D97', priorHeightM: 2.6 },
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
    if (!parsed || !parsed.classes || typeof parsed.classes !== 'object' || Array.isArray(parsed.classes)) {
      throw new Error('Invalid manifest');
    }
    return {
      ...parsed,
      classes: { ...FALLBACK_MANIFEST.classes, ...parsed.classes },
    };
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

function mergeBakedGeometries(THREE, geometries) {
  if (!geometries.length) return null;
  if (geometries.length === 1) return geometries[0];
  let totalVerts = 0;
  const nonIndexed = geometries.map((g) => {
    const ni = g.index ? g.toNonIndexed() : g;
    if (g.index) g.dispose();
    if (!ni.attributes?.normal) ni.computeVertexNormals();
    totalVerts += ni.attributes.position.count;
    return ni;
  });
  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  let offset = 0;
  for (const ni of nonIndexed) {
    const pos = ni.attributes.position.array;
    const norm = ni.attributes.normal.array;
    positions.set(pos, offset);
    normals.set(norm, offset);
    offset += pos.length;
    ni.dispose();
  }
  const merged = new THREE.BufferGeometry();
  merged.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  merged.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  return merged;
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
          const p = loader.loadAsync(glbPath).catch((err) => {
            sharedGlbPromiseCache.delete(glbPath);
            throw err;
          });
          sharedGlbPromiseCache.set(glbPath, p);
        }
        const gltf = await sharedGlbPromiseCache.get(glbPath);
        const clone = gltf.scene.clone(true);
        clone.updateMatrixWorld(true);
        const box = new THREE.Box3().setFromObject(clone);
        const size = new THREE.Vector3();
        box.getSize(size);
        const normScale = hTarget / Math.max(0.05, size.y);
        const cx = (box.min.x + box.max.x) * 0.5;
        const cy = box.min.y;
        const cz = (box.min.z + box.max.z) * 0.5;
        const parts = [];
        clone.traverse((child) => {
          if (child.isMesh && child.geometry) {
            const part = child.geometry.clone();
            if (part.attributes?.color) part.deleteAttribute('color');
            part.applyMatrix4(child.matrixWorld);
            part.translate(-cx, -cy, -cz);
            part.scale(normScale, normScale, normScale);
            if (!part.attributes?.normal) part.computeVertexNormals();
            parts.push(part);
          }
        });
        geom = mergeBakedGeometries(THREE, parts);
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
