import * as THREE from '../../vendor/three/build/three.module.min.js';
import { GLTFLoader } from '../../vendor/three/examples/jsm/loaders/GLTFLoader.js';
import { loadSceneAssets, loadSceneManifest } from './assets.js';
import { clamp, normalizeCropRect } from './math.js';

const QUALITY_PRESETS = {
  low: { ratioCap: 1.0, shadows: false, fpsCap: 30, scale: 0.65 },
  medium: { ratioCap: 1.5, shadows: false, fpsCap: 60, scale: 0.85 },
  high: { ratioCap: 2.0, shadows: true, fpsCap: 60, scale: 1.0 },
};

const SCENE_CAM_PRESETS = {
  near: { backM: 4.5, upM: 2.8, lookAheadM: 9.0 },
  medium: { backM: 7.5, upM: 4.6, lookAheadM: 12.0 },
  far: { backM: 12.0, upM: 7.0, lookAheadM: 16.0 },
};

export class SceneViewRenderer {
  constructor(canvasEl, options = {}) {
    this.canvas = canvasEl;
    this.onWarning = options.onWarning || null;
    this.quality = 'medium';
    this.camPreset = 'medium';
    this.showGrid = true;
    this.viewMode = 'live'; // 'live' | 'hybrid' | 'scene'
    this.hybridOpacity = 0.45;
    this.lastRenderAt = 0;
    this.drawCalls = 0;
    this.disposed = false;
    this.contextLost = false;

    try {
      this.renderer = new THREE.WebGLRenderer({
        canvas: this.canvas,
        antialias: true,
        alpha: true,
        powerPreference: 'low-power',
      });
      this.renderer.outputColorSpace = THREE.SRGBColorSpace;
      this._onContextLost = (ev) => {
        ev.preventDefault();
        this.contextLost = true;
      };
      this._onContextRestored = () => {
        this.contextLost = false;
      };
      this.canvas.addEventListener('webglcontextlost', this._onContextLost);
      this.canvas.addEventListener('webglcontextrestored', this._onContextRestored);
    } catch (err) {
      this.renderer = null;
      this.contextLost = true;
      if (typeof this.onWarning === 'function') {
        this.onWarning('WebGL bağlamı başlatılamadı; Sahne Görünümü devre dışı.');
      }
      throw err;
    }

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#050608');
    this.scene.fog = new THREE.Fog('#050608', 22, 85);

    this.camera = new THREE.PerspectiveCamera(42, 1280 / 576, 0.2, 140);
    this.curCamPos = new THREE.Vector3(0, 3.5, 0);
    this.curLookAt = new THREE.Vector3(0, 0, 10);
    this.transitionProgress = 1.0;

    this.scene.add(new THREE.HemisphereLight('#DCE6F5', '#2A303B', 1.35));
    this.keyLight = new THREE.DirectionalLight('#FFFFFF', 1.25);
    this.keyLight.position.set(-8, 18, -6);
    this.scene.add(this.keyLight);

    // Decorative ground grid & horizon ring (clearly decorative, toggleable)
    this.decorGroup = new THREE.Group();
    this.gridHelper = new THREE.GridHelper(160, 64, '#262C36', '#161A22');
    this.gridHelper.position.y = 0.01;
    const horizonGeo = new THREE.RingGeometry(68, 68.35, 64);
    horizonGeo.rotateX(-Math.PI / 2);
    const horizonMat = new THREE.MeshBasicMaterial({
      color: '#2A313D',
      transparent: true,
      opacity: 0.45,
      side: THREE.DoubleSide,
    });
    this.horizonRing = new THREE.Mesh(horizonGeo, horizonMat);
    this.decorGroup.add(this.gridHelper, this.horizonRing);
    this.scene.add(this.decorGroup);

    // White low-poly drone model
    this.rotors = [];
    this.rotorPhase = 0;
    this.gridScrollX = 0;
    this.gridScrollZ = 0;
    this.gridYaw = 0;
    this.prevDroneWorld = null;
    this.droneMotion = { pitch: 0, roll: 0, yaw: 0, sx: 0, sy: 0, sz: 0 };
    this.droneGroup = this._buildDroneModel();
    this.scene.add(this.droneGroup);

    // Optional simulator landmarks group
    this.landmarksGroup = new THREE.Group();
    this.landmarksGroup.visible = false;
    this.scene.add(this.landmarksGroup);

    // Instanced pools per class (max 40 objects total)
    this.instancedPools = new Map();
    this.lockedHighlight = this._buildHighlightRing();
    this.scene.add(this.lockedHighlight);

    this._dummy = new THREE.Object3D();
    this._colorTmp = new THREE.Color();
    this.assetsReady = false;
    this.setQuality(this.quality);
  }

  _buildDroneModel() {
    const group = new THREE.Group();
    const whiteMat = new THREE.MeshStandardMaterial({ color: '#F2F4F8', roughness: 0.42, metalness: 0.15 });
    const accentMat = new THREE.MeshStandardMaterial({ color: '#4A5260', roughness: 0.65, metalness: 0.2 });
    const body = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.09, 0.36), whiteMat);
    const noseVisorMat = new THREE.MeshBasicMaterial({ color: '#64D2FF' });
    const noseVisor = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.045, 0.06), noseVisorMat);
    noseVisor.position.set(0, -0.01, 0.20);
    const noseCone = new THREE.Mesh(new THREE.ConeGeometry(0.055, 0.12, 4), noseVisorMat);
    noseCone.rotation.x = Math.PI / 2;
    noseCone.position.set(0, 0.02, 0.24);
    group.add(body, noseVisor, noseCone);
    const armGeo = new THREE.BoxGeometry(0.68, 0.03, 0.05);
    const arm1 = new THREE.Mesh(armGeo, whiteMat);
    arm1.rotation.y = Math.PI / 4;
    const arm2 = new THREE.Mesh(armGeo, whiteMat);
    arm2.rotation.y = -Math.PI / 4;
    group.add(arm1, arm2);
    const ringGeo = new THREE.TorusGeometry(0.12, 0.015, 6, 16);
    ringGeo.rotateX(Math.PI / 2);
    const bladeGeo = new THREE.BoxGeometry(0.2, 0.008, 0.025);
    const bladeMat = new THREE.MeshBasicMaterial({ color: '#9BA4B5' });
    for (const [rx, rz] of [[-0.24, 0.24], [0.24, 0.24], [-0.24, -0.24], [0.24, -0.24]]) {
      const r = new THREE.Mesh(ringGeo, accentMat);
      r.position.set(rx, 0.02, rz);
      const blade = new THREE.Mesh(bladeGeo, bladeMat);
      blade.position.set(rx, 0.03, rz);
      this.rotors.push(blade);
      group.add(r, blade);
    }
    return group;
  }

  _buildHighlightRing() {
    const group = new THREE.Group();
    const ringGeo = new THREE.RingGeometry(0.75, 1.05, 32);
    ringGeo.rotateX(-Math.PI / 2);
    const ringMat = new THREE.MeshBasicMaterial({
      color: '#0A84FF',
      transparent: true,
      opacity: 0.95,
      side: THREE.DoubleSide,
    });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    const beaconGeo = new THREE.CylinderGeometry(0.035, 0.035, 2.4, 8);
    const beaconMat = new THREE.MeshBasicMaterial({ color: '#3B9BFF', transparent: true, opacity: 0.72 });
    const beacon = new THREE.Mesh(beaconGeo, beaconMat);
    beacon.position.y = 1.2;
    group.add(ring, beacon);
    group.visible = false;
    group.position.y = 0.03;
    return group;
  }

  async initAssets() {
    const manifest = await loadSceneManifest();
    const { resolved } = await loadSceneAssets(THREE, GLTFLoader, manifest, this.onWarning);
    if (this.disposed) {
      for (const entry of Object.values(resolved)) {
        entry.geometry?.dispose?.();
        entry.material?.dispose?.();
      }
      return;
    }

    for (const [clsName, entry] of Object.entries(resolved)) {
      const im = new THREE.InstancedMesh(entry.geometry, entry.material, 40);
      im.setColorAt(0, new THREE.Color(entry.spec?.color || '#8E949E'));
      im.count = 0;
      im.frustumCulled = false;
      im.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      if (im.instanceColor) im.instanceColor.setUsage(THREE.DynamicDrawUsage);
      this.scene.add(im);
      this.instancedPools.set(clsName, { mesh: im, entry });
    }
    this.assetsReady = true;
  }

  setQuality(quality) {
    const q = QUALITY_PRESETS[quality] || QUALITY_PRESETS.medium;
    this.quality = quality in QUALITY_PRESETS ? quality : 'medium';
    const dpr = Math.min(window.devicePixelRatio || 1, q.ratioCap) * q.scale;
    this.renderer.setPixelRatio(dpr);
    this.renderer.shadowMap.enabled = q.shadows;
    this.keyLight.castShadow = q.shadows;
    this.resize();
  }

  resize() {
    if (!this.canvas || this.disposed) return;
    const w = Math.max(240, window.innerWidth);
    const h = Math.max(180, window.innerHeight);
    if (this._lastW !== w || this._lastH !== h) {
      this._lastW = w;
      this._lastH = h;
      this.renderer.setSize(w, h, false);
    }
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  setMode(mode) {
    if (mode !== this.viewMode) {
      this.viewMode = mode;
      this.transitionProgress = 0;
    }
  }

  setShowGrid(show) {
    this.showGrid = Boolean(show);
    this.decorGroup.visible = this.showGrid;
  }

  setLandmarks(landmarks, dronePos, droneYawRad, enabled) {
    this.landmarksGroup.visible = Boolean(enabled);
    if (!enabled || !Array.isArray(landmarks)) return;
    if (this.landmarksGroup.children.length === 0) {
      const treeMat = new THREE.MeshStandardMaterial({ color: '#454B55', roughness: 0.9 });
      const bldMat = new THREE.MeshStandardMaterial({ color: '#393F48', roughness: 0.9 });
      for (const item of landmarks) {
        const geo = new THREE.BoxGeometry(item.sx || 1.5, item.sz || 3.0, item.sy || 1.5);
        const m = new THREE.Mesh(geo, item.type === 'tree' ? treeMat : bldMat);
        m.userData = { wx: item.x, wy: item.y, h: item.sz || 3.0 };
        this.landmarksGroup.add(m);
      }
    }
    const yawR = Number(droneYawRad) || 0;
    const sinY = Math.sin(yawR);
    const cosY = Math.cos(yawR);
    for (const m of this.landmarksGroup.children) {
      const dx = m.userData.wx - (dronePos?.x || 0);
      const dy = m.userData.wy - (dronePos?.y || 0);
      const forward = dx * sinY + dy * cosY;
      const right = dx * cosY - dy * sinY;
      m.position.set(-right, m.userData.h * 0.5, forward);
      m.rotation.y = yawR;
    }
  }

  render(tracks, camCfg, dtSec = 0.016, nowMs = performance.now(), telemetry = {}) {
    if (this.disposed || this.contextLost || !this.renderer || this.viewMode === 'live' || !this.assetsReady) return false;
    const q = QUALITY_PRESETS[this.quality] || QUALITY_PRESETS.medium;
    if (nowMs - this.lastRenderAt < 1000 / q.fpsCap - 1) return false;
    this.lastRenderAt = nowMs;

    const w = Math.max(240, window.innerWidth);
    const h = Math.max(180, window.innerHeight);
    if (this._lastW !== w || this._lastH !== h) {
      this._lastW = w;
      this._lastH = h;
      this.renderer.setSize(w, h, false);
    }
    const rawCamH = Number(camCfg?.camHeightM);
    const camH = clamp(Number.isFinite(rawCamH) ? rawCamH : 3.5, 0.5, 60);
    const rawPitch = Number(camCfg?.pitchRad);
    const pitchRad = clamp(Number.isFinite(rawPitch) ? rawPitch : -0.34, -1.35, 0.45);
    const rawFocal = Number(camCfg?.focalPx);
    const focalPx = clamp(Number.isFinite(rawFocal) ? rawFocal : 816, 220, 2400);
    const crop = normalizeCropRect(camCfg?.cropRect);

    // Hybrid mode uses transparent background over darkened video; Scene mode uses black + fog
    if (this.viewMode === 'hybrid') {
      this.scene.background = null;
      this.scene.fog = null;
      this.renderer.setClearColor('#000000', 0);
      this.droneGroup.visible = false;
      const vr = telemetry.videoRect;
      if (vr && vr.scale > 0) {
        const vw = 1280 * vr.scale;
        const vh = 576 * vr.scale;
        const cvx = vr.offsetX + (crop.x || 0) * vw;
        const cvy = vr.offsetY + (crop.y || 0) * vh;
        const cvw = Math.max(10, (crop.w || 1) * vw);
        const cvh = Math.max(10, (crop.h || 1) * vh);
        this.camera.aspect = cvw / cvh;
        this.camera.setViewOffset(cvw, cvh, -cvx, -cvy, w, h);
      } else {
        this.camera.aspect = w / h;
        this.camera.clearViewOffset();
      }
    } else {
      this.scene.background = new THREE.Color('#050608');
      this.scene.fog = new THREE.Fog('#050608', 22, 85);
      this.renderer.setClearColor('#050608', 1);
      this.droneGroup.visible = true;
      this.camera.aspect = w / h;
      if (telemetry.inspectorOpen && w >= 1100) {
        this.camera.setViewOffset(w, h, 180, 0, w, h);
      } else {
        this.camera.clearViewOffset();
      }
    }

    // Drone sits around (0, camH, 0) with smooth spring surge/sway & pitch/roll/yaw banking
    const sPitch = clamp(Number(telemetry.stickPitch) || 0, -1, 1);
    const sRoll = clamp(Number(telemetry.stickRoll) || 0, -1, 1);
    const sYaw = clamp(Number(telemetry.stickYaw) || 0, -1, 1);
    const sThr = clamp(Number(telemetry.stickThrottle) || 0, -1, 1);

    const dPitchRad = clamp(((Number(telemetry.dronePitchDeg) || 0) * Math.PI) / 180, -0.45, 0.45);
    const dRollRad = clamp(((Number(telemetry.droneRollDeg) || 0) * Math.PI) / 180, -0.45, 0.45);
    const targetTiltPitch = clamp(dPitchRad + sPitch * 0.34, -0.48, 0.48);
    const targetTiltRoll = clamp(dRollRad + sRoll * 0.38, -0.48, 0.48);
    const targetTiltYaw = clamp(sYaw * 0.56, -0.58, 0.58);

    const mLerp = clamp(dtSec * 11.0, 0.12, 0.48);
    this.droneMotion.pitch += (targetTiltPitch - this.droneMotion.pitch) * mLerp;
    this.droneMotion.roll += (targetTiltRoll - this.droneMotion.roll) * mLerp;
    this.droneMotion.yaw += (targetTiltYaw - this.droneMotion.yaw) * mLerp;
    this.droneMotion.sx += (-sRoll * 0.52 - this.droneMotion.sx) * mLerp;
    this.droneMotion.sy += (sThr * 0.34 - this.droneMotion.sy) * mLerp;
    this.droneMotion.sz += (sPitch * 0.58 - this.droneMotion.sz) * mLerp;

    this.droneGroup.position.set(this.droneMotion.sx, camH + this.droneMotion.sy, this.droneMotion.sz);
    this.droneGroup.rotation.set(this.droneMotion.pitch, -this.droneMotion.yaw, -this.droneMotion.roll);
    this.rotorPhase = (this.rotorPhase + dtSec * 32.0) % (Math.PI * 2);
    for (let ri = 0; ri < this.rotors.length; ri++) {
      this.rotors[ri].rotation.y = ri % 2 === 0 ? this.rotorPhase : -this.rotorPhase;
    }

    // World-locked ground grid (cell = 2.5 m): stationary targets never slide on the grid during Circle/Yaw
    const gridCell = 2.5;
    if (telemetry.dronePos && Number.isFinite(telemetry.dronePos.x) && Number.isFinite(telemetry.dronePos.y)) {
      const yawR = Number(telemetry.droneYawRad) || 0;
      const gx = Math.round(telemetry.dronePos.x / gridCell) * gridCell;
      const gy = Math.round(telemetry.dronePos.y / gridCell) * gridCell;
      const dx = gx - telemetry.dronePos.x;
      const dy = gy - telemetry.dronePos.y;
      const right = dx * Math.cos(yawR) - dy * Math.sin(yawR);
      const fwd = dx * Math.sin(yawR) + dy * Math.cos(yawR);
      this.gridHelper.position.set(-right, 0.01, fwd);
      this.gridHelper.rotation.y = yawR;
    } else {
      this.gridScrollX = ((this.gridScrollX - sRoll * 4.5 * dtSec) % gridCell + gridCell) % gridCell;
      this.gridScrollZ = ((this.gridScrollZ - sPitch * 4.5 * dtSec) % gridCell + gridCell) % gridCell;
      this.gridYaw += sYaw * 1.45 * dtSec;
      const c = Math.cos(this.gridYaw);
      const s = Math.sin(this.gridYaw);
      const ox = this.gridScrollX - gridCell * 0.5;
      const oz = this.gridScrollZ - gridCell * 0.5;
      this.gridHelper.position.set(ox * c - oz * s, 0.01, ox * s + oz * c);
      this.gridHelper.rotation.y = this.gridYaw;
    }

    // Camera pose targets: Hybrid = aligned with real pinhole camera, Scene = virtual chase cam
    const targetFov = (2 * Math.atan(576 / (2 * focalPx)) * 180) / Math.PI;
    this.camera.fov = clamp(targetFov, 12, 110);
    this.camera.updateProjectionMatrix();

    const targetPos = new THREE.Vector3();
    const targetLook = new THREE.Vector3();
    if (this.viewMode === 'hybrid') {
      targetPos.set(0, camH, 0);
      targetLook.set(0, camH + Math.sin(pitchRad) * 12, Math.cos(pitchRad) * 12);
    } else {
      const preset = SCENE_CAM_PRESETS[this.camPreset] || SCENE_CAM_PRESETS.medium;
      const yawLag = this.droneMotion.yaw;
      targetPos.set(-yawLag * 1.15, camH + preset.upM * 0.72, -preset.backM);
      targetLook.set(yawLag * 2.2, Math.max(0.5, camH * 0.62), preset.lookAheadM);
    }

    this.transitionProgress = Math.min(1.0, this.transitionProgress + dtSec / 0.6);
    const lerpAlpha = this.transitionProgress < 1.0 ? clamp(dtSec / 0.14, 0.1, 0.45) : 1.0;
    this.curCamPos.lerp(targetPos, lerpAlpha);
    this.curLookAt.lerp(targetLook, lerpAlpha);
    this.camera.position.copy(this.curCamPos);
    this.camera.lookAt(this.curLookAt);

    // Populate InstancedMesh pools
    const counts = new Map();
    for (const k of this.instancedPools.keys()) counts.set(k, 0);

    this.lockedHighlight.visible = false;
    for (const tr of tracks || []) {
      const poolKey = this.instancedPools.has(tr.className) ? tr.className : 'default';
      const pool = this.instancedPools.get(poolKey);
      if (!pool) continue;
      const idx = counts.get(poolKey) || 0;
      if (idx >= 40) continue;

      const distFade = clamp(1 - (tr.distM - 18) / 55, 0.32, 1.0);
      const alpha = clamp(tr.fadeAlpha * distFade * (tr.confidence < 0.7 ? 0.72 : 1.0), 0.18, 1.0);
      const fadeScale = tr.fadeAlpha < 0.98 ? 0.72 + 0.28 * tr.fadeAlpha : 1.0;
      this._dummy.position.set(-tr.x, pool.entry.spec.yOffset || 0, tr.z);
      this._dummy.rotation.set(0, -(tr.yawRad || 0) + (pool.entry.spec.yawOffset || 0), 0);
      this._dummy.scale.setScalar(fadeScale);
      this._dummy.updateMatrix();
      pool.mesh.setMatrixAt(idx, this._dummy.matrix);

      if (tr.isLocked) {
        this._colorTmp.set('#3B9BFF');
        this.lockedHighlight.visible = true;
        this.lockedHighlight.position.set(-tr.x, 0.03, tr.z);
        this.lockedHighlight.scale.setScalar(tr.className === 'car' ? 2.2 : 1.0);
      } else {
        this._colorTmp.set(pool.entry.spec.color || '#8E949E').multiplyScalar(0.55 + 0.45 * alpha);
      }
      pool.mesh.setColorAt(idx, this._colorTmp);
      counts.set(poolKey, idx + 1);
    }

    for (const [k, pool] of this.instancedPools) {
      const n = counts.get(k) || 0;
      pool.mesh.count = n;
      pool.mesh.instanceMatrix.needsUpdate = true;
      if (pool.mesh.instanceColor) pool.mesh.instanceColor.needsUpdate = true;
    }

    this.renderer.render(this.scene, this.camera);
    this.drawCalls = this.renderer.info.render.calls;
    return true;
  }

  dispose() {
    this.disposed = true;
    if (this.canvas) {
      if (this._onContextLost) this.canvas.removeEventListener('webglcontextlost', this._onContextLost);
      if (this._onContextRestored) this.canvas.removeEventListener('webglcontextrestored', this._onContextRestored);
    }
    for (const pool of this.instancedPools.values()) {
      pool.mesh.geometry?.dispose();
      pool.mesh.material?.dispose();
      pool.mesh.dispose?.();
    }
    this.instancedPools.clear();
    this.keyLight?.shadow?.map?.dispose?.();
    const disposeObjectTree = (obj) => {
      if (!obj) return;
      obj.traverse?.((child) => {
        child.geometry?.dispose?.();
        if (Array.isArray(child.material)) child.material.forEach((m) => m?.dispose?.());
        else child.material?.dispose?.();
      });
    };
    disposeObjectTree(this.gridHelper);
    disposeObjectTree(this.horizonRing);
    disposeObjectTree(this.droneGroup);
    disposeObjectTree(this.landmarksGroup);
    disposeObjectTree(this.lockedHighlight);
    this.renderer?.dispose();
  }
}
