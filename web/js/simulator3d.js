import * as THREE from '../vendor/three/build/three.module.min.js';
import { GLTFLoader } from '../vendor/three/examples/jsm/loaders/GLTFLoader.js';
import { clone as cloneSkeleton } from '../vendor/three/examples/jsm/utils/SkeletonUtils.js';
import { FOCAL_PX, GIMBAL_PITCH_RAD, VIEWPORT_HEIGHT, WORLD_LANDMARKS } from './flightEngine.js';

const QUALITY = {
  low: { width: 640, shadows: false, ratio: 1 },
  medium: { width: 960, shadows: false, ratio: 1 },
  high: { width: 1280, shadows: true, ratio: 1 },
};

const OUTFIT_FALLBACKS = [
  { jacket: '#0A84FF', pants: '#1B365D', shoes: '#E5E7EB' },
  { jacket: '#FF9F0A', pants: '#272A30', shoes: '#E5E7EB' },
  { jacket: '#30D158', pants: '#1F2937', shoes: '#E5E7EB' },
  { jacket: '#FF375F', pants: '#1E293B', shoes: '#E5E7EB' },
];

export class Simulator3D {
  constructor() {
    this.canvas = document.createElement('canvas');
    this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true, preserveDrawingBuffer: true, powerPreference: 'low-power' });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#c2d6e7');
    this.scene.fog = new THREE.Fog('#c2d6e7', 42, 140);
    this.camera = new THREE.PerspectiveCamera(2 * Math.atan(VIEWPORT_HEIGHT / (2 * FOCAL_PX)) * 180 / Math.PI, 1280 / 576, 0.15, 200);
    this.scene.add(new THREE.HemisphereLight('#f4f8ff', '#66765f', 2.1));
    this.sun = new THREE.DirectionalLight('#ffffff', 2.1);
    this.sun.position.set(-12, 25, -8);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(1024, 1024);
    Object.assign(this.sun.shadow.camera, { left: -30, right: 30, top: 30, bottom: -30 });
    this.scene.add(this.sun);
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(300, 300), new THREE.MeshStandardMaterial({ color: '#71836e', roughness: 1 }));
    ground.rotation.x = -Math.PI / 2;
    ground.receiveShadow = true;
    this.scene.add(ground);
    this.groups = new Map();
    this.mixers = [];
    this.clock = new THREE.Clock();
    const mat = (color) => new THREE.MeshStandardMaterial({ color, roughness: .85 });
    for (const item of WORLD_LANDMARKS) {
      const g = new THREE.Group();
      if (item.type === 'tree') {
        const trunk = new THREE.Mesh(new THREE.CylinderGeometry(.18, .28, item.sz * .45, 6), mat('#67513a'));
        trunk.position.y = item.sz * .225;
        const foliage = new THREE.Mesh(new THREE.ConeGeometry(item.sx, item.sz * .75, 7), mat('#44754a'));
        foliage.position.y = item.sz * .64;
        g.add(trunk, foliage);
      } else {
        const building = new THREE.Mesh(new THREE.BoxGeometry(item.sx, item.sz, item.sy), mat('#b0b5af'));
        building.position.y = item.sz / 2;
        g.add(building);
      }
      g.position.set(-item.x, 0, item.y);
      g.traverse((v) => { if (v.isMesh) { v.castShadow = true; v.receiveShadow = true; } });
      this.scene.add(g);
    }
    this.wall = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), mat('#b6a387'));
    this.wall.castShadow = true;
    this.scene.add(this.wall);
    this.setQuality('medium');
    this._onContextLost = (event) => { event.preventDefault(); this.available = false; };
    this._onContextRestored = () => { this.available = Boolean(this.models); };
    this.canvas.addEventListener('webglcontextlost', this._onContextLost);
    this.canvas.addEventListener('webglcontextrestored', this._onContextRestored);
    this.available = false;
  }

  async load() {
    const loader = new GLTFLoader();
    const [person, car] = await Promise.all([
      loader.loadAsync('/static/assets/models/person.glb'),
      loader.loadAsync('/static/assets/models/car.glb'),
    ]);
    this.models = { person, car };
    this.available = true;
  }

  setQuality(quality) {
    const q = QUALITY[quality] || QUALITY.medium;
    this.quality = quality in QUALITY ? quality : 'medium';
    this.renderer.setPixelRatio(q.ratio);
    this.renderer.setSize(q.width, Math.round(q.width * 576 / 1280), false);
    this.renderer.shadowMap.enabled = q.shadows;
    this.sun.castShadow = q.shadows;
  }

  createTarget(target) {
    const asset = this.models[target.className === 'car' ? 'car' : 'person'];
    const model = cloneSkeleton(asset.scene);
    model.updateMatrixWorld(true);
    model.traverse((v) => { if (v.isSkinnedMesh) v.skeleton.update(); });
    const bounds = new THREE.Box3().setFromObject(model, true);
    const size = new THREE.Vector3(); bounds.getSize(size);
    const height = target.className === 'car' ? 1.7 : 1.75;
    const scale = height / Math.max(size.y, .01);
    model.scale.setScalar(scale);
    model.position.set(-(bounds.min.x + bounds.max.x) * scale / 2, -bounds.min.y * scale, -(bounds.min.z + bounds.max.z) * scale / 2);
    model.traverse((v) => {
      if (v.isMesh) {
        v.castShadow = true;
        v.receiveShadow = true;
      }
    });
    const group = new THREE.Group(); group.add(model); this.scene.add(group);
    if (target.className !== 'car') {
      group.userData.outfitUniforms = this._applyPersonOutfit(model, target);
    }
    if (target.className !== 'car' && asset.animations.length) {
      const mixer = new THREE.AnimationMixer(model); const action = mixer.clipAction(asset.animations[0]); action.play();
      this.mixers.push({ mixer, targetId: target.id, action });
    }
    this.groups.set(target.id, group);
    return group;
  }

  _applyPersonOutfit(model, target) {
    const idx = Math.max(0, (parseInt(String(target?.id || '').replace(/\D+/g, ''), 10) || 1) - 1) % OUTFIT_FALLBACKS.length;
    const palette = OUTFIT_FALLBACKS[idx];
    const jacketColor = new THREE.Color(target?.jacketColor || palette.jacket);
    const pantsColor = new THREE.Color(target?.pantsColor || palette.pants);
    const shoeColor = new THREE.Color(target?.shoeColor || palette.shoes);
    const outfitUniforms = [];

    model.traverse((v) => {
      if (!v.isMesh || !v.material || !v.geometry) return;
      if (!v.geometry.boundingBox) v.geometry.computeBoundingBox();
      const bb = v.geometry.boundingBox;
      const minY = bb ? bb.min.y : -0.95;
      const maxY = bb ? bb.max.y : 0.95;
      const mats = Array.isArray(v.material) ? v.material : [v.material];
      const cloned = mats.map((m) => {
        const mat = m.clone();
        const wristsUniform = { value: target?.wristsRaised ? 1.0 : 0.0 };
        const walkPhaseUniform = { value: 0.0 };
        const walkAmountUniform = { value: 0.0 };
        outfitUniforms.push({ wrists: wristsUniform, walkPhase: walkPhaseUniform, walkAmount: walkAmountUniform });
        mat.customProgramCacheKey = () => 'sim-person-outfit-v3';
        mat.onBeforeCompile = (shader) => {
          shader.uniforms.uJacketColor = { value: jacketColor };
          shader.uniforms.uPantsColor = { value: pantsColor };
          shader.uniforms.uShoeColor = { value: shoeColor };
          shader.uniforms.uMinY = { value: minY };
          shader.uniforms.uMaxY = { value: maxY };
          shader.uniforms.uWristsRaised = wristsUniform;
          shader.uniforms.uWalkPhase = walkPhaseUniform;
          shader.uniforms.uWalkAmount = walkAmountUniform;
          shader.vertexShader = [
            'varying vec3 vOutfitPos;',
            'uniform float uMinY;',
            'uniform float uMaxY;',
            'uniform float uWristsRaised;',
            'uniform float uWalkPhase;',
            'uniform float uWalkAmount;',
          ].join('\n') + '\n' + shader.vertexShader.replace(
            '#include <begin_vertex>',
            `#include <begin_vertex>
            vOutfitPos = position;
            {
              float hSpan = max(uMaxY - uMinY, 0.001);
              float yNormV = clamp((position.y - uMinY) / hSpan, 0.0, 1.0);
              float armMask = smoothstep(0.175, 0.205, abs(position.x))
                            * smoothstep(0.36, 0.40, yNormV)
                            * (1.0 - smoothstep(0.79, 0.83, yNormV));
              float legMask = (1.0 - smoothstep(0.45, 0.50, yNormV))
                            * smoothstep(0.03, 0.07, abs(position.x));
              float sideSgn = position.x >= 0.0 ? 1.0 : -1.0;

              if (uWalkAmount > 0.01) {
                float swing = sin(uWalkPhase) * 0.42 * uWalkAmount * sideSgn;
                if (legMask > 0.01) {
                  float hipY = uMinY + hSpan * 0.485;
                  float dy = transformed.y - hipY;
                  float dz = transformed.z;
                  float cL = cos(swing);
                  float sL = sin(swing);
                  vec2 rotYZ = vec2(dy * cL - dz * sL, dy * sL + dz * cL);
                  transformed.y = mix(transformed.y, hipY + rotYZ.x, legMask);
                  transformed.z = mix(transformed.z, rotYZ.y, legMask);
                }
                if (uWristsRaised < 0.05 && armMask > 0.01) {
                  float shY = uMinY + hSpan * 0.785;
                  float armSwing = -swing * 0.75;
                  float dyA = transformed.y - shY;
                  float dzA = transformed.z;
                  float cA = cos(armSwing);
                  float sA = sin(armSwing);
                  vec2 rotArmYZ = vec2(dyA * cA - dzA * sA, dyA * sA + dzA * cA);
                  transformed.y = mix(transformed.y, shY + rotArmYZ.x, armMask);
                  transformed.z = mix(transformed.z, rotArmYZ.y, armMask);
                }
              }

              if (uWristsRaised > 0.01 && armMask > 0.01) {
                vec2 pivot = vec2(sideSgn * 0.19, uMinY + hSpan * 0.785);
                float theta = sideSgn * 2.45 * uWristsRaised;
                float c = cos(theta);
                float s = sin(theta);
                vec2 rel = transformed.xy - pivot;
                vec2 rot = vec2(rel.x * c - rel.y * s, rel.x * s + rel.y * c);
                transformed.xy = mix(transformed.xy, pivot + rot, armMask);
              }
            }`
          );
          shader.fragmentShader = [
            'varying vec3 vOutfitPos;',
            'uniform vec3 uJacketColor;',
            'uniform vec3 uPantsColor;',
            'uniform vec3 uShoeColor;',
            'uniform float uMinY;',
            'uniform float uMaxY;',
          ].join('\n') + '\n' + shader.fragmentShader.replace(
            '#include <map_fragment>',
            `#include <map_fragment>
            {
              float yNorm = clamp((vOutfitPos.y - uMinY) / max(uMaxY - uMinY, 0.001), 0.0, 1.0);
              float luma = dot(diffuseColor.rgb, vec3(0.299, 0.587, 0.114));
              float shade = mix(0.62, 1.18, clamp(luma * 1.4, 0.0, 1.0));
              float shoeMask = 1.0 - smoothstep(0.065, 0.085, yNorm);
              float pantsMask = smoothstep(0.065, 0.085, yNorm) * (1.0 - smoothstep(0.48, 0.505, yNorm));
              float handMask = smoothstep(0.39, 0.42, yNorm) * (1.0 - smoothstep(0.51, 0.54, yNorm)) * smoothstep(0.18, 0.22, abs(vOutfitPos.x));
              float jacketMask = smoothstep(0.48, 0.505, yNorm) * (1.0 - smoothstep(0.825, 0.848, yNorm)) * (1.0 - handMask);
              vec3 outfitCol = diffuseColor.rgb;
              outfitCol = mix(outfitCol, uShoeColor * shade, shoeMask);
              outfitCol = mix(outfitCol, uPantsColor * shade, pantsMask);
              outfitCol = mix(outfitCol, uJacketColor * shade, jacketMask);
              diffuseColor.rgb = outfitCol;
            }`
          );
        };
        mat.needsUpdate = true;
        return mat;
      });
      v.material = Array.isArray(v.material) ? cloned : cloned[0];
    });
    return outfitUniforms;
  }

  render(sim) {
    if (!this.available || !sim?.dronePos) return false;
    const dt = Math.min(this.clock.getDelta(), .05);
    const present = new Set();
    for (const target of sim.targets || []) {
      present.add(target.id);
      const group = this.groups.get(target.id) || this.createTarget(target);
      group.visible = true;
      group.position.set(-target.pos.x, 0, target.pos.y);
      const speed = Math.hypot(target.vx || 0, target.vy || 0);
      if (speed > .05) group.rotation.y = -Math.atan2(target.vx || 0, target.vy || 0);
      if (group.userData?.outfitUniforms) {
        const raisedVal = target.wristsRaised ? 1.0 : 0.0;
        const walkAmt = speed > 0.05 ? Math.min(1.0, speed / 1.6) : 0.0;
        if (!group.userData.walkPhase) group.userData.walkPhase = 0;
        if (speed > 0.05) group.userData.walkPhase += dt * (2.6 + speed * 2.2);
        for (const u of group.userData.outfitUniforms) {
          u.wrists.value = raisedVal;
          u.walkAmount.value = walkAmt;
          u.walkPhase.value = group.userData.walkPhase;
        }
      }
      const anim = this.mixers.find((m) => m.targetId === target.id);
      if (anim) { anim.action.paused = speed < .05; anim.mixer.update(dt); }
    }
    for (const [id, group] of this.groups) group.visible = present.has(id);
    const wall = sim.occlusionWall;
    this.wall.visible = Boolean(wall);
    if (wall) { this.wall.position.set(-wall.x, wall.z, wall.y); this.wall.scale.set(wall.sx, wall.sz, wall.sy); this.wall.rotation.y = -wall.yaw || 0; }
    const p = sim.dronePos, yaw = Number.isFinite(sim.droneYawRad) ? sim.droneYawRad : 0;
    if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y) || !Number.isFinite(p.z)) return false;
    const pitch = GIMBAL_PITCH_RAD + (sim.dronePitchDeg || 0) * Math.PI / 180 * .35;
    this.camera.position.set(-p.x, p.z, p.y);
    this.camera.up.set(0, 1, 0);
    this.camera.lookAt(-p.x - Math.sin(yaw) * Math.cos(pitch), p.z + Math.sin(pitch), p.y + Math.cos(yaw) * Math.cos(pitch));
    this.camera.rotateZ(-(sim.droneRollDeg || 0) * Math.PI / 180 * .45);
    this.renderer.render(this.scene, this.camera);
    return true;
  }

  dispose() {
    this.available = false;
    if (this.canvas) {
      if (this._onContextLost) this.canvas.removeEventListener('webglcontextlost', this._onContextLost);
      if (this._onContextRestored) this.canvas.removeEventListener('webglcontextrestored', this._onContextRestored);
    }
    this.mixers.forEach((m) => m.mixer?.stopAllAction?.());
    this.mixers = [];
    const disposeMat = (m) => {
      if (!m) return;
      for (const k of ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'emissiveMap', 'aoMap']) {
        m[k]?.dispose?.();
      }
      m.dispose?.();
    };
    const disposeTree = (root) => {
      root?.traverse?.((obj) => {
        obj.geometry?.dispose?.();
        if (Array.isArray(obj.material)) obj.material.forEach(disposeMat);
        else disposeMat(obj.material);
      });
    };
    disposeTree(this.scene);
    if (this.models) {
      disposeTree(this.models.person);
      disposeTree(this.models.car);
    }
    this.sun?.shadow?.map?.dispose?.();
    this.groups.clear();
    this.renderer?.dispose?.();
  }
}
