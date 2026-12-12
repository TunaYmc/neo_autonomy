import * as THREE from '../vendor/three/build/three.module.min.js';
import { GLTFLoader } from '../vendor/three/examples/jsm/loaders/GLTFLoader.js';
import { clone as cloneSkeleton } from '../vendor/three/examples/jsm/utils/SkeletonUtils.js';
import { FOCAL_PX, GIMBAL_PITCH_RAD, VIEWPORT_HEIGHT, WORLD_LANDMARKS } from './flightEngine.js';

const QUALITY = {
  low: { width: 640, shadows: false, ratio: 1 },
  medium: { width: 960, shadows: false, ratio: 1 },
  high: { width: 1280, shadows: true, ratio: 1 },
};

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
    this.canvas.addEventListener('webglcontextlost', (event) => { event.preventDefault(); this.available = false; });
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
    model.traverse((v) => { if (v.isMesh) { v.castShadow = true; v.receiveShadow = true; } });
    const group = new THREE.Group(); group.add(model); this.scene.add(group);
    if (target.className !== 'car' && asset.animations.length) {
      const mixer = new THREE.AnimationMixer(model); const action = mixer.clipAction(asset.animations[0]); action.play();
      this.mixers.push({ mixer, targetId: target.id, action });
    }
    this.groups.set(target.id, group);
    return group;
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
      const anim = this.mixers.find((m) => m.targetId === target.id);
      if (anim) { anim.action.paused = speed < .05; anim.mixer.update(dt); }
    }
    for (const [id, group] of this.groups) group.visible = present.has(id);
    const wall = sim.occlusionWall;
    this.wall.visible = Boolean(wall);
    if (wall) { this.wall.position.set(-wall.x, wall.z, wall.y); this.wall.scale.set(wall.sx, wall.sz, wall.sy); this.wall.rotation.y = -wall.yaw || 0; }
    const p = sim.dronePos, yaw = sim.droneYawRad || 0;
    const pitch = GIMBAL_PITCH_RAD + (sim.dronePitchDeg || 0) * Math.PI / 180 * .35;
    this.camera.position.set(-p.x, p.z, p.y);
    this.camera.up.set(0, 1, 0);
    this.camera.lookAt(-p.x - Math.sin(yaw) * Math.cos(pitch), p.z + Math.sin(pitch), p.y + Math.cos(yaw) * Math.cos(pitch));
    this.camera.rotateZ(-(sim.droneRollDeg || 0) * Math.PI / 180 * .45);
    this.renderer.render(this.scene, this.camera);
    return true;
  }
}
