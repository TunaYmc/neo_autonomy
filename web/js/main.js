// ============================================================================
// DJI Neo Autonomy — Main Controller (Native ES Module, Zero Bundler)
// ============================================================================

import {
  clamp,
  createInitialSimState,
  DEFAULT_CALIBRATION,
  isPointInBBox,
  PROFILE_PRESETS,
  stepSimulator,
  stickToPixelOffset,
  triggerEmergencyStop,
  VIEWPORT_HEIGHT,
  VIEWPORT_WIDTH,
  WORLD_LANDMARKS,
} from './flightEngine.js';
import {
  BlackboxBuffer,
  generateFlightReportMarkdown,
  generateTelemetryCsv,
  renderTelemetrySvgChart,
  summarizeBlackbox,
} from './blackbox.js';
import { GcsWsClient } from './wsClient.js';
import { clientToLogical, renderHudCanvas } from './canvasHud.js';
import { Simulator3D } from './simulator3d.js';

// ============================================================================
// Application State
// ============================================================================

const SCENE_PREFS_KEY = 'neo_autonomy_scene_view_v1';
const DEFAULT_SCENE_PREFS = {
  viewMode: 'live', // 'live' | 'hybrid' | 'scene'
  hybridOpacity: 45,
  camHeightM: 3.5,
  pitchRad: -0.34,
  focalPx: 816,
  k1: 0.0,
  syncOffsetMs: 0,
  camPreset: 'medium',
  quality: 'medium',
  showGrid: true,
  showLandmarks: false,
  cropRect: { x: 0, y: 0, w: 1, h: 1 },
  hudExclusionZones: [],
};

function loadScenePrefs() {
  try {
    const raw = localStorage.getItem(SCENE_PREFS_KEY);
    if (!raw) return { ...DEFAULT_SCENE_PREFS, cropRect: { ...DEFAULT_SCENE_PREFS.cropRect }, hudExclusionZones: [] };
    const parsed = JSON.parse(raw);
    return {
      ...DEFAULT_SCENE_PREFS,
      ...parsed,
      cropRect: { ...DEFAULT_SCENE_PREFS.cropRect, ...(parsed?.cropRect || {}) },
      hudExclusionZones: Array.isArray(parsed?.hudExclusionZones) ? parsed.hudExclusionZones : [],
    };
  } catch {
    return { ...DEFAULT_SCENE_PREFS, cropRect: { ...DEFAULT_SCENE_PREFS.cropRect }, hudExclusionZones: [] };
  }
}

const scenePrefs = loadScenePrefs();
function saveScenePrefs() {
  try {
    localStorage.setItem(SCENE_PREFS_KEY, JSON.stringify(scenePrefs));
  } catch {}
}

let sceneViewCtrl = null;
let sceneViewLoading = false;
let sceneViewDisabled = false;
let mjpegWarmupUntilMs = 0;
let drawingHudZone = false;
let hudZoneDraft = null;
let cropGuideVisible = false;

const viewModeSegment = document.getElementById('view-mode-segment');
const viewModeSlider = document.getElementById('view-mode-slider');
const hybridVideoDimmer = document.getElementById('hybrid-video-dimmer');
const sceneViewCanvas = document.getElementById('scene-view-canvas');
const sceneEstimateBadge = document.getElementById('scene-estimate-badge');
const sceneClickHint = document.getElementById('scene-click-hint');
const sceneViewPanel = document.getElementById('scene-view-panel');

const state = {
  operatingMode: 'live_ws', // 'live_ws' | 'simulator'
  viewMode: scenePrefs.viewMode || 'live',
  wsStatus: 'disconnected', // 'disconnected' | 'connecting' | 'connected' | 'reconnecting'
  inspectorOpen: true,
  isTracking: false,
  flightMode: 'Follow',
  profile: 'Dengeli',
  maxSpeedPct: PROFILE_PRESETS.Dengeli.maxSpeedPct,
  followDistanceMultiplier: 1.0,
  orbitDirection: 1,
  orbitSpeedPct: 25,
  preApproachActive: false,
  autoWalk: false,
  simScenario: 'idle',
  simWindMode: 'off',
  simRthActive: false,
  simYoloActive: false,
  simYoloDetections: null,
  simYoloInfMs: 0,
  simYoloReason: 'init',
  allowedClasses: new Set(['person', 'bicycle', 'car', 'dog']),
  calibration: {
    left: { ...DEFAULT_CALIBRATION.left },
    right: { ...DEFAULT_CALIBRATION.right },
  },
  calibrationPickMode: null, // 'left' | 'right' | null
  simState: createInitialSimState(),
  // Live WS state
  liveImg: new Image(),
  mjpegImg: document.getElementById('mjpeg-stream-img'),
  mjpegReady: false,
  liveFrameW: VIEWPORT_WIDTH,
  liveFrameH: VIEWPORT_HEIGHT,
  liveDetections: [],
  liveLockedId: null,
  livePilotCandidateBbox: null,
  liveRthCandidate: null,
  liveBbox: null,
  liveEmaBbox: null,
  liveKalmanPred: null,
  liveTrackState: 'IDLE',
  liveFps: 0.0,
  liveYoloMs: 0.0,
  liveAgeMs: 0.0,
  liveWsMs: 0,
  liveBatteryPct: null,
  liveAltitudeM: null,
  liveSpeedMs: null,
  phoneConnected: null,
  simGamepad: null,
  liveErrX: 0,
  liveErrDist: 0,
  liveCmdJerk: 0,
  liveLeftStick: { x: 0, y: 0, dx: 0, dy: 0 },
  liveRightStick: { x: 0, y: 0, dx: 0, dy: 0 },
  liveRth: {},
  bookmarkCount: 0,
  blackboxManualRecording: false,
  sliderDragging: false,
  sliderLockUntil: 0,
  targetDragging: false,
  fpsSmooth: 60.0,
  keys: {
    w: false,
    a: false,
    s: false,
    d: false,
    arrowUp: false,
    arrowDown: false,
    arrowLeft: false,
    arrowRight: false,
  },
};

const blackbox = new BlackboxBuffer();
let toastTimer = null;
let confirmedOrbit = { direction: 1, speed: 25 };
let lastFocusedBeforeModal = null;
let diagPollTimer = null;

const MODE_TO_UI = { FOLLOW: 'Follow', CIRCLE: 'Circle', MANUAL: 'Manual' };
const UI_TO_MODE = { Follow: 'FOLLOW', Circle: 'CIRCLE', Manual: 'MANUAL' };
const PROFILE_TO_UI = { CINEMATIC: 'Sinematek', BALANCED: 'Dengeli', DYNAMIC: 'Dinamik' };
const UI_TO_PROFILE = { Sinematek: 'CINEMATIC', Dengeli: 'BALANCED', Dinamik: 'DYNAMIC' };

// ============================================================================
// DOM References
// ============================================================================

const hudStage = document.getElementById('hud-stage');
const canvas = /** @type {HTMLCanvasElement} */ (document.getElementById('drone-hud-canvas'));
const ctx = canvas.getContext('2d');

const connPill = document.getElementById('conn-pill');
const connLabel = document.getElementById('conn-label');
const phoneLabel = document.getElementById('phone-label');
const phonePill = document.getElementById('phone-pill');
const hudBattery = document.getElementById('hud-battery');
const hudAltitude = document.getElementById('hud-altitude');
const hudSpeed = document.getElementById('hud-speed');
const hudFps = document.getElementById('hud-fps');
const hudLatency = document.getElementById('hud-latency');
const flightStatusBadge = document.getElementById('flight-status-badge');
const trackStateBadge = document.getElementById('track-state-badge');

const flightModeSegment = document.getElementById('flight-mode-segment');
const flightModeSlider = document.getElementById('flight-mode-slider');
const inspectorFlightModeSegment = document.getElementById('inspector-flight-mode-segment');
const inspectorFlightModeSlider = document.getElementById('inspector-flight-mode-slider');
const opModeSegment = document.getElementById('op-mode-segment');
const opModeSlider = document.getElementById('op-mode-slider');
const profileSegment = document.getElementById('profile-segment');
const profileSlider = document.getElementById('profile-slider');
const reportTabSegment = document.getElementById('report-tab-segment');
const reportTabSlider = document.getElementById('report-tab-slider');

const inspectorDrawer = document.getElementById('inspector-drawer');
const inspectorSubtitle = document.getElementById('inspector-mode-subtitle');
const btnToggleInspector = document.getElementById('btn-toggle-inspector');
const btnCollapseInspector = document.getElementById('btn-collapse-inspector');
const btnReopenInspector = document.getElementById('btn-reopen-inspector');

const wsConfigCard = document.getElementById('ws-config-card');
const wsLatencyBadge = document.getElementById('ws-latency-badge');
const btnWsConnect = document.getElementById('btn-ws-connect');
const wsDropBanner = document.getElementById('ws-drop-banner');
const calibrationPickBanner = document.getElementById('calibration-pick-banner');
const calibrationPickText = document.getElementById('calibration-pick-text');
const statusToast = document.getElementById('status-toast');
const statusToastText = document.getElementById('status-toast-text');

const simQuickDock = document.getElementById('sim-quick-dock');
const btnAutoWalk = document.getElementById('btn-auto-walk');
const labelAutoWalk = document.getElementById('label-auto-walk');
const btnOcclusionTest = document.getElementById('btn-occlusion-test');
const btnSimWrists = document.getElementById('btn-sim-wrists');
const labelSimWrists = document.getElementById('label-sim-wrists');
const btnSimWrists2 = document.getElementById('btn-sim-wrists-2');
const labelSimWrists2 = document.getElementById('label-sim-wrists-2');
const labelOcclusionTest = document.getElementById('label-occlusion-test');
const dockErrX = document.getElementById('dock-err-x');
const dockErrDist = document.getElementById('dock-err-dist');
const dockDist3d = document.getElementById('dock-dist-3d');
const dockDetectorEl = document.getElementById('dock-detector');
const simScenarioSelect = document.getElementById('sim-scenario-select');
const simWindSelect = document.getElementById('sim-wind-select');
const simQualitySelect = document.getElementById('sim-quality-select');
let simulator3d = null;
let simulator3dLoading = null;
async function ensureSimulator3D() {
  if (simulator3d?.available) return true;
  if (!simulator3dLoading) simulator3dLoading = (async () => {
    let renderer;
    try { renderer = new Simulator3D(); renderer.setQuality(simQualitySelect.value); }
    catch { try { renderer = new Simulator3D(); renderer.setQuality('low'); simQualitySelect.value = 'low'; } catch { showToast('3D başlatılamadı. Tarayıcıda WebGL 2 ve donanım hızlandırmayı kontrol edin.'); return false; } }
    try { await renderer.load(); simulator3d = renderer; return true; }
    catch { renderer.renderer.dispose(); showToast('3D modeller yüklenemedi. Uygulama dosyalarını kontrol edin.'); return false; }
  })();
  try { return await simulator3dLoading; } finally { simulator3dLoading = null; }
}
const btnSimReset = document.getElementById('btn-sim-reset');

const btnToggleTracking = document.getElementById('btn-toggle-tracking');
const btnResetCalibration = document.getElementById('btn-reset-calibration');
const btnEmergencyStop = document.getElementById('btn-emergency-stop');
const circleParamsBox = document.getElementById('circle-params-box');
const profileDescription = document.getElementById('profile-description');
const hudCmdJerk = document.getElementById('hud-cmd-jerk');

const orbitSpeedSlider = /** @type {HTMLInputElement} */ (document.getElementById('orbit-speed-slider'));
const valOrbitSpeed = document.getElementById('val-orbit-speed');
const followDistSlider = /** @type {HTMLInputElement} */ (document.getElementById('follow-dist-slider'));
const valFollowDist = document.getElementById('val-follow-dist');
const maxSpeedSlider = /** @type {HTMLInputElement} */ (document.getElementById('max-speed-slider'));
const valMaxSpeed = document.getElementById('val-max-speed');

const classFilterGroup = document.getElementById('class-filter-group');
const activeClassesCount = document.getElementById('active-classes-count');
const readoutLeftStick = document.getElementById('readout-left-stick');
const readoutRightStick = document.getElementById('readout-right-stick');
const btnPickLeft = document.getElementById('btn-pick-left');
const btnPickRight = document.getElementById('btn-pick-right');
const valLeftRadius = document.getElementById('val-left-radius');
const valRightRadius = document.getElementById('val-right-radius');
const valBookmarkCount = document.getElementById('val-bookmark-count');

const blackboxModal = document.getElementById('blackbox-modal');
const guideModal = document.getElementById('guide-modal');

// ============================================================================
// WebSocket Client Setup (20 Hz Telemetry, Token Auth, Auto-Hover & Shutdown Sync)
// ============================================================================

function scaleBboxToLogical(bbox, fw, fh, extra = {}) {
  if (!Array.isArray(bbox) || bbox.length < 4 || fw <= 0 || fh <= 0) return null;
  const sx = VIEWPORT_WIDTH / fw;
  const sy = VIEWPORT_HEIGHT / fh;
  const x = bbox[0] * sx;
  const y = bbox[1] * sy;
  const w = Math.max(4, (bbox[2] - bbox[0]) * sx);
  const h = Math.max(4, (bbox[3] - bbox[1]) * sy);
  return { x, y, w, h, ...extra };
}

const wsClient = new GcsWsClient({
  onStatusChange(status) {
    state.wsStatus = status;
    if (status !== 'connected') state.phoneConnected = null;
    if (status !== 'connected') state.simGamepad = null;
    async function ensureSceneViewLoaded() {
  if (sceneViewCtrl || sceneViewLoading || sceneViewDisabled) return;
  sceneViewLoading = true;
  try {
    const mod = await import('./sceneview/index.js');
    if (!mod.SCENE_VIEW_ENABLED) {
      sceneViewDisabled = true;
      if (viewModeSegment) viewModeSegment.hidden = true;
      if (sceneViewPanel) sceneViewPanel.hidden = true;
      setViewMode('live');
      return;
    }
    sceneViewCtrl = await mod.createSceneViewController(sceneViewCanvas, {
      onWarning: (msg) => showToast(msg),
    });
    if (sceneViewCtrl) {
      sceneViewCtrl.renderer.setQuality(scenePrefs.quality);
      sceneViewCtrl.renderer.camPreset = scenePrefs.camPreset;
      sceneViewCtrl.renderer.setShowGrid(scenePrefs.showGrid);
      sceneViewCtrl.renderer.setMode(state.viewMode);
    }
  } catch (err) {
    console.warn('[SceneView] Yüklenemedi:', err);
  } finally {
    sceneViewLoading = false;
  }
}

function setViewMode(mode) {
  const prev = state.viewMode;
  const next = ['live', 'hybrid', 'scene'].includes(mode) ? mode : 'live';
  state.viewMode = next;
  scenePrefs.viewMode = next;
  saveScenePrefs();

  if (viewModeSegment) {
    viewModeSegment.querySelectorAll('.seg-btn').forEach((btn) => {
      const active = btn.getAttribute('data-view-mode') === next;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    positionSegmentedSlider(viewModeSegment, viewModeSlider);
  }

  if (sceneViewCanvas) sceneViewCanvas.hidden = next === 'live';
  if (hybridVideoDimmer) {
    hybridVideoDimmer.hidden = next !== 'hybrid';
    hybridVideoDimmer.style.background = `rgba(0, 0, 0, ${(100 - scenePrefs.hybridOpacity) / 100})`;
  }
  if (sceneEstimateBadge) sceneEstimateBadge.hidden = next === 'live';
  if (sceneClickHint) sceneClickHint.hidden = next !== 'scene';

  if (next === 'scene') {
    state.mjpegReady = false;
    state.mjpegImg.removeAttribute('src');
  } else if (prev === 'scene') {
    mjpegWarmupUntilMs = performance.now() + 1500;
    connectLiveWsAndVideo();
  }

  if (next !== 'live') {
    ensureSceneViewLoaded();
  }
  sceneViewCtrl?.renderer?.setMode(next);
}

viewModeSegment?.addEventListener('click', (e) => {
  const btn = /** @type {HTMLElement | null} */ (e.target)?.closest('.seg-btn');
  const m = btn?.getAttribute('data-view-mode');
  if (m) {
    setViewMode(m);
    btn.blur();
  }
});

(() => {
  const opIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-hybrid-opacity'));
  const opVal = document.getElementById('val-hybrid-opacity');
  const hIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-scene-height'));
  const pIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-scene-pitch'));
  const fIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-scene-focal'));
  const kIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-scene-k1'));
  const sIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-scene-sync'));
  const camSel = /** @type {HTMLSelectElement | null} */ (document.getElementById('select-scene-cam-preset'));
  const qSel = /** @type {HTMLSelectElement | null} */ (document.getElementById('select-scene-quality'));
  const gChk = /** @type {HTMLInputElement | null} */ (document.getElementById('chk-scene-grid'));
  const lChk = /** @type {HTMLInputElement | null} */ (document.getElementById('chk-scene-landmarks'));
  const cxIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-crop-x'));
  const cyIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-crop-y'));
  const cwIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-crop-w'));
  const chIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-crop-h'));
  const cgChk = /** @type {HTMLInputElement | null} */ (document.getElementById('chk-crop-guide'));
  const cntEl = document.getElementById('hud-zone-count');

  if (opIn) opIn.value = String(scenePrefs.hybridOpacity);
  if (opVal) opVal.textContent = `${scenePrefs.hybridOpacity}%`;
  if (hIn) hIn.value = String(scenePrefs.camHeightM);
  if (pIn) pIn.value = String(Math.round((scenePrefs.pitchRad * 180) / Math.PI));
  if (fIn) fIn.value = String(scenePrefs.focalPx);
  if (kIn) kIn.value = String(scenePrefs.k1);
  if (sIn) sIn.value = String(scenePrefs.syncOffsetMs);
  if (camSel) camSel.value = scenePrefs.camPreset;
  if (qSel) qSel.value = scenePrefs.quality;
  if (gChk) gChk.checked = Boolean(scenePrefs.showGrid);
  if (lChk) lChk.checked = Boolean(scenePrefs.showLandmarks);
  if (cxIn) cxIn.value = String(scenePrefs.cropRect.x);
  if (cyIn) cyIn.value = String(scenePrefs.cropRect.y);
  if (cwIn) cwIn.value = String(scenePrefs.cropRect.w);
  if (chIn) chIn.value = String(scenePrefs.cropRect.h);
  if (cntEl) cntEl.textContent = String(scenePrefs.hudExclusionZones.length);

  opIn?.addEventListener('input', () => {
    scenePrefs.hybridOpacity = clamp(Number(opIn.value) || 45, 0, 100);
    if (opVal) opVal.textContent = `${scenePrefs.hybridOpacity}%`;
    if (hybridVideoDimmer && state.viewMode === 'hybrid') {
      hybridVideoDimmer.style.background = `rgba(0, 0, 0, ${(100 - scenePrefs.hybridOpacity) / 100})`;
    }
    saveScenePrefs();
  });
  document.querySelectorAll('.scene-h-preset').forEach((btn) => {
    btn.addEventListener('click', () => {
      const v = Number(btn.getAttribute('data-height')) || 3.5;
      scenePrefs.camHeightM = v;
      if (hIn) hIn.value = String(v);
      saveScenePrefs();
      /** @type {HTMLElement} */ (btn).blur();
    });
  });
  hIn?.addEventListener('change', () => { scenePrefs.camHeightM = clamp(Number(hIn.value) || 3.5, 0.5, 60); saveScenePrefs(); });
  pIn?.addEventListener('change', () => { scenePrefs.pitchRad = (clamp(Number(pIn.value) || -19, -75, 20) * Math.PI) / 180; saveScenePrefs(); });
  fIn?.addEventListener('change', () => { scenePrefs.focalPx = clamp(Number(fIn.value) || 816, 240, 2000); saveScenePrefs(); });
  kIn?.addEventListener('change', () => { scenePrefs.k1 = clamp(Number(kIn.value) || 0, -0.5, 0.5); saveScenePrefs(); });
  sIn?.addEventListener('change', () => { scenePrefs.syncOffsetMs = clamp(Number(sIn.value) || 0, -500, 500); saveScenePrefs(); });
  camSel?.addEventListener('change', () => {
    scenePrefs.camPreset = camSel.value || 'medium';
    if (sceneViewCtrl) sceneViewCtrl.renderer.camPreset = scenePrefs.camPreset;
    saveScenePrefs();
    camSel.blur();
  });
  qSel?.addEventListener('change', () => {
    scenePrefs.quality = qSel.value || 'medium';
    sceneViewCtrl?.renderer?.setQuality(scenePrefs.quality);
    saveScenePrefs();
    qSel.blur();
  });
  gChk?.addEventListener('change', () => {
    scenePrefs.showGrid = gChk.checked;
    sceneViewCtrl?.renderer?.setShowGrid(scenePrefs.showGrid);
    saveScenePrefs();
  });
  lChk?.addEventListener('change', () => { scenePrefs.showLandmarks = lChk.checked; saveScenePrefs(); });
  const syncCrop = () => {
    scenePrefs.cropRect = {
      x: clamp(Number(cxIn?.value) || 0, 0, 0.8),
      y: clamp(Number(cyIn?.value) || 0, 0, 0.8),
      w: clamp(Number(cwIn?.value) || 1, 0.2, 1),
      h: clamp(Number(chIn?.value) || 1, 0.2, 1),
    };
    saveScenePrefs();
  };
  [cxIn, cyIn, cwIn, chIn].forEach((el) => el?.addEventListener('change', syncCrop));
  cgChk?.addEventListener('change', () => { cropGuideVisible = cgChk.checked; });
  document.getElementById('btn-draw-hud-zone')?.addEventListener('click', (ev) => {
    drawingHudZone = true;
    cropGuideVisible = true;
    if (cgChk) cgChk.checked = true;
    showToast('Video üzerinde dışlanacak HUD bölgesini sürükleyip çizin');
    /** @type {HTMLElement} */ (ev.currentTarget).blur();
  });
  document.getElementById('btn-clear-hud-zones')?.addEventListener('click', (ev) => {
    scenePrefs.hudExclusionZones = [];
    saveScenePrefs();
    if (cntEl) cntEl.textContent = '0';
    showToast('HUD dışlama bölgeleri temizlendi');
    /** @type {HTMLElement} */ (ev.currentTarget).blur();
  });
  window.__neoScenePerf = () => ({
    viewMode: state.viewMode,
    fpsSmooth: Number(state.fpsSmooth.toFixed(1)),
    sceneDrawCalls: sceneViewCtrl?.renderer?.drawCalls ?? 0,
  });
})();

setViewMode(state.viewMode);
syncConnectionUi();
  },
  onRtt(rttMs) {
    state.liveWsMs = rttMs;
  },
  onEvent(_kind, d) {
    if (d && (d.title || d.instruction)) {
      showToast(`${d.title ? `${d.title}: ` : ''}${d.instruction || ''}`);
    }
  },
  onAck(ack) {
    if (ack && !ack.ok && ack.reason && ack.reason !== 'duplicate_id') {
      if (ack.reason === 'read_only') showToast('Salt okunur sekme: kontrol başka sekmede.');
      else if (ack.reason === 'no_locked_target') showToast('Önce sahneden bir hedef seçin.');
      else if (ack.reason === 'invalid_step') showToast('Önce joystick kalibrasyonu ve hedef seçimini tamamlayın.');
      else if (ack.reason === 'unknown_command') showToast('Bu kontrol sunucu tarafından desteklenmiyor.');
    }
  },
  onTelemetry(snap) {
    if (!snap || typeof snap !== 'object') return;
    state.phoneConnected = typeof snap.status?.phone_ok === 'boolean' ? snap.status.phone_ok : null;
    const gamepad = snap.dualsense;
    state.simGamepad = gamepad?.connected && [gamepad.lx, gamepad.ly, gamepad.rx, gamepad.ry].every(Number.isFinite) ? gamepad : null;
    const locked = snap.link?.simulation_interlock;
    if (typeof locked === 'boolean' && !modeSwitchPending && locked !== (state.operatingMode === 'simulator')) {
      simSettingsDraft = null;
      simSettingsInitial = null;
      state.isTracking = false;
      state.operatingMode = locked ? 'simulator' : 'live_ws';
      opModeSegment.querySelectorAll('.seg-btn').forEach((btn) => {
        const active = btn.dataset.opmode === state.operatingMode;
        btn.classList.toggle('is-active', active);
        btn.setAttribute('aria-pressed', String(active));
      });
      if (locked) {
        state.mjpegReady = false;
        state.mjpegImg.removeAttribute('src');
      } else {
        state.simGamepad = null;
        connectLiveWsAndVideo();
      }
      syncTrackingButtonUi();
      positionSegmentedSlider(opModeSegment, opModeSlider);
    }
    async function ensureSceneViewLoaded() {
  if (sceneViewCtrl || sceneViewLoading || sceneViewDisabled) return;
  sceneViewLoading = true;
  try {
    const mod = await import('./sceneview/index.js');
    if (!mod.SCENE_VIEW_ENABLED) {
      sceneViewDisabled = true;
      if (viewModeSegment) viewModeSegment.hidden = true;
      if (sceneViewPanel) sceneViewPanel.hidden = true;
      setViewMode('live');
      return;
    }
    sceneViewCtrl = await mod.createSceneViewController(sceneViewCanvas, {
      onWarning: (msg) => showToast(msg),
    });
    if (sceneViewCtrl) {
      sceneViewCtrl.renderer.setQuality(scenePrefs.quality);
      sceneViewCtrl.renderer.camPreset = scenePrefs.camPreset;
      sceneViewCtrl.renderer.setShowGrid(scenePrefs.showGrid);
      sceneViewCtrl.renderer.setMode(state.viewMode);
    }
  } catch (err) {
    console.warn('[SceneView] Yüklenemedi:', err);
  } finally {
    sceneViewLoading = false;
  }
}

function setViewMode(mode) {
  const prev = state.viewMode;
  const next = ['live', 'hybrid', 'scene'].includes(mode) ? mode : 'live';
  state.viewMode = next;
  scenePrefs.viewMode = next;
  saveScenePrefs();

  if (viewModeSegment) {
    viewModeSegment.querySelectorAll('.seg-btn').forEach((btn) => {
      const active = btn.getAttribute('data-view-mode') === next;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    positionSegmentedSlider(viewModeSegment, viewModeSlider);
  }

  if (sceneViewCanvas) sceneViewCanvas.hidden = next === 'live';
  if (hybridVideoDimmer) {
    hybridVideoDimmer.hidden = next !== 'hybrid';
    hybridVideoDimmer.style.background = `rgba(0, 0, 0, ${(100 - scenePrefs.hybridOpacity) / 100})`;
  }
  if (sceneEstimateBadge) sceneEstimateBadge.hidden = next === 'live';
  if (sceneClickHint) sceneClickHint.hidden = next !== 'scene';

  if (next === 'scene') {
    state.mjpegReady = false;
    state.mjpegImg.removeAttribute('src');
  } else if (prev === 'scene') {
    mjpegWarmupUntilMs = performance.now() + 1500;
    connectLiveWsAndVideo();
  }

  if (next !== 'live') {
    ensureSceneViewLoaded();
  }
  sceneViewCtrl?.renderer?.setMode(next);
}

viewModeSegment?.addEventListener('click', (e) => {
  const btn = /** @type {HTMLElement | null} */ (e.target)?.closest('.seg-btn');
  const m = btn?.getAttribute('data-view-mode');
  if (m) {
    setViewMode(m);
    btn.blur();
  }
});

(() => {
  const opIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-hybrid-opacity'));
  const opVal = document.getElementById('val-hybrid-opacity');
  const hIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-scene-height'));
  const pIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-scene-pitch'));
  const fIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-scene-focal'));
  const kIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-scene-k1'));
  const sIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-scene-sync'));
  const camSel = /** @type {HTMLSelectElement | null} */ (document.getElementById('select-scene-cam-preset'));
  const qSel = /** @type {HTMLSelectElement | null} */ (document.getElementById('select-scene-quality'));
  const gChk = /** @type {HTMLInputElement | null} */ (document.getElementById('chk-scene-grid'));
  const lChk = /** @type {HTMLInputElement | null} */ (document.getElementById('chk-scene-landmarks'));
  const cxIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-crop-x'));
  const cyIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-crop-y'));
  const cwIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-crop-w'));
  const chIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-crop-h'));
  const cgChk = /** @type {HTMLInputElement | null} */ (document.getElementById('chk-crop-guide'));
  const cntEl = document.getElementById('hud-zone-count');

  if (opIn) opIn.value = String(scenePrefs.hybridOpacity);
  if (opVal) opVal.textContent = `${scenePrefs.hybridOpacity}%`;
  if (hIn) hIn.value = String(scenePrefs.camHeightM);
  if (pIn) pIn.value = String(Math.round((scenePrefs.pitchRad * 180) / Math.PI));
  if (fIn) fIn.value = String(scenePrefs.focalPx);
  if (kIn) kIn.value = String(scenePrefs.k1);
  if (sIn) sIn.value = String(scenePrefs.syncOffsetMs);
  if (camSel) camSel.value = scenePrefs.camPreset;
  if (qSel) qSel.value = scenePrefs.quality;
  if (gChk) gChk.checked = Boolean(scenePrefs.showGrid);
  if (lChk) lChk.checked = Boolean(scenePrefs.showLandmarks);
  if (cxIn) cxIn.value = String(scenePrefs.cropRect.x);
  if (cyIn) cyIn.value = String(scenePrefs.cropRect.y);
  if (cwIn) cwIn.value = String(scenePrefs.cropRect.w);
  if (chIn) chIn.value = String(scenePrefs.cropRect.h);
  if (cntEl) cntEl.textContent = String(scenePrefs.hudExclusionZones.length);

  opIn?.addEventListener('input', () => {
    scenePrefs.hybridOpacity = clamp(Number(opIn.value) || 45, 0, 100);
    if (opVal) opVal.textContent = `${scenePrefs.hybridOpacity}%`;
    if (hybridVideoDimmer && state.viewMode === 'hybrid') {
      hybridVideoDimmer.style.background = `rgba(0, 0, 0, ${(100 - scenePrefs.hybridOpacity) / 100})`;
    }
    saveScenePrefs();
  });
  document.querySelectorAll('.scene-h-preset').forEach((btn) => {
    btn.addEventListener('click', () => {
      const v = Number(btn.getAttribute('data-height')) || 3.5;
      scenePrefs.camHeightM = v;
      if (hIn) hIn.value = String(v);
      saveScenePrefs();
      /** @type {HTMLElement} */ (btn).blur();
    });
  });
  hIn?.addEventListener('change', () => { scenePrefs.camHeightM = clamp(Number(hIn.value) || 3.5, 0.5, 60); saveScenePrefs(); });
  pIn?.addEventListener('change', () => { scenePrefs.pitchRad = (clamp(Number(pIn.value) || -19, -75, 20) * Math.PI) / 180; saveScenePrefs(); });
  fIn?.addEventListener('change', () => { scenePrefs.focalPx = clamp(Number(fIn.value) || 816, 240, 2000); saveScenePrefs(); });
  kIn?.addEventListener('change', () => { scenePrefs.k1 = clamp(Number(kIn.value) || 0, -0.5, 0.5); saveScenePrefs(); });
  sIn?.addEventListener('change', () => { scenePrefs.syncOffsetMs = clamp(Number(sIn.value) || 0, -500, 500); saveScenePrefs(); });
  camSel?.addEventListener('change', () => {
    scenePrefs.camPreset = camSel.value || 'medium';
    if (sceneViewCtrl) sceneViewCtrl.renderer.camPreset = scenePrefs.camPreset;
    saveScenePrefs();
    camSel.blur();
  });
  qSel?.addEventListener('change', () => {
    scenePrefs.quality = qSel.value || 'medium';
    sceneViewCtrl?.renderer?.setQuality(scenePrefs.quality);
    saveScenePrefs();
    qSel.blur();
  });
  gChk?.addEventListener('change', () => {
    scenePrefs.showGrid = gChk.checked;
    sceneViewCtrl?.renderer?.setShowGrid(scenePrefs.showGrid);
    saveScenePrefs();
  });
  lChk?.addEventListener('change', () => { scenePrefs.showLandmarks = lChk.checked; saveScenePrefs(); });
  const syncCrop = () => {
    scenePrefs.cropRect = {
      x: clamp(Number(cxIn?.value) || 0, 0, 0.8),
      y: clamp(Number(cyIn?.value) || 0, 0, 0.8),
      w: clamp(Number(cwIn?.value) || 1, 0.2, 1),
      h: clamp(Number(chIn?.value) || 1, 0.2, 1),
    };
    saveScenePrefs();
  };
  [cxIn, cyIn, cwIn, chIn].forEach((el) => el?.addEventListener('change', syncCrop));
  cgChk?.addEventListener('change', () => { cropGuideVisible = cgChk.checked; });
  document.getElementById('btn-draw-hud-zone')?.addEventListener('click', (ev) => {
    drawingHudZone = true;
    cropGuideVisible = true;
    if (cgChk) cgChk.checked = true;
    showToast('Video üzerinde dışlanacak HUD bölgesini sürükleyip çizin');
    /** @type {HTMLElement} */ (ev.currentTarget).blur();
  });
  document.getElementById('btn-clear-hud-zones')?.addEventListener('click', (ev) => {
    scenePrefs.hudExclusionZones = [];
    saveScenePrefs();
    if (cntEl) cntEl.textContent = '0';
    showToast('HUD dışlama bölgeleri temizlendi');
    /** @type {HTMLElement} */ (ev.currentTarget).blur();
  });
  window.__neoScenePerf = () => ({
    viewMode: state.viewMode,
    fpsSmooth: Number(state.fpsSmooth.toFixed(1)),
    sceneDrawCalls: sceneViewCtrl?.renderer?.drawCalls ?? 0,
  });
})();

setViewMode(state.viewMode);
syncConnectionUi();
    if (state.operatingMode !== 'live_ws') return;
    const fw = snap.frame_w > 0 ? snap.frame_w : VIEWPORT_WIDTH;
    const fh = snap.frame_h > 0 ? snap.frame_h : VIEWPORT_HEIGHT;
    state.liveFrameW = fw;
    state.liveFrameH = fh;

    if (snap.fps !== undefined) state.liveFps = snap.fps;
    if (snap.inference_ms !== undefined) state.liveYoloMs = snap.inference_ms;
    if (snap.frame_age_ms !== undefined) state.liveAgeMs = snap.frame_age_ms;
    if (snap.tracking_active !== undefined && state.operatingMode === 'live_ws') {
      state.isTracking = Boolean(snap.tracking_active);
      syncTrackingButtonUi();
    }
    state.liveEstopLatched = Boolean(snap.estop_latched);

    const rawState = snap.track_state || 'STANDBY';
    state.liveLockedId = snap.locked_target_id ?? null;
    state.liveTrackState =
      rawState === 'STANDBY' && state.liveLockedId === null ? 'IDLE' : rawState;

    const sx = VIEWPORT_WIDTH / fw;
    const sy = VIEWPORT_HEIGHT / fh;
    const dets = Array.isArray(snap.detections) ? snap.detections : [];
    state.liveDetections = dets
      .map((d) => ({
        track_id: d.track_id,
        label: d.label,
        conf: d.conf,
        box: scaleBboxToLogical(d.bbox, fw, fh, { label: d.label, conf: d.conf }),
      }))
      .filter((d) => d.box !== null);

    const lockedEntry = state.liveDetections.find((d) => d.track_id === state.liveLockedId) || null;
    state.liveBbox = lockedEntry ? lockedEntry.box : null;
    state.liveEmaBbox = lockedEntry ? lockedEntry.box : null;
    if (Array.isArray(snap.coasting_point) && snap.coasting_point.length === 2) {
      const cx = snap.coasting_point[0] * sx;
      const cy = snap.coasting_point[1] * sy;
      state.liveKalmanPred = { x: cx - 35, y: cy - 60, w: 70, h: 120 };
    } else {
      state.liveKalmanPred = null;
    }

    const rth = snap.rth || {};
    state.liveRth = rth;
    state.liveRthCandidate = scaleBboxToLogical(rth.candidate_bbox, fw, fh, { reason: rth.selection_reason || '', confirmed: Boolean(rth.pilot_confirmed) });
    state.livePilotCandidateBbox = rth.pilot_capture_mode
      ? scaleBboxToLogical(rth.pilot_candidate_bbox, fw, fh)
      : null;
    syncRthUi(rth);

    if (snap.flight_mode && MODE_TO_UI[snap.flight_mode]) {
      setFlightModeUi(MODE_TO_UI[snap.flight_mode], false);
    }
    if (snap.flight_profile && PROFILE_TO_UI[snap.flight_profile]) {
      if (!state.sliderDragging && performance.now() >= state.sliderLockUntil) {
        setProfileUi(PROFILE_TO_UI[snap.flight_profile], false);
      }
    }

    const canSyncSliders = !state.sliderDragging && performance.now() >= state.sliderLockUntil;
    if (canSyncSliders) {
      if (snap.follow_distance !== undefined) {
        const mult = 1.0 + Number(snap.follow_distance) / 100.0;
        state.followDistanceMultiplier = mult;
        followDistSlider.value = mult.toFixed(2);
        valFollowDist.textContent =
          Math.abs(mult - 1.0) < 0.01 ? 'Sabit (1.00x)' : `${mult.toFixed(2)}x`;
      }
      if (snap.max_speed !== undefined) {
        state.maxSpeedPct = Number(snap.max_speed);
        maxSpeedSlider.value = String(state.maxSpeedPct);
        valMaxSpeed.textContent = `%${state.maxSpeedPct}`;
      }
      if (snap.orbit) {
        state.orbitDirection = snap.orbit.direction === -1 ? -1 : 1;
        state.orbitSpeedPct = Math.round(Number(snap.orbit.speed_pct || 0.2) * 100);
        confirmedOrbit = { direction: state.orbitDirection, speed: state.orbitSpeedPct };
        if (Number.isFinite(snap.orbit.min_pct)) orbitSpeedSlider.min = String(Math.round(snap.orbit.min_pct * 100));
        if (Number.isFinite(snap.orbit.max_pct)) orbitSpeedSlider.max = String(Math.round(snap.orbit.max_pct * 100));
        orbitSpeedSlider.value = String(state.orbitSpeedPct);
        valOrbitSpeed.textContent = `%${state.orbitSpeedPct}`;
        circleParamsBox.querySelectorAll('.mini-seg-btn').forEach((b) => {
          const active = Number(b.dataset.orbit) === state.orbitDirection;
          b.classList.toggle('is-active', active);
          b.setAttribute('aria-pressed', String(active));
        });
      }
    }

    if (snap.joystick && !state.calibrationPickMode) {
      const jl = snap.joystick.left;
      const jr = snap.joystick.right;
      if (jl && Array.isArray(jl.center)) {
        state.calibration.left = {
          centerX: Math.round(jl.center[0] * sx),
          centerY: Math.round(jl.center[1] * sy),
          radius: Math.round((jl.radius_px || 120) * sy),
        };
        valLeftRadius.textContent = String(state.calibration.left.radius);
      }
      if (jr && Array.isArray(jr.center)) {
        state.calibration.right = {
          centerX: Math.round(jr.center[0] * sx),
          centerY: Math.round(jr.center[1] * sy),
          radius: Math.round((jr.radius_px || 120) * sy),
        };
        valRightRadius.textContent = String(state.calibration.right.radius);
      }
    }

    if (snap.blackbox && snap.blackbox.bookmark_count !== undefined) {
      state.bookmarkCount = Number(snap.blackbox.bookmark_count);
      valBookmarkCount.textContent = `${state.bookmarkCount} işaret`;
    }

    const pd = snap.pd || {};
    state.liveErrX = pd.err_x ?? 0;
    state.liveErrDist = pd.norm_area_err ?? 0;
    state.liveCmdJerk = pd.cmd_jerk ?? 0;

    const adb = snap.adb || {};
    const lCenter = snap.joystick?.left?.center;
    const rCenter = snap.joystick?.right?.center;
    const ldx =
      Array.isArray(adb.left_xy) && Array.isArray(lCenter)
        ? Math.round((adb.left_xy[0] - lCenter[0]) * sx)
        : 0;
    const ldy =
      Array.isArray(adb.left_xy) && Array.isArray(lCenter)
        ? Math.round((adb.left_xy[1] - lCenter[1]) * sy)
        : 0;
    const rdx =
      Array.isArray(adb.right_xy) && Array.isArray(rCenter)
        ? Math.round((adb.right_xy[0] - rCenter[0]) * sx)
        : 0;
    const rdy =
      Array.isArray(adb.right_xy) && Array.isArray(rCenter)
        ? Math.round((adb.right_xy[1] - rCenter[1]) * sy)
        : 0;

    state.liveLeftStick = {
      x: clamp(ldx / Math.max(1, state.calibration.left.radius), -1, 1),
      y: clamp(-ldy / Math.max(1, state.calibration.left.radius), -1, 1),
      dx: ldx,
      dy: ldy,
    };
    state.liveRightStick = {
      x: clamp(rdx / Math.max(1, state.calibration.right.radius), -1, 1),
      y: clamp(-rdy / Math.max(1, state.calibration.right.radius), -1, 1),
      dx: rdx,
      dy: rdy,
    };

    if (state.operatingMode === 'live_ws' && (state.isTracking || state.blackboxManualRecording || state.liveRth?.active)) {
      blackbox.push({
        timestamp_ms: Date.now(),
        dt_ms: snap.fps ? 1000 / Math.max(1, snap.fps) : 16.6,
        flight_mode: state.flightMode,
        track_state: state.liveTrackState,
        err_x: state.liveErrX,
        err_dist: state.liveErrDist,
        post_slew_yaw: state.liveLeftStick.x,
        post_slew_pitch: state.liveRightStick.y,
        post_slew_roll: state.liveRightStick.x,
        post_slew_throttle: state.liveLeftStick.y,
        cmd_jerk: state.liveCmdJerk,
        adb_left_x: ldx,
        adb_left_y: ldy,
        adb_right_x: rdx,
        adb_right_y: rdy,
        bookmark: false,
        environment: 'live_ws',
        profile: state.profile || 'CINEMATIC',
        scenario: 'live',
        wind_mode: 'real',
        detector: 'YOLOv8',
      });
    }
  },
  onUnexpectedDrop() {
    if (state.isTracking) {
      state.isTracking = false;
      wsDropBanner.hidden = false;
    }
    state.liveLeftStick = { x: 0, y: 0, dx: 0, dy: 0 };
    state.liveRightStick = { x: 0, y: 0, dx: 0, dy: 0 };
    syncTrackingButtonUi();
  },
  onRemoteShutdown(_reason) {
    state.isTracking = false;
    state.liveLeftStick = { x: 0, y: 0, dx: 0, dy: 0 };
    state.liveRightStick = { x: 0, y: 0, dx: 0, dy: 0 };
    syncTrackingButtonUi();
    const ov = document.getElementById('shutdown-overlay');
    if (ov) ov.hidden = false;
    try {
      window.close();
    } catch {}
  },
});

function sendWs(cmd, payload = {}, cb = null) {
  if (state.operatingMode === 'simulator' || (modeSwitchPending && cmd !== 'stop_control')) {
    if (cb) cb({ ok: false, reason: 'simulator', d: {} });
    return false;
  }
  return wsClient.sendCommand(cmd, payload, cb);
}

// ============================================================================
// UI Helpers & Sliding-Pill Segmented Controls
// ============================================================================

function positionSegmentedSlider(container, sliderEl) {
  if (!container || !sliderEl) return;
  const activeBtn = container.querySelector('.seg-btn.is-active');
  if (!activeBtn) return;
  const x = activeBtn.offsetLeft - 3;
  const w = activeBtn.offsetWidth;
  sliderEl.style.width = `${w}px`;
  sliderEl.style.transform = `translateX(${x}px)`;
}

function updateAllSegmentedSliders() {
  positionSegmentedSlider(flightModeSegment, flightModeSlider);
  if (inspectorFlightModeSegment && inspectorFlightModeSlider) {
    positionSegmentedSlider(inspectorFlightModeSegment, inspectorFlightModeSlider);
  }
  positionSegmentedSlider(opModeSegment, opModeSlider);
  positionSegmentedSlider(profileSegment, profileSlider);
  if (viewModeSegment && viewModeSlider && !viewModeSegment.hidden) {
    positionSegmentedSlider(viewModeSegment, viewModeSlider);
  }
  if (!blackboxModal.hidden) {
    positionSegmentedSlider(reportTabSegment, reportTabSlider);
  }
}

function showToast(msg) {
  statusToastText.textContent = msg;
  statusToast.hidden = false;
  if (toastTimer !== null) window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    statusToast.hidden = true;
  }, 2600);
}

function syncConnectionUi() {
  const isSim = state.operatingMode === 'simulator';
  document.body.dataset.operatingMode = state.operatingMode;

  wsConfigCard.hidden = isSim;
  simQuickDock.hidden = !isSim;
  inspectorSubtitle.textContent = isSim
    ? 'Simülatör · 60 Hz Kontrol'
    : 'Canlı uçuş · Telemetri';

  if (isSim) {
    connPill.dataset.status = 'sim';
    connLabel.textContent = 'Simülasyon';
  } else {
    connPill.dataset.status = state.wsStatus;
    if (state.wsStatus === 'connected') {
      connLabel.textContent = 'Sunucu: Bağlı';
      wsDropBanner.hidden = true;
      btnWsConnect.textContent = 'Kes';
      btnWsConnect.classList.add('is-danger');
    } else if (state.wsStatus === 'connecting' || state.wsStatus === 'reconnecting') {
      connLabel.textContent = state.wsStatus === 'reconnecting' ? 'Sunucu: Yeniden bağlanıyor' : 'Sunucu: Bağlanıyor';
      btnWsConnect.textContent = 'İptal Et';
      btnWsConnect.classList.add('is-danger');
    } else {
      connLabel.textContent = 'Sunucu: Bağlı değil';
      btnWsConnect.textContent = 'Bağlan';
      btnWsConnect.classList.remove('is-danger');
    }
  }
  phonePill.hidden = isSim;
  phoneLabel.textContent = state.phoneConnected === null ? 'Telefon: Bilinmiyor' : state.phoneConnected ? 'Telefon: Bağlı' : 'Telefon: Bağlı değil';
  phonePill.dataset.status = state.phoneConnected === true ? 'connected' : 'disconnected';
}

function syncTrackingButtonUi() {
  if (state.isTracking) {
    btnToggleTracking.textContent = 'Takibi Durdur';
    btnToggleTracking.classList.add('is-tracking');
  } else {
    btnToggleTracking.textContent = 'Takibi Başlat';
    btnToggleTracking.classList.remove('is-tracking');
  }
}

function syncRthUi(rth) {
  const btnRthToggle = document.getElementById('btn-rth-toggle');
  const btnPilotCap = document.getElementById('btn-pilot-capture');
  const btnPilotSave = document.getElementById('btn-pilot-save');
  const btnPilotReset = document.getElementById('btn-pilot-reset');
  const btnRthStart = document.getElementById('btn-rth-start');
  const lockBadge = document.getElementById('pilot-lock-badge');
  const liveLine = document.getElementById('rth-live-line');
  if (!btnRthToggle) return;

  const enabled = Boolean(rth.enabled);
  const active = Boolean(rth.active);
  const ready = Boolean(rth.ready);
  const cap = Boolean(rth.pilot_capture_mode);
  const locked = Boolean(rth.pilot_locked);

  btnRthToggle.textContent = `Hibrit RTH Aktif: ${enabled ? 'AÇIK' : 'KAPALI'}`;
  btnRthToggle.classList.toggle('is-active', enabled);
  btnPilotCap.classList.toggle('is-picking', cap);
  btnPilotReset.disabled = !locked;
  lockBadge.textContent = locked ? 'HOME LOCKED' : active ? (rth.state || 'RTH') : 'HAZIR DEĞİL';
  btnRthStart.disabled = !active && !ready;
  btnRthStart.textContent = active ? 'RTH İptal Et (R)' : 'RTH Başlat (R)';
  btnRthStart.classList.toggle('is-tracking', active);

  if (active) {
    const corr = rth.matched_corr > 0 ? ` · Eşleşme %${Math.round(rth.matched_corr * 100)}` : '';
    const step = rth.state === 'STEP_SCAN' ? ` (${rth.scan_step}/${rth.total_steps})` : '';
    liveLine.textContent = `Durum: ${rth.state || 'ACTIVE'}${step}${corr}`;
  } else if (locked) {
    const colors = Array.isArray(rth.pilot_colors)
      ? rth.pilot_colors.map(([n, p]) => `${n} %${Math.round(p)}`).join(' · ')
      : '';
    liveLine.textContent = colors || 'Pilot profili belleğe kaydedildi';
  } else if (rth.stop_reason) {
    liveLine.textContent = `Son RTH: ${rth.stop_reason}`;
  } else {
    liveLine.textContent = 'Pilot profili kaydedilmedi';
  }
}

function setFlightModeUi(mode, emitCommand = true) {
  state.flightMode = mode;
  [flightModeSegment, inspectorFlightModeSegment].forEach((seg) => {
    if (!seg) return;
    seg.querySelectorAll('.seg-btn').forEach((btn) => {
      const active = btn.dataset.mode === mode;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    });
  });
  positionSegmentedSlider(flightModeSegment, flightModeSlider);
  if (inspectorFlightModeSegment && inspectorFlightModeSlider) {
    positionSegmentedSlider(inspectorFlightModeSegment, inspectorFlightModeSlider);
  }
  circleParamsBox.hidden = mode !== 'Circle';
  if (emitCommand && state.operatingMode === 'simulator') {
    state.isTracking = false;
    state.preApproachActive = false;
    state.simRthActive = false;
  state.simYoloLockedId = null;
    state.simState.simRthState = 'INACTIVE';
    state.simState.manualStickOverride = null;
    syncTrackingButtonUi();
  }
  if (emitCommand && state.operatingMode === 'live_ws') {
    sendWs('set_flight_mode', { mode: UI_TO_MODE[mode] || 'FOLLOW' });
  }
}

function setProfileUi(profileName, emitCommand = true) {
  state.profile = profileName;
  const preset = PROFILE_PRESETS[profileName] || PROFILE_PRESETS.Dengeli;
  if (emitCommand || state.operatingMode === 'simulator') {
    state.maxSpeedPct = preset.maxSpeedPct;
    maxSpeedSlider.value = String(preset.maxSpeedPct);
    valMaxSpeed.textContent = `%${preset.maxSpeedPct}`;
  }
  profileDescription.textContent = preset.description;

  profileSegment.querySelectorAll('.seg-btn').forEach((btn) => {
    const active = btn.dataset.profile === profileName;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-pressed', String(active));
  });
  positionSegmentedSlider(profileSegment, profileSlider);
  if (emitCommand && state.operatingMode === 'live_ws') {
    state.sliderLockUntil = 0;
    sendWs('set_flight_profile', { profile: UI_TO_PROFILE[profileName] || 'BALANCED' });
  }
}

function setInspectorOpen(open) {
  state.inspectorOpen = open;
  document.body.classList.toggle('is-inspector-open', open);
  inspectorDrawer.classList.toggle('is-collapsed', !open);
  btnToggleInspector.classList.toggle('is-active', open);
  btnToggleInspector.setAttribute('aria-expanded', String(open));
  btnReopenInspector.hidden = open;
}

function setCalibrationPickMode(side) {
  state.calibrationPickMode = state.calibrationPickMode === side ? null : side;
  const active = state.calibrationPickMode !== null;
  hudStage.classList.toggle('is-picking-center', active);
  calibrationPickBanner.hidden = !active;
  btnPickLeft.classList.toggle('is-picking', state.calibrationPickMode === 'left');
  btnPickRight.classList.toggle('is-picking', state.calibrationPickMode === 'right');

  if (state.calibrationPickMode === 'left') {
    calibrationPickText.textContent = 'Sol Joystick (Yaw / Gaz) merkezi için kamera sahnesine tıklayın.';
  } else if (state.calibrationPickMode === 'right') {
    calibrationPickText.textContent = 'Sağ Joystick (Roll / Pitch) merkezi için kamera sahnesine tıklayın.';
  }
}

// ============================================================================
// Actions & Emergency Stop
// ============================================================================

function handleEmergencyStop() {
  state.isTracking = false;
  state.preApproachActive = false;
  Object.keys(state.keys).forEach((k) => {
    state.keys[k] = false;
  });
  state.simState.manualStickOverride = null;
  setCalibrationPickMode(null);
  syncTrackingButtonUi();

  if (state.operatingMode === 'simulator') {
    state.simRthActive = false;
  state.simYoloLockedId = null;
    state.simState = triggerEmergencyStop(state.simState, Date.now());
  } else {
    state.liveLeftStick = { x: 0, y: 0, dx: 0, dy: 0 };
    state.liveRightStick = { x: 0, y: 0, dx: 0, dy: 0 };
    sendWs('emergency_stop');
  }

  blackbox.addBookmarkToLatest('ACİL DURDURMA / HOVER');
  state.bookmarkCount++;
  valBookmarkCount.textContent = `${state.bookmarkCount} işaret`;
  showToast('ACİL DURDURMA — Tüm eksenler sıfırlandı (HOVER)');
}

function handleBookmark() {
  if (!state.isTracking && !state.blackboxManualRecording && !state.simRthActive && !state.liveRth?.active) {
    state.blackboxManualRecording = true;
    const isSim = state.operatingMode === 'simulator';
    blackbox.push({
      timestamp_ms: Date.now(),
      dt_ms: 16.6,
      flight_mode: state.flightMode,
      track_state: isSim ? state.simState.trackState : state.liveTrackState,
      err_x: isSim ? state.simState.errX : state.liveErrX,
      err_dist: isSim ? state.simState.errDist : state.liveErrDist,
      post_slew_yaw: isSim ? state.simState.yaw : state.liveLeftStick.x,
      post_slew_pitch: isSim ? state.simState.pitch : state.liveRightStick.y,
      post_slew_roll: isSim ? state.simState.roll : state.liveRightStick.x,
      post_slew_throttle: isSim ? state.simState.throttle : state.liveLeftStick.y,
      cmd_jerk: isSim ? state.simState.cmdJerk : state.liveCmdJerk,
      adb_left_x: isSim ? 0 : state.liveLeftStick.dx,
      adb_left_y: isSim ? 0 : state.liveLeftStick.dy,
      adb_right_x: isSim ? 0 : state.liveRightStick.dx,
      adb_right_y: isSim ? 0 : state.liveRightStick.dy,
      bookmark: true,
      bookmark_note: 'Kullanıcı İşareti (Manuel Kayıt Başlatıldı)',
      environment: isSim ? 'simulator' : 'live_ws',
      profile: state.profile || 'CINEMATIC',
      scenario: isSim ? (state.simScenario || 'default') : 'live',
      wind_mode: isSim ? (state.simWindMode || 'off') : 'real',
      detector: isSim ? (state.simState.activeDetector || 'YOLO bekleniyor') : 'YOLOv8',
    });
    state.bookmarkCount++;
    valBookmarkCount.textContent = `${state.bookmarkCount} işaret`;
    if (state.operatingMode === 'live_ws') sendWs('blackbox_bookmark', {});
    showToast('Kara kutu manuel kaydı başlatıldı ve işaret eklendi');
    return;
  }
  const added = blackbox.addBookmarkToLatest('Kullanıcı İşareti');
  if (added) {
    state.bookmarkCount++;
    valBookmarkCount.textContent = `${state.bookmarkCount} işaret`;
  }
  if (state.operatingMode === 'live_ws') {
    sendWs('blackbox_bookmark', {});
  }
  showToast('Kara kutu işareti kaydedildi');
}

async function handleResetAll() {
  if (state.operatingMode === 'live_ws') {
    try {
      await fetch('/api/shutdown', { method: 'POST' });
    } catch {}
    showToast('Sistem kapatma isteği gönderildi');
    return;
  }
  state.isTracking = false;
  state.preApproachActive = false;
  state.autoWalk = false;
  setCalibrationPickMode(null);
  syncTrackingButtonUi();
  setFlightModeUi('Follow', false);
  setProfileUi('Dengeli', false);

  state.followDistanceMultiplier = 1.0;
  followDistSlider.value = '1.0';
  valFollowDist.textContent = 'Sabit (1.00x)';

  state.orbitDirection = 1;
  state.orbitSpeedPct = 20;
  orbitSpeedSlider.value = '20';
  valOrbitSpeed.textContent = '%20';

  state.calibration = {
    left: { ...DEFAULT_CALIBRATION.left },
    right: { ...DEFAULT_CALIBRATION.right },
  };
  valLeftRadius.textContent = String(state.calibration.left.radius);
  valRightRadius.textContent = String(state.calibration.right.radius);

  state.simState = createInitialSimState();
  btnAutoWalk.setAttribute('aria-pressed', 'false');
  labelAutoWalk.textContent = 'Otomatik Yürüyüş: Kapalı';

  blackbox.clear();
  state.bookmarkCount = 0;
  valBookmarkCount.textContent = '0 işaret';
  showToast('Simülatör ve kara kutu sıfırlandı');
}

// ============================================================================
// Event Listeners (Focus-Trap & Flight Key Protection)
// ============================================================================

// Blur HUD/Inspector buttons after click so Space/Enter/Arrows never accidentally re-fire them
document.addEventListener('click', (e) => {
  const target = /** @type {HTMLElement | null} */ (e.target);
  const btn = target?.closest('button');
  if (btn && !btn.closest('.modal-sheet')) {
    btn.blur();
  }
});

// Top Floating Bar & Inspector Flight Mode Controls
[flightModeSegment, inspectorFlightModeSegment].forEach((seg) => {
  if (!seg) return;
  seg.addEventListener('click', (e) => {
    const btn = /** @type {HTMLButtonElement | null} */ (e.target.closest('.seg-btn'));
    if (!btn || !btn.dataset.mode) return;
    setFlightModeUi(btn.dataset.mode, true);
  });
});

btnEmergencyStop.addEventListener('click', handleEmergencyStop);
btnToggleInspector.addEventListener('click', () => setInspectorOpen(!state.inspectorOpen));
btnCollapseInspector.addEventListener('click', () => setInspectorOpen(false));
btnReopenInspector.addEventListener('click', () => setInspectorOpen(true));

// Operating Mode Switcher
let modeSwitchPending = false;
opModeSegment.addEventListener('click', async (e) => {
  const btn = /** @type {HTMLButtonElement | null} */ (e.target.closest('.seg-btn'));
  if (!btn || !btn.dataset.opmode) return;
  const nextMode = btn.dataset.opmode;
  if (nextMode === state.operatingMode || modeSwitchPending) return;
  modeSwitchPending = true;
  if (nextMode === 'simulator' && !(await ensureSimulator3D())) { modeSwitchPending = false; return; }
  if (state.wsStatus !== 'connected') {
    showToast('Mod değiştirmek için sunucu bağlantısı gerekli.');
    modeSwitchPending = false;
    return;
  }
  {
    modeSwitchPending = true;
    const switched = await new Promise((resolve) => {
      let done = false;
      const finish = (ack) => { if (!done) { done = true; clearTimeout(timer); resolve(Boolean(ack?.ok)); } };
      const timer = window.setTimeout(() => finish(null), 2000);
      wsClient.sendCommand('set_simulation_interlock', { enabled: nextMode === 'simulator' }, finish);
    });
    modeSwitchPending = false;
    if (!switched || state.wsStatus !== 'connected') {
      showToast('Mod değiştirilemedi. Kumanda çubuklarını ortalayın ve bağlantıyı kontrol edin.');
      return;
    }
  }

  simSettingsDraft = null;
  simSettingsInitial = null;
  state.isTracking = false;
  state.preApproachActive = false;
  setCalibrationPickMode(null);
  syncTrackingButtonUi();

  opModeSegment.querySelectorAll('.seg-btn').forEach((b) => {
    const active = b.dataset.opmode === nextMode;
    b.classList.toggle('is-active', active);
    b.setAttribute('aria-pressed', String(active));
  });
  positionSegmentedSlider(opModeSegment, opModeSlider);

  if (nextMode === 'simulator') {
    state.mjpegReady = false;
    state.mjpegImg.removeAttribute('src');
    state.operatingMode = 'simulator';
  } else {
    state.operatingMode = 'live_ws';
    wsDropBanner.hidden = true;
    connectLiveWsAndVideo();
  }
  async function ensureSceneViewLoaded() {
  if (sceneViewCtrl || sceneViewLoading || sceneViewDisabled) return;
  sceneViewLoading = true;
  try {
    const mod = await import('./sceneview/index.js');
    if (!mod.SCENE_VIEW_ENABLED) {
      sceneViewDisabled = true;
      if (viewModeSegment) viewModeSegment.hidden = true;
      if (sceneViewPanel) sceneViewPanel.hidden = true;
      setViewMode('live');
      return;
    }
    sceneViewCtrl = await mod.createSceneViewController(sceneViewCanvas, {
      onWarning: (msg) => showToast(msg),
    });
    if (sceneViewCtrl) {
      sceneViewCtrl.renderer.setQuality(scenePrefs.quality);
      sceneViewCtrl.renderer.camPreset = scenePrefs.camPreset;
      sceneViewCtrl.renderer.setShowGrid(scenePrefs.showGrid);
      sceneViewCtrl.renderer.setMode(state.viewMode);
    }
  } catch (err) {
    console.warn('[SceneView] Yüklenemedi:', err);
  } finally {
    sceneViewLoading = false;
  }
}

function setViewMode(mode) {
  const prev = state.viewMode;
  const next = ['live', 'hybrid', 'scene'].includes(mode) ? mode : 'live';
  state.viewMode = next;
  scenePrefs.viewMode = next;
  saveScenePrefs();

  if (viewModeSegment) {
    viewModeSegment.querySelectorAll('.seg-btn').forEach((btn) => {
      const active = btn.getAttribute('data-view-mode') === next;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    positionSegmentedSlider(viewModeSegment, viewModeSlider);
  }

  if (sceneViewCanvas) sceneViewCanvas.hidden = next === 'live';
  if (hybridVideoDimmer) {
    hybridVideoDimmer.hidden = next !== 'hybrid';
    hybridVideoDimmer.style.background = `rgba(0, 0, 0, ${(100 - scenePrefs.hybridOpacity) / 100})`;
  }
  if (sceneEstimateBadge) sceneEstimateBadge.hidden = next === 'live';
  if (sceneClickHint) sceneClickHint.hidden = next !== 'scene';

  if (next === 'scene') {
    state.mjpegReady = false;
    state.mjpegImg.removeAttribute('src');
  } else if (prev === 'scene') {
    mjpegWarmupUntilMs = performance.now() + 1500;
    connectLiveWsAndVideo();
  }

  if (next !== 'live') {
    ensureSceneViewLoaded();
  }
  sceneViewCtrl?.renderer?.setMode(next);
}

viewModeSegment?.addEventListener('click', (e) => {
  const btn = /** @type {HTMLElement | null} */ (e.target)?.closest('.seg-btn');
  const m = btn?.getAttribute('data-view-mode');
  if (m) {
    setViewMode(m);
    btn.blur();
  }
});

(() => {
  const opIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-hybrid-opacity'));
  const opVal = document.getElementById('val-hybrid-opacity');
  const hIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-scene-height'));
  const pIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-scene-pitch'));
  const fIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-scene-focal'));
  const kIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-scene-k1'));
  const sIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-scene-sync'));
  const camSel = /** @type {HTMLSelectElement | null} */ (document.getElementById('select-scene-cam-preset'));
  const qSel = /** @type {HTMLSelectElement | null} */ (document.getElementById('select-scene-quality'));
  const gChk = /** @type {HTMLInputElement | null} */ (document.getElementById('chk-scene-grid'));
  const lChk = /** @type {HTMLInputElement | null} */ (document.getElementById('chk-scene-landmarks'));
  const cxIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-crop-x'));
  const cyIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-crop-y'));
  const cwIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-crop-w'));
  const chIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-crop-h'));
  const cgChk = /** @type {HTMLInputElement | null} */ (document.getElementById('chk-crop-guide'));
  const cntEl = document.getElementById('hud-zone-count');

  if (opIn) opIn.value = String(scenePrefs.hybridOpacity);
  if (opVal) opVal.textContent = `${scenePrefs.hybridOpacity}%`;
  if (hIn) hIn.value = String(scenePrefs.camHeightM);
  if (pIn) pIn.value = String(Math.round((scenePrefs.pitchRad * 180) / Math.PI));
  if (fIn) fIn.value = String(scenePrefs.focalPx);
  if (kIn) kIn.value = String(scenePrefs.k1);
  if (sIn) sIn.value = String(scenePrefs.syncOffsetMs);
  if (camSel) camSel.value = scenePrefs.camPreset;
  if (qSel) qSel.value = scenePrefs.quality;
  if (gChk) gChk.checked = Boolean(scenePrefs.showGrid);
  if (lChk) lChk.checked = Boolean(scenePrefs.showLandmarks);
  if (cxIn) cxIn.value = String(scenePrefs.cropRect.x);
  if (cyIn) cyIn.value = String(scenePrefs.cropRect.y);
  if (cwIn) cwIn.value = String(scenePrefs.cropRect.w);
  if (chIn) chIn.value = String(scenePrefs.cropRect.h);
  if (cntEl) cntEl.textContent = String(scenePrefs.hudExclusionZones.length);

  opIn?.addEventListener('input', () => {
    scenePrefs.hybridOpacity = clamp(Number(opIn.value) || 45, 0, 100);
    if (opVal) opVal.textContent = `${scenePrefs.hybridOpacity}%`;
    if (hybridVideoDimmer && state.viewMode === 'hybrid') {
      hybridVideoDimmer.style.background = `rgba(0, 0, 0, ${(100 - scenePrefs.hybridOpacity) / 100})`;
    }
    saveScenePrefs();
  });
  document.querySelectorAll('.scene-h-preset').forEach((btn) => {
    btn.addEventListener('click', () => {
      const v = Number(btn.getAttribute('data-height')) || 3.5;
      scenePrefs.camHeightM = v;
      if (hIn) hIn.value = String(v);
      saveScenePrefs();
      /** @type {HTMLElement} */ (btn).blur();
    });
  });
  hIn?.addEventListener('change', () => { scenePrefs.camHeightM = clamp(Number(hIn.value) || 3.5, 0.5, 60); saveScenePrefs(); });
  pIn?.addEventListener('change', () => { scenePrefs.pitchRad = (clamp(Number(pIn.value) || -19, -75, 20) * Math.PI) / 180; saveScenePrefs(); });
  fIn?.addEventListener('change', () => { scenePrefs.focalPx = clamp(Number(fIn.value) || 816, 240, 2000); saveScenePrefs(); });
  kIn?.addEventListener('change', () => { scenePrefs.k1 = clamp(Number(kIn.value) || 0, -0.5, 0.5); saveScenePrefs(); });
  sIn?.addEventListener('change', () => { scenePrefs.syncOffsetMs = clamp(Number(sIn.value) || 0, -500, 500); saveScenePrefs(); });
  camSel?.addEventListener('change', () => {
    scenePrefs.camPreset = camSel.value || 'medium';
    if (sceneViewCtrl) sceneViewCtrl.renderer.camPreset = scenePrefs.camPreset;
    saveScenePrefs();
    camSel.blur();
  });
  qSel?.addEventListener('change', () => {
    scenePrefs.quality = qSel.value || 'medium';
    sceneViewCtrl?.renderer?.setQuality(scenePrefs.quality);
    saveScenePrefs();
    qSel.blur();
  });
  gChk?.addEventListener('change', () => {
    scenePrefs.showGrid = gChk.checked;
    sceneViewCtrl?.renderer?.setShowGrid(scenePrefs.showGrid);
    saveScenePrefs();
  });
  lChk?.addEventListener('change', () => { scenePrefs.showLandmarks = lChk.checked; saveScenePrefs(); });
  const syncCrop = () => {
    scenePrefs.cropRect = {
      x: clamp(Number(cxIn?.value) || 0, 0, 0.8),
      y: clamp(Number(cyIn?.value) || 0, 0, 0.8),
      w: clamp(Number(cwIn?.value) || 1, 0.2, 1),
      h: clamp(Number(chIn?.value) || 1, 0.2, 1),
    };
    saveScenePrefs();
  };
  [cxIn, cyIn, cwIn, chIn].forEach((el) => el?.addEventListener('change', syncCrop));
  cgChk?.addEventListener('change', () => { cropGuideVisible = cgChk.checked; });
  document.getElementById('btn-draw-hud-zone')?.addEventListener('click', (ev) => {
    drawingHudZone = true;
    cropGuideVisible = true;
    if (cgChk) cgChk.checked = true;
    showToast('Video üzerinde dışlanacak HUD bölgesini sürükleyip çizin');
    /** @type {HTMLElement} */ (ev.currentTarget).blur();
  });
  document.getElementById('btn-clear-hud-zones')?.addEventListener('click', (ev) => {
    scenePrefs.hudExclusionZones = [];
    saveScenePrefs();
    if (cntEl) cntEl.textContent = '0';
    showToast('HUD dışlama bölgeleri temizlendi');
    /** @type {HTMLElement} */ (ev.currentTarget).blur();
  });
  window.__neoScenePerf = () => ({
    viewMode: state.viewMode,
    fpsSmooth: Number(state.fpsSmooth.toFixed(1)),
    sceneDrawCalls: sceneViewCtrl?.renderer?.drawCalls ?? 0,
  });
})();

setViewMode(state.viewMode);
syncConnectionUi();
  if (settingsPanel.open) loadSettingsSchema();
});

function connectLiveWsAndVideo() {
  if (state.viewMode === 'scene') {
    state.mjpegReady = false;
    state.mjpegImg.removeAttribute('src');
    return;
  }
  const mjpegUrl = '/video';
  if (mjpegUrl) {
    state.mjpegReady = false;
    state.mjpegImg.onload = () => {
      state.mjpegReady = true;
    };
    state.mjpegImg.onerror = () => {
      state.mjpegReady = false;
    };
    state.mjpegImg.src = mjpegUrl;
  } else {
    state.mjpegReady = false;
    state.mjpegImg.removeAttribute('src');
  }
  if (
    state.wsStatus !== 'connected' &&
    state.wsStatus !== 'connecting' &&
    state.wsStatus !== 'reconnecting'
  ) {
    wsClient.connect('/ws');
  }
}

// WebSocket Connect / Disconnect + MJPEG Setup
btnWsConnect.addEventListener('click', () => {
  if (
    state.wsStatus === 'connected' ||
    state.wsStatus === 'connecting' ||
    state.wsStatus === 'reconnecting'
  ) {
    wsClient.disconnect(true);
    state.mjpegReady = false;
    state.mjpegImg.removeAttribute('src');
    return;
  }
  connectLiveWsAndVideo();
});

function toggleSimulatorTracking() {
  if (state.flightMode === 'Manual') {
    state.isTracking = false;
    state.preApproachActive = false;
    syncTrackingButtonUi();
    showToast('Manuel modda otonom takip başlatılamaz (Follow veya Circle seçin)');
    return;
  }
  const next = !state.isTracking;
  if (next && (!state.simYoloActive || !state.simState.emaBbox || state.simState.trackState !== 'LOCKED')) { showToast('Önce YOLO ile görülen bir hedef seçin.'); return; }
  state.isTracking = next;
  state.preApproachActive = false;
  if (!next) {
    state.simRthActive = false;
  state.simYoloLockedId = null;
    state.simState.simRthState = 'INACTIVE';
    state.simState.manualStickOverride = null;
  }
  syncTrackingButtonUi();
  if (next && state.simState.trackState === 'IDLE') {
    state.simState.trackState = 'LOCKED';
    state.simState.emaBbox = state.simState.rawBbox ? { ...state.simState.rawBbox } : null;
  }
}

// Primary Start/Stop Tracking
btnToggleTracking.addEventListener('click', () => {
  if (state.operatingMode === 'live_ws') {
    sendWs('toggle_tracking', {});
    return;
  }
  toggleSimulatorTracking();
});

// Profile Segment
profileSegment.addEventListener('click', (e) => {
  const btn = /** @type {HTMLButtonElement | null} */ (e.target.closest('.seg-btn'));
  if (!btn || !btn.dataset.profile) return;
  setProfileUi(btn.dataset.profile, true);
});

// Circle Orbit Direction & Speed
function sendOrbitSettings(direction, speed) {
  sendWs('set_orbit_params', { direction, speed_pct: speed / 100 }, (ack) => {
    if (ack?.ok) {
      confirmedOrbit = { direction: ack.d.direction, speed: Math.round(ack.d.speed_pct * 100) };
      return;
    }
    state.orbitDirection = confirmedOrbit.direction;
    state.orbitSpeedPct = confirmedOrbit.speed;
    orbitSpeedSlider.value = String(confirmedOrbit.speed);
    valOrbitSpeed.textContent = `%${confirmedOrbit.speed}`;
    circleParamsBox.querySelectorAll('.mini-seg-btn').forEach((b) => {
      const active = Number(b.dataset.orbit) === confirmedOrbit.direction;
      b.classList.toggle('is-active', active);
      b.setAttribute('aria-pressed', String(active));
    });
    showToast(`Circle ayarı uygulanamadı: ${ack?.reason || 'bağlantı hatası'}`);
  });
}
circleParamsBox.addEventListener('click', (e) => {
  const btn = /** @type {HTMLButtonElement | null} */ (e.target.closest('.mini-seg-btn'));
  if (!btn || !btn.dataset.orbit) return;
  const dir = Number(btn.dataset.orbit);
  state.orbitDirection = dir;
  circleParamsBox.querySelectorAll('.mini-seg-btn').forEach((b) => {
    const active = Number(b.dataset.orbit) === dir;
    b.classList.toggle('is-active', active);
    b.setAttribute('aria-pressed', String(active));
  });
  if (state.operatingMode === 'live_ws') {
    sendOrbitSettings(dir, state.orbitSpeedPct);
  }
});

// Drag-lock protection on sliders (plus 400ms post-release guard)
[orbitSpeedSlider, followDistSlider, maxSpeedSlider].forEach((slider) => {
  const start = () => {
    state.sliderDragging = true;
    state.sliderLockUntil = performance.now() + 800;
  };
  const end = () => {
    state.sliderDragging = false;
    state.sliderLockUntil = performance.now() + 400;
  };
  slider.addEventListener('pointerdown', start);
  slider.addEventListener('mousedown', start);
  slider.addEventListener('touchstart', start, { passive: true });
  slider.addEventListener('pointerup', end);
  slider.addEventListener('mouseup', end);
  slider.addEventListener('touchend', end);
  slider.addEventListener('pointercancel', end);
});

orbitSpeedSlider.addEventListener('input', () => {
  state.sliderLockUntil = performance.now() + 800;
  const val = Number(orbitSpeedSlider.value);
  state.orbitSpeedPct = val;
  valOrbitSpeed.textContent = `%${val}`;
  if (state.operatingMode === 'live_ws') {
    sendOrbitSettings(state.orbitDirection, val);
  }
});

followDistSlider.addEventListener('input', () => {
  state.sliderLockUntil = performance.now() + 800;
  const dist = Number(followDistSlider.value);
  state.followDistanceMultiplier = dist;
  valFollowDist.textContent =
    Math.abs(dist - 1.0) < 0.01 ? 'Sabit (1.00x)' : `${dist.toFixed(2)}x`;
  if (!state.isTracking && state.simState.trackState === 'LOCKED') {
    state.preApproachActive = true;
  }
  if (state.operatingMode === 'live_ws') {
    const offset = clamp(Math.round((dist - 1.0) * 100), -50, 50);
    sendWs('set_follow_distance', { offset });
  }
});

maxSpeedSlider.addEventListener('input', () => {
  state.sliderLockUntil = performance.now() + 800;
  const spd = Number(maxSpeedSlider.value);
  state.maxSpeedPct = spd;
  valMaxSpeed.textContent = `%${spd}`;
  if (state.operatingMode === 'live_ws') {
    sendWs('set_max_speed', { pct: spd }, (ack) => {
      if (ack && ack.d && ack.d.clamped) {
        state.maxSpeedPct = ack.d.pct;
        maxSpeedSlider.value = String(ack.d.pct);
        valMaxSpeed.textContent = `%${ack.d.pct}`;
        showToast(`Safe Mode tavanına (%${ack.d.pct}) çekildi.`);
      }
    });
  }
});

// Target Class Filters
classFilterGroup.addEventListener('click', (e) => {
  const chip = /** @type {HTMLButtonElement | null} */ (e.target.closest('.filter-chip'));
  if (!chip || !chip.dataset.class) return;
  const cls = chip.dataset.class;
  if (state.allowedClasses.has(cls)) {
    if (state.allowedClasses.size === 1) {
      showToast('En az bir hedef sınıfı aktif olmalıdır');
      return;
    }
    state.allowedClasses.delete(cls);
    chip.classList.remove('is-active');
    chip.setAttribute('aria-pressed', 'false');
  } else {
    state.allowedClasses.add(cls);
    chip.classList.add('is-active');
    chip.setAttribute('aria-pressed', 'true');
  }
  activeClassesCount.textContent = `${state.allowedClasses.size} aktif`;
  sendWs('set_target_classes', { classes: Array.from(state.allowedClasses) });
});

// Calibration Controls
btnResetCalibration.addEventListener('click', () => {
  if (state.operatingMode === 'live_ws') {
    setCalibrationPickMode(null);
    sendWs('recalibrate', {});
    showToast('Kalibrasyon sıfırlandı');
    return;
  }
  state.calibration = {
    left: { ...DEFAULT_CALIBRATION.left },
    right: { ...DEFAULT_CALIBRATION.right },
  };
  valLeftRadius.textContent = String(state.calibration.left.radius);
  valRightRadius.textContent = String(state.calibration.right.radius);
  setCalibrationPickMode(null);
  showToast('Joystick kalibrasyonu varsayılana sıfırlandı');
});

document.getElementById('btn-auto-calibrate').addEventListener('click', async () => {
  if (state.operatingMode === 'live_ws') {
    try {
      const res = await fetch('/api/calibrate/auto', { method: 'POST' });
      const data = await res.json();
      showToast(data.message || (data.ok ? 'Otomatik kalibrasyon tamamlandı' : 'Algılanamadı'));
    } catch {
      showToast('Otomatik kalibrasyon isteği başarısız oldu');
    }
    return;
  }
  state.calibration = {
    left: { ...DEFAULT_CALIBRATION.left },
    right: { ...DEFAULT_CALIBRATION.right },
  };
  valLeftRadius.textContent = String(state.calibration.left.radius);
  valRightRadius.textContent = String(state.calibration.right.radius);
  setCalibrationPickMode(null);
  showToast('Joystick merkezleri otomatik algılandı');
});

btnPickLeft.addEventListener('click', () => {
  setCalibrationPickMode('left');
  if (state.operatingMode === 'live_ws') {
    sendWs('calibrate_side', { side: state.calibrationPickMode === 'left' ? 'LEFT' : '' });
  }
});
btnPickRight.addEventListener('click', () => {
  setCalibrationPickMode('right');
  if (state.operatingMode === 'live_ws') {
    sendWs('calibrate_side', { side: state.calibrationPickMode === 'right' ? 'RIGHT' : '' });
  }
});

function adjustRadius(side, delta) {
  const next = clamp(state.calibration[side].radius + delta, 10, 400);
  state.calibration[side].radius = next;
  if (side === 'left') valLeftRadius.textContent = String(next);
  else valRightRadius.textContent = String(next);
  if (state.operatingMode === 'live_ws') {
    const sy = state.liveFrameH / VIEWPORT_HEIGHT;
    sendWs('set_joystick_radius', { side: side.toUpperCase(), radius_px: Math.round(next * sy) });
  }
}

document.getElementById('btn-left-rad-minus').addEventListener('click', () => adjustRadius('left', -4));
document.getElementById('btn-left-rad-plus').addEventListener('click', () => adjustRadius('left', 4));
document.getElementById('btn-right-rad-minus').addEventListener('click', () => adjustRadius('right', -4));
document.getElementById('btn-right-rad-plus').addEventListener('click', () => adjustRadius('right', 4));

document.getElementById('btn-bookmark').addEventListener('click', handleBookmark);
document.getElementById('btn-reset-all').addEventListener('click', handleResetAll);

// RTH & Pilot Profile Controls
document.getElementById('btn-rth-toggle')?.addEventListener('click', () => {
  sendWs('set_rth_enabled', { enabled: !state.liveRth?.enabled });
});
document.getElementById('btn-pilot-capture')?.addEventListener('click', () => {
  sendWs('set_pilot_capture_mode', { active: !state.liveRth?.pilot_capture_mode });
});
document.getElementById('btn-pilot-save')?.addEventListener('click', () => {
  if (state.operatingMode === 'simulator') {
    if (state.wsStatus === 'connected') {
      fetch('/api/sim/pilot_save', { method: 'POST' })
        .then((r) => r.json())
        .then((res) => {
          if (res?.ok) state.simPilotLocked = true;
          showToast(res?.ok ? 'Simülasyon pilot profili kaydedildi' : 'Önce sahnede bir hedef kilitleyin');
        })
        .catch(() => showToast('Pilot profili kaydedilemedi'));
    } else {
      showToast('Simülasyon pilot kilidi hazır');
    }
    return;
  }
  sendWs('pilot_save', {});
});
document.getElementById('btn-pilot-reset')?.addEventListener('click', () => {
  if (state.operatingMode === 'simulator') {
    state.simPilotLocked = false;
    if (state.wsStatus === 'connected') {
      fetch('/api/sim/rth', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'reset_profile' }),
      }).catch(() => {});
    }
    showToast('Simülasyon pilot profili sıfırlandı');
    return;
  }
  sendWs('pilot_reset', {});
});
document.getElementById('btn-rth-start')?.addEventListener('click', () => {
  if (state.operatingMode === 'simulator') {
    toggleSimRth();
    return;
  }
  sendWs('toggle_rth', {});
});

// Demo Video / Image Upload
const demoInput = document.getElementById('demoFileInput');
document.getElementById('btn-demo-upload')?.addEventListener('click', () => demoInput?.click());
demoInput?.addEventListener('change', async () => {
  const file = demoInput.files?.[0];
  if (!file) return;
  try {
    const fd = new FormData();
    fd.append('file', file);
    const res = await fetch('/api/demo/upload', { method: 'POST', body: fd });
    const data = await res.json();
    if (res.ok && data.filename) {
      sendWs('demo_start', { filename: data.filename });
      showToast(`Demo yüklendi: ${data.filename}`);
    } else {
      showToast(data.detail || 'Demo yüklenemedi');
    }
  } catch {
    showToast('Demo yükleme hatası');
  } finally {
    demoInput.value = '';
  }
});

// Simulator Quick Dock
btnAutoWalk.addEventListener('click', () => {
  state.autoWalk = !state.autoWalk;
  state.simScenario = state.autoWalk ? 'walk' : 'idle';
  state.simState.autoWalk = state.autoWalk;
  state.simState.scenario = state.simScenario;
  if (simScenarioSelect) simScenarioSelect.value = state.simScenario;
  btnAutoWalk.setAttribute('aria-pressed', String(state.autoWalk));
  labelAutoWalk.textContent = `Otomatik Yürüyüş: ${state.autoWalk ? 'Açık' : 'Kapalı'}`;
});

simScenarioSelect?.addEventListener('change', () => {
  const val = simScenarioSelect.value || 'idle';
  state.simScenario = val;
  state.autoWalk = val !== 'idle';
  state.simState.scenario = val;
  state.simState.autoWalk = state.autoWalk;
  btnAutoWalk.setAttribute('aria-pressed', String(state.autoWalk));
  labelAutoWalk.textContent = `Otomatik Yürüyüş: ${state.autoWalk ? 'Açık' : 'Kapalı'}`;
});

simWindSelect?.addEventListener('change', () => {
  state.simWindMode = simWindSelect.value || 'off';
  state.simState.windMode = state.simWindMode;
});

simQualitySelect?.addEventListener('change', () => {
  if (!simulator3d) return;
  try { simulator3d.setQuality(simQualitySelect.value); } catch { simulator3d.setQuality('low'); simQualitySelect.value = 'low'; showToast('Seçilen kalite kullanılamadı; düşük kaliteye geçildi.'); }
});

btnSimReset?.addEventListener('click', () => {
  state.isTracking = false;
  state.preApproachActive = false;
  state.simRthActive = false;
  state.simYoloLockedId = null;
  simRthData = null;
  simRthInFlight = false;
  state.blackboxManualRecording = false;
  state.autoWalk = false;
  state.simScenario = 'idle';
  state.simWindMode = 'off';
  if (simScenarioSelect) simScenarioSelect.value = 'idle';
  if (simWindSelect) simWindSelect.value = 'off';
  btnAutoWalk.setAttribute('aria-pressed', 'false');
  labelAutoWalk.textContent = 'Otomatik Yürüyüş: Kapalı';
  if (btnSimWrists) btnSimWrists.setAttribute('aria-pressed', 'false');
  if (labelSimWrists) labelSimWrists.textContent = 'Pilot El Kaldır: Kapalı';
  if (btnSimWrists2) btnSimWrists2.setAttribute('aria-pressed', 'false');
  if (labelSimWrists2) labelSimWrists2.textContent = 'Yabancı El Kaldır: Kapalı';
  simLowBatteryAlerted = false;
  state.simState = createInitialSimState();
  syncTrackingButtonUi();
  showToast('Simülasyon 3D sahnesi sıfırlandı');
});

btnOcclusionTest.addEventListener('click', () => {
  if (state.simState.occlusionRemainingSec > 0) return;
  if (state.simState.trackState !== 'LOCKED' || !state.simYoloActive || !state.simState.emaBbox) {
    showToast('Engel testi için önce YOLO ile bir hedef seçin.');
    return;
  }
  state.simState.occlusionRemainingSec = 1.5;
  state.simState.occlusionObstacleX = state.simState.targetX - 110;
  if (Math.abs(state.simState.kalmanVx) < 5) {
    state.simState.kalmanVx = 45;
  }
});

// ============================================================================
// Canvas Pointer Interactions (Click-to-Lock, Target Drag, Calibration, Manual Sticks)
// ============================================================================

const dragCtx = {
  type: null, // 'target' | 'left_stick' | 'right_stick' | null
  startX: 0,
  startY: 0,
  moved: false,
};

canvas.addEventListener('pointerdown', (e) => {
  const { x, y } = clientToLogical(canvas, e.clientX, e.clientY, state.inspectorOpen);

  if (state.viewMode === 'scene') {
    sceneClickHint.hidden = false;
    showToast('Kalibrasyon ve hedef seçimi için Canlı veya Hibrit moda geçin (V)');
    return;
  }

  if (drawingHudZone) {
    const crop = scenePrefs.cropRect || { x: 0, y: 0, w: 1, h: 1 };
    const nx = clamp((x / VIEWPORT_WIDTH - crop.x) / Math.max(0.05, crop.w), 0, 1);
    const ny = clamp((y / VIEWPORT_HEIGHT - crop.y) / Math.max(0.05, crop.h), 0, 1);
    dragCtx.type = 'hud_zone';
    dragCtx.startX = nx;
    dragCtx.startY = ny;
    hudZoneDraft = { x: crop.x + nx * crop.w, y: crop.y + ny * crop.h, w: 0, h: 0 };
    canvas.setPointerCapture(e.pointerId);
    return;
  }

  if (state.calibrationPickMode) {
    const side = state.calibrationPickMode;
    const lx = Math.round(clamp(x, 40, VIEWPORT_WIDTH - 40));
    const ly = Math.round(clamp(y, 40, VIEWPORT_HEIGHT - 40));
    state.calibration[side].centerX = lx;
    state.calibration[side].centerY = ly;
    if (state.operatingMode === 'live_ws') {
      const fx = (lx / VIEWPORT_WIDTH) * state.liveFrameW;
      const fy = (ly / VIEWPORT_HEIGHT) * state.liveFrameH;
      sendWs('canvas_click', { fx, fy, fw: state.liveFrameW, fh: state.liveFrameH });
    }
    showToast(`${side === 'left' ? 'Sol' : 'Sağ'} joystick merkezi (${lx}, ${ly})`);
    setCalibrationPickMode(null);
    return;
  }

  if (state.operatingMode === 'simulator' && state.flightMode === 'Manual') {
    const dl = Math.hypot(x - state.calibration.left.centerX, y - state.calibration.left.centerY);
    if (dl <= state.calibration.left.radius + 18) {
      dragCtx.type = 'left_stick';
      dragCtx.startX = x;
      dragCtx.startY = y;
      dragCtx.moved = false;
      canvas.setPointerCapture(e.pointerId);
      const xN = clamp((x - state.calibration.left.centerX) / state.calibration.left.radius, -1, 1);
      const yN = clamp(-(y - state.calibration.left.centerY) / state.calibration.left.radius, -1, 1);
      state.simState.manualStickOverride = {
        ...(state.simState.manualStickOverride || {}),
        leftX: xN,
        leftY: yN,
      };

      return;
    }

    const dr = Math.hypot(x - state.calibration.right.centerX, y - state.calibration.right.centerY);
    if (dr <= state.calibration.right.radius + 18) {
      dragCtx.type = 'right_stick';
      dragCtx.startX = x;
      dragCtx.startY = y;
      dragCtx.moved = false;
      canvas.setPointerCapture(e.pointerId);
      const xN = clamp((x - state.calibration.right.centerX) / state.calibration.right.radius, -1, 1);
      const yN = clamp(-(y - state.calibration.right.centerY) / state.calibration.right.radius, -1, 1);
      state.simState.manualStickOverride = {
        ...(state.simState.manualStickOverride || {}),
        rightX: xN,
        rightY: yN,
      };

      return;
    }
  }

  if (state.operatingMode === 'simulator') {
    const activeTarget = state.simState.emaBbox || state.simState.rawBbox;
    if (activeTarget && isPointInBBox(x, y, activeTarget, 18)) {
      dragCtx.type = 'target';
      dragCtx.startX = x;
      dragCtx.startY = y;
      dragCtx.moved = false;
      canvas.setPointerCapture(e.pointerId);
      return;
    }
    // Check if user clicked any other visible target (real YOLO/VisionTracker detection or 3D scene target)
    if (state.simYoloActive && Array.isArray(state.simYoloDetections)) {
      const hitDet = state.simYoloDetections.find((d) => isPointInBBox(x, y, d, 16));
      if (hitDet) {
        const targets = Array.isArray(state.simState.targets) ? state.simState.targets : [];
        const detCx = (hitDet.x1 + hitDet.x2) / 2;
        const detCy = (hitDet.y1 + hitDet.y2) / 2;
        let closestTgt = null;
        let closestDist = Infinity;
        for (const t of targets) {
          if (!t.bbox) continue;
          const tCx = (t.bbox.x1 + t.bbox.x2) / 2;
          const tCy = (t.bbox.y1 + t.bbox.y2) / 2;
          const d = Math.hypot(tCx - detCx, tCy - detCy);
          if (d < closestDist) {
            closestDist = d;
            closestTgt = t;
          }
        }
        if (closestTgt) {
          state.simState.lockedTargetId = closestTgt.id;
          state.simState.targetPos = { ...closestTgt.pos };
          state.simState.targetClass = closestTgt.className;
        }
        state.simState.rawBbox = { ...hitDet };
        state.simState.emaBbox = { ...hitDet };
        state.simState.kalmanPredBbox = null;
        state.simState.coastElapsedSec = 0;
        state.simState.lostElapsedSec = 0;
        state.simState.kalmanVx = 0;
        state.simState.kalmanVy = 0;
        state.simState.trackState = 'LOCKED';
        state.simYoloLockedId = Number.isFinite(hitDet.track_id) ? hitDet.track_id : null;
        fetch('/api/sim/select', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ fx: x, fy: y }),
        })
          .then((r) => r.json())
          .then((res) => { if (res?.ok && res.locked_id != null) state.simYoloLockedId = res.locked_id; })
          .catch(() => {});
        showToast(`YOLO hedef kilitlendi: ${hitDet.className || 'hedef'}`);
        return;
      }
    }
    // Clear selection on background click
    state.preApproachActive = false;
    state.simState.trackState = 'IDLE';
    state.simState.emaBbox = null;
    state.simState.kalmanPredBbox = null;
    state.simYoloLockedId = null;
    if (state.simYoloActive) {
      fetch('/api/sim/select', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ fx: -1, fy: -1 }),
      }).catch(() => {});
    }
  } else {
    const fx = (x / VIEWPORT_WIDTH) * state.liveFrameW;
    const fy = (y / VIEWPORT_HEIGHT) * state.liveFrameH;
    sendWs('canvas_click', { fx, fy, fw: state.liveFrameW, fh: state.liveFrameH });
  }
});

canvas.addEventListener('pointermove', (e) => {
  if (!dragCtx.type) return;
  const { x, y } = clientToLogical(canvas, e.clientX, e.clientY, state.inspectorOpen);
  if (Math.hypot(x - dragCtx.startX, y - dragCtx.startY) > 5) {
    dragCtx.moved = true;
  }

  if (dragCtx.type === 'hud_zone') {
    const crop = scenePrefs.cropRect || { x: 0, y: 0, w: 1, h: 1 };
    const nx = clamp((x / VIEWPORT_WIDTH - crop.x) / Math.max(0.05, crop.w), 0, 1);
    const ny = clamp((y / VIEWPORT_HEIGHT - crop.y) / Math.max(0.05, crop.h), 0, 1);
    const zx = Math.min(dragCtx.startX, nx);
    const zy = Math.min(dragCtx.startY, ny);
    const zw = Math.abs(nx - dragCtx.startX);
    const zh = Math.abs(ny - dragCtx.startY);
    hudZoneDraft = { x: crop.x + zx * crop.w, y: crop.y + zy * crop.h, w: zw * crop.w, h: zh * crop.h };
    return;
  }

  if (dragCtx.type === 'target') {
    state.targetDragging = true;
    state.simState.targetX = clamp(x, 60, VIEWPORT_WIDTH - 60);
    state.simState.targetY = clamp(y, 90, VIEWPORT_HEIGHT - 90);
  } else if (dragCtx.type === 'left_stick') {
    const xN = clamp((x - state.calibration.left.centerX) / state.calibration.left.radius, -1, 1);
    const yN = clamp(-(y - state.calibration.left.centerY) / state.calibration.left.radius, -1, 1);
    state.simState.manualStickOverride = {
      ...(state.simState.manualStickOverride || {}),
      leftX: xN,
      leftY: yN,
    };

  } else if (dragCtx.type === 'right_stick') {
    const xN = clamp((x - state.calibration.right.centerX) / state.calibration.right.radius, -1, 1);
    const yN = clamp(-(y - state.calibration.right.centerY) / state.calibration.right.radius, -1, 1);
    state.simState.manualStickOverride = {
      ...(state.simState.manualStickOverride || {}),
      rightX: xN,
      rightY: yN,
    };

  }
});

function handleCanvasPointerUp(e) {
  if (!dragCtx.type) return;
  if (dragCtx.type === 'hud_zone') {
    const crop = scenePrefs.cropRect || { x: 0, y: 0, w: 1, h: 1 };
    if (hudZoneDraft && hudZoneDraft.w > 0.02 && hudZoneDraft.h > 0.02) {
      scenePrefs.hudExclusionZones.push({
        x: clamp((hudZoneDraft.x - crop.x) / Math.max(0.05, crop.w), 0, 1),
        y: clamp((hudZoneDraft.y - crop.y) / Math.max(0.05, crop.h), 0, 1),
        w: clamp(hudZoneDraft.w / Math.max(0.05, crop.w), 0.01, 1),
        h: clamp(hudZoneDraft.h / Math.max(0.05, crop.h), 0.01, 1),
      });
      saveScenePrefs();
      const cntEl = document.getElementById('hud-zone-count');
      if (cntEl) cntEl.textContent = String(scenePrefs.hudExclusionZones.length);
      showToast('HUD dışlama bölgesi eklendi');
    }
    hudZoneDraft = null;
    drawingHudZone = false;
    dragCtx.type = null;
    try { canvas.releasePointerCapture(e.pointerId); } catch {}
    return;
  }
  if (dragCtx.type === 'target') {
    if (!dragCtx.moved) {
      state.simState.trackState = 'LOCKED';
      state.simState.emaBbox = state.simState.rawBbox ? { ...state.simState.rawBbox } : null;
    }
    state.targetDragging = false;
  } else if (dragCtx.type === 'left_stick' && state.simState.manualStickOverride) {
    delete state.simState.manualStickOverride.leftX;
    delete state.simState.manualStickOverride.leftY;
    if (!Object.keys(state.simState.manualStickOverride).length) {
      state.simState.manualStickOverride = null;
    }

  } else if (dragCtx.type === 'right_stick' && state.simState.manualStickOverride) {
    delete state.simState.manualStickOverride.rightX;
    delete state.simState.manualStickOverride.rightY;
    if (!Object.keys(state.simState.manualStickOverride).length) {
      state.simState.manualStickOverride = null;
    }

  }

  dragCtx.type = null;
  try {
    canvas.releasePointerCapture(e.pointerId);
  } catch {
    // ignore
  }
}

canvas.addEventListener('pointerup', handleCanvasPointerUp);
canvas.addEventListener('pointercancel', handleCanvasPointerUp);

// ============================================================================
// Keyboard & Modal Focus-Trap Logic
// ============================================================================

function getActiveModal() {
  if (!blackboxModal.hidden) return blackboxModal;
  if (!guideModal.hidden) return guideModal;
  return null;
}

function openModal(modalEl) {
  lastFocusedBeforeModal = /** @type {HTMLElement | null} */ (document.activeElement);
  modalEl.hidden = false;
  const focusables = modalEl.querySelectorAll(
    'button:not([disabled]), input:not([disabled]), textarea:not([disabled])',
  );
  if (focusables.length > 0) {
    /** @type {HTMLElement} */ (focusables[0]).focus();
  }
}

function closeModal(modalEl) {
  modalEl.hidden = true;
  if (lastFocusedBeforeModal && typeof lastFocusedBeforeModal.focus === 'function') {
    lastFocusedBeforeModal.focus();
  }
  lastFocusedBeforeModal = null;
}

window.addEventListener('keydown', (e) => {
  const activeModal = getActiveModal();

  // Modal Focus Trap (Tab / Shift+Tab stays inside dialog)
  if (activeModal) {
    if (e.key === 'Escape') {
      e.preventDefault();
      closeModal(activeModal);
      return;
    }
    if (e.key === 'Tab') {
      const focusables = Array.from(
        activeModal.querySelectorAll(
          'button:not([disabled]), input:not([disabled]), textarea:not([disabled])',
        ),
      );
      if (focusables.length === 0) return;
      const first = /** @type {HTMLElement} */ (focusables[0]);
      const last = /** @type {HTMLElement} */ (focusables[focusables.length - 1]);
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    }
    return;
  }

  // Global Flight Controls (Ignore only when typing in text/number/select inputs)
  const tag = /** @type {HTMLElement | null} */ (e.target)?.tagName;
  const isTextInput = tag === 'INPUT' && /** @type {HTMLInputElement} */ (e.target).type !== 'range';
  if (isTextInput || tag === 'TEXTAREA' || tag === 'SELECT' || /** @type {HTMLElement | null} */ (e.target)?.isContentEditable) {
    return;
  }

  if (e.key === 'Escape') {
    e.preventDefault();
    handleEmergencyStop();
    return;
  }

  if ((e.key === 'v' || e.key === 'V') && !e.repeat && !e.ctrlKey && !e.altKey && !e.metaKey) {
    if (!sceneViewDisabled) {
      e.preventDefault();
      const order = ['live', 'hybrid', 'scene'];
      const next = order[(order.indexOf(state.viewMode) + 1) % order.length];
      setViewMode(next);
    }
    return;
  }

  if (e.key === 'g' || e.key === 'G') {
    e.preventDefault();
    handleBookmark();
    return;
  }

  if ((e.key === 'r' || e.key === 'R') && !e.repeat) {
    e.preventDefault();
    if (state.operatingMode === 'simulator') {
      toggleSimRth();
    } else {
      sendWs('toggle_rth', {});
    }
    return;
  }

  if (e.key === ' ' && !e.repeat) {
    e.preventDefault();
    if (state.operatingMode === 'live_ws') {
      sendWs('toggle_tracking', {});
    } else {
      toggleSimulatorTracking();
    }
    return;
  }

  // Prevent Space / Arrow keys from activating focused HUD buttons or scrolling sliders
  if (
    e.key === ' ' ||
    e.key === 'ArrowUp' ||
    e.key === 'ArrowDown' ||
    e.key === 'ArrowLeft' ||
    e.key === 'ArrowRight'
  ) {
    e.preventDefault();
  }

});

// Clear stuck Manual flight keys and joystick overrides when window loses focus
window.addEventListener('blur', () => {
  Object.keys(state.keys).forEach((k) => {
    state.keys[k] = false;
  });
  state.simState.manualStickOverride = null;
  if (dragCtx.type === 'left_stick' || dragCtx.type === 'right_stick') {
    dragCtx.type = null;
  }

});

// ============================================================================
// Blackbox Forensic Modal, Advanced Settings (/api/settings/schema), Diag (/api/diag)
// ============================================================================

let reportSnapshot = [];

function refreshBlackboxModal() {
  reportSnapshot = [...blackbox.getFrames()];
  const summary = summarizeBlackbox(reportSnapshot);

  document.getElementById('blackbox-subtitle').textContent =
    `${summary.totalFrames} kayıtlı kare · ${summary.totalDurationSec.toFixed(1)} sn`;
  document.getElementById('kpi-duration').textContent = `${summary.totalDurationSec.toFixed(2)} sn`;
  document.getElementById('kpi-frames').textContent = `${summary.totalFrames} kare`;

  const jerkEl = document.getElementById('kpi-jerk');
  jerkEl.textContent = summary.avgCmdJerk.toFixed(4);
  jerkEl.className = `kpi-val tabular-val ${
    summary.avgCmdJerk < 0.25 ? 'accent-green' : 'accent-yellow'
  }`;
  document.getElementById('kpi-max-jerk').textContent = `Maks: ${summary.maxCmdJerk.toFixed(3)}`;
  document.getElementById('kpi-dev').textContent = `%${summary.avgCenteringDevPct.toFixed(2)}`;
  document.getElementById('kpi-coast-lost').textContent =
    `${summary.kalmanCoastFrames} / ${summary.lostFrames}`;

  renderTelemetrySvgChart(
    document.getElementById('svg-chart-container'),
    reportSnapshot,
    document.getElementById('chart-hover-readout'),
  );

  const bmTitle = document.getElementById('bookmarks-title');
  const bmList = document.getElementById('bookmarks-list');
  bmTitle.textContent = `İşaretli Zaman Damgaları (${summary.bookmarks.length})`;
  bmList.innerHTML = '';

  if (summary.bookmarks.length === 0) {
    bmList.innerHTML =
      '<div class="empty-bookmark-hint">Henüz kara kutu işareti eklenmedi ("G" tuşuyla ekleyebilirsiniz).</div>';
  } else {
    summary.bookmarks.forEach((bm, idx) => {
      const item = document.createElement('div');
      item.className = 'bookmark-item';
      item.innerHTML = `<span>#${idx + 1} · ${bm.note}</span><span class="tabular-val bookmark-meta">+${bm.relSec.toFixed(2)}s · ${bm.flight_mode}</span>`;
      bmList.appendChild(item);
    });
  }
}

document.getElementById('btn-open-blackbox').addEventListener('click', () => {
  refreshBlackboxModal();
  openModal(blackboxModal);
  positionSegmentedSlider(reportTabSegment, reportTabSlider);
});

document.getElementById('btn-close-blackbox').addEventListener('click', () => closeModal(blackboxModal));
blackboxModal.addEventListener('click', (e) => {
  if (e.target === blackboxModal) closeModal(blackboxModal);
});

document.getElementById('btn-open-guide').addEventListener('click', () => openModal(guideModal));
document.getElementById('btn-close-guide').addEventListener('click', () => closeModal(guideModal));
guideModal.addEventListener('click', (e) => {
  if (e.target === guideModal) closeModal(guideModal);
});

reportTabSegment?.addEventListener('click', (e) => {
  const btn = /** @type {HTMLButtonElement | null} */ (e.target.closest('.seg-btn'));
  if (!btn || !btn.dataset.tab) return;
  const tab = btn.dataset.tab;
  reportTabSegment.querySelectorAll('.seg-btn').forEach((b) => {
    const active = b.dataset.tab === tab;
    b.classList.toggle('is-active', active);
    b.setAttribute('aria-selected', String(active));
  });
  positionSegmentedSlider(reportTabSegment, reportTabSlider);

  document.getElementById('tab-panel-forensic').hidden = tab !== 'forensic';
  document.getElementById('tab-panel-thinking').hidden = tab !== 'thinking';
  document.getElementById('tab-panel-research').hidden = tab !== 'research';
});

function triggerDownload(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

document.getElementById('btn-download-csv').addEventListener('click', () => {
  triggerDownload('telemetry.csv', generateTelemetryCsv(reportSnapshot), 'text/csv;charset=utf-8;');
});

document.getElementById('btn-download-md').addEventListener('click', () => {
  triggerDownload(
    'flight_report.md',
    generateFlightReportMarkdown(reportSnapshot),
    'text/markdown;charset=utf-8;',
  );
});

// Advanced Settings Modal (/api/settings/schema)
const settingsPanel = document.getElementById('settings-panel');
const settingsModeLabel = document.getElementById('settings-mode-label');
const settingsTabsEl = document.getElementById('settings-tabs');
const settingsBodyEl = document.getElementById('settings-body');
const settingsErrEl = document.getElementById('settings-errors');
let settingsSchema = [];
let settingsDraft = {};
let simSettingsDraft = null;
let simSettingsInitial = null;
const simSettingsKeys = [
  'safe_mode_enabled',
  'safe_mode_speed_limit',
  'ego_comp_enabled',
  'ego_yaw_px_per_unit',
  'coast_soft_taper_enabled',
  'yaw_search_enabled',
  'yaw_search_duration_sec',
  'yaw_search_speed_pct',
  'orbit_auto_lead_framing',
  'circle_feedforward_yaw_gain',
  'min_effective_stick',
  'framing_offset_x_ratio',
  'framing_offset_y_ratio',
  'target_lost_timeout_sec',
  'deadzone_x_px',
  'deadzone_area_ratio',
  'rth_climb_enabled',
  'rth_climb_duration_sec',
  'rth_climb_throttle_pct',
  'rth_approach_enabled',
  'rth_approach_speed_pct',
  'rth_stop_height_ratio',
  'rth_max_person_height_frame_ratio',
  'rth_approach_lost_max_frames',
  'rth_step_scan_steps',
  'rth_step_scan_turn_sec',
  'rth_step_scan_dwell_sec',
  'rth_step_scan_yaw_pct',
  'rth_scan_direction',
  'rth_wrist_hold_sec',
  'rth_max_total_duration_sec',
  'pilot_home_hsv_min_corr',
  'pilot_aspect_tolerance',
  'pilot_max_capture_height_ratio',
];
let activeSettingsTab = 'Uçuş & Kontrol';

function renderSettingsModal() {
  const tabs = [...new Set(settingsSchema.map((s) => s.tab))];
  settingsModeLabel.textContent = state.operatingMode === 'simulator' ? 'Simülasyon · geçici ayarlar' : 'Uçuş, RTH ve güvenlik';
  if (!tabs.includes(activeSettingsTab) && tabs.length) activeSettingsTab = tabs[0];
  settingsTabsEl.innerHTML = '';
  for (const tab of tabs) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = tab === activeSettingsTab ? 'seg-btn is-active' : 'seg-btn';
    b.textContent = tab;
    b.onclick = () => {
      activeSettingsTab = tab;
      renderSettingsModal();
    };
    settingsTabsEl.appendChild(b);
  }
  settingsBodyEl.innerHTML = '';
  for (const item of settingsSchema.filter((s) => s.tab === activeSettingsTab)) {
    const row = document.createElement('div');
    row.className = 'setting-row';
    const info = document.createElement('div');
    info.innerHTML = `<div class="setting-title"></div><div class="setting-desc"></div>`;
    info.querySelector('.setting-title').textContent = item.title;
    info.querySelector('.setting-desc').textContent = item.desc || '';
    const ctrl = document.createElement('div');
    ctrl.className = 'setting-ctrl';
    if (item.type === 'bool') {
      const inp = document.createElement('input');
      inp.type = 'checkbox';
      inp.checked = Boolean(settingsDraft[item.key]);
      inp.onchange = () => { settingsDraft[item.key] = inp.checked; };
      ctrl.appendChild(inp);
    } else if (item.type === 'combo' && Array.isArray(item.options)) {
      const sel = document.createElement('select');
      for (const ch of item.options) {
        const opt = document.createElement('option');
        opt.value = String(ch.value);
        opt.textContent = ch.label;
        if (String(settingsDraft[item.key]) === String(ch.value)) opt.selected = true;
        sel.appendChild(opt);
      }
      sel.onchange = () => { settingsDraft[item.key] = item.options.find((o) => String(o.value) === sel.value)?.value; };
      ctrl.appendChild(sel);
    } else if (item.type === 'int' || item.type === 'double') {
      const inp = document.createElement('input');
      inp.type = 'number';
      if (item.min !== undefined) inp.min = String(item.min);
      if (item.max !== undefined) inp.max = String(item.max);
      if (item.step !== undefined) inp.step = String(item.step);
      inp.value = String(settingsDraft[item.key] ?? '');
      inp.onchange = () => {
        settingsDraft[item.key] = item.type === 'int' ? parseInt(inp.value, 10) : parseFloat(inp.value);
      };
      ctrl.appendChild(inp);
    } else {
      const inp = document.createElement('input');
      inp.type = 'text';
      inp.value = String(settingsDraft[item.key] ?? '');
      inp.onchange = () => { settingsDraft[item.key] = inp.value; };
      ctrl.appendChild(inp);
    }
    if (state.operatingMode === 'simulator' && !simSettingsKeys.includes(item.key)) {
      ctrl.querySelectorAll('input, select').forEach((input) => { input.disabled = true; });
      info.querySelector('.setting-desc').textContent += ' · Simülasyonda desteklenmiyor';
    }
    ctrl.querySelectorAll('input, select').forEach((input) => input.setAttribute('aria-label', item.title));
    row.appendChild(info);
    row.appendChild(ctrl);
    settingsBodyEl.appendChild(row);
  }
}

async function loadSettingsSchema() {
  try {
    const res = await fetch('/api/settings/schema');
    if (!res.ok) throw new Error('settings unavailable');
    const data = await res.json();
    settingsSchema = data.schema || [];
    if (state.operatingMode === 'simulator') {
      if (!simSettingsDraft) {
        simSettingsInitial = { ...(data.values || {}) };
        simSettingsDraft = { ...simSettingsInitial };
      }
      settingsDraft = { ...simSettingsDraft };
    } else {
      settingsDraft = { ...(data.values || {}) };
      simSettingsDraft = null;
      simSettingsInitial = null;
    }
    renderSettingsModal();
  } catch {
    settingsErrEl.textContent = 'Ayarlar yüklenemedi. Sunucu bağlantısını kontrol edin.';
    settingsErrEl.hidden = false;
  }
}

document.getElementById('btn-open-settings')?.addEventListener('click', () => { settingsPanel.open = true; settingsPanel.scrollIntoView({behavior: 'smooth', block: 'start'}); });
settingsPanel.addEventListener('toggle', () => { if (settingsPanel.open) loadSettingsSchema(); });
document.getElementById('btn-reset-settings')?.addEventListener('click', () => {
  if (state.operatingMode === 'simulator') {
    wsClient.sendCommand('simulation_reset_settings', {}, (ack) => {
      if (ack?.ok) { simSettingsDraft = { ...settingsDraft, ...(ack.d?.values || {}) }; settingsDraft = { ...simSettingsDraft }; renderSettingsModal(); }
      else { settingsErrEl.textContent = 'Simülasyon ayarları sıfırlanamadı.'; settingsErrEl.hidden = false; }
    });
  } else sendWs('reset_settings_defaults', {}, async (ack) => {
    if (ack && ack.ok) await loadSettingsSchema();
    else { settingsErrEl.textContent = 'Ayarlar sıfırlanamadı.'; settingsErrEl.hidden = false; }
  });
});
document.getElementById('btn-apply-settings')?.addEventListener('click', () => {
  settingsErrEl.hidden = true;
  const isSim = state.operatingMode === 'simulator';
  const values = isSim ? Object.fromEntries(simSettingsKeys.map((key) => [key, settingsDraft[key]])) : settingsDraft;
  const send = isSim ? wsClient.sendCommand.bind(wsClient) : sendWs;
  send(isSim ? 'simulation_apply_settings' : 'apply_settings', { values }, (ack) => {
    if (ack && ack.ok) {
      if (isSim) simSettingsDraft = { ...settingsDraft };
      settingsPanel.open = false;
      showToast('Gelişmiş ayarlar uygulandı');
      return;
    }
    const errs = (ack && ack.d && ack.d.errors) || {};
    settingsErrEl.textContent =
      Object.entries(errs).map(([k, v]) => `${k}: ${v}`).join(' | ') ||
      (ack && ack.reason) ||
      'Doğrulama hatası.';
    settingsErrEl.hidden = false;
  });
});

// System Diagnostics Modal (/api/diag)
const diagModal = document.getElementById('diag-modal');
async function pollDiag() {
  try {
    const res = await fetch('/api/diag');
    if (!res.ok) return;
    const d = await res.json();
    const sys = d.system || {};
    document.getElementById('diag-proc-cpu').textContent = `${Number(sys.proc_cpu_pct || 0).toFixed(1)}%`;
    document.getElementById('diag-proc-ram').textContent = `${Number(sys.proc_ram_mb || 0).toFixed(1)} MB`;
    document.getElementById('diag-sys-ram').textContent = `${Number(sys.sys_ram_pct || 0).toFixed(1)}%`;
    document.getElementById('diag-json-pre').textContent = JSON.stringify(d, null, 2);
  } catch {}
}
document.getElementById('btn-open-diag')?.addEventListener('click', () => {
  openModal(diagModal);
  pollDiag();
  clearInterval(diagPollTimer);
  diagPollTimer = window.setInterval(pollDiag, 1000);
});
document.getElementById('btn-close-diag')?.addEventListener('click', () => {
  clearInterval(diagPollTimer);
  closeModal(diagModal);
});

// ============================================================================
// 60 FPS Main Render & Telemetry Loop
// ============================================================================

let lastFrameTs = performance.now();
let lastHudDomSyncTs = 0;
let lastBlackboxPushTs = 0;
let simPdPending = false;
let simPdLastRequest = 0;
let simPdOutput = null;
let simPdOutputAt = 0;
let simPdWasActive = false;

let simRthData = null;
let simRthInFlight = false;
let simRthLastReq = 0;
let simRthResultAt = 0;

function toggleSimRth(forceCancel = false) {
  const nextActive = forceCancel ? false : !state.simRthActive;
  if (nextActive === state.simRthActive && forceCancel) return;
  state.simRthActive = nextActive;
  if (nextActive) {
    state.isTracking = false;
    state.preApproachActive = false;
    simRthLastReq = performance.now();
    if (state.flightMode === 'Manual') setFlightModeUi('Follow', false);
    syncTrackingButtonUi();
  } else {
    simRthData = null;
    state.simState.simRthState = 'INACTIVE';
  }
  if (state.wsStatus === 'connected') {
    fetch('/api/sim/rth', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: nextActive ? 'start' : 'cancel' }),
    })
      .then((r) => r.json())
      .then((res) => {
        if (res?.ok && nextActive) {
          simRthData = res;
          simRthResultAt = performance.now();
          if (typeof res.pilot_locked === 'boolean') state.simPilotLocked = res.pilot_locked;
        }
      })
      .catch(() => {});
  }
  if (!forceCancel) {
    showToast(nextActive ? 'Simülasyon RTH başlatıldı (gerçek RTHController)' : 'Simülasyon RTH iptal edildi');
  }
}

btnSimWrists?.addEventListener('click', () => {
  const pilot = state.simState?.targets?.find((t) => t.id === 'person_1') || state.simState?.targets?.find((t) => t.className === 'person');
  if (!pilot) return;
  pilot.wristsRaised = !pilot.wristsRaised;
  btnSimWrists.setAttribute('aria-pressed', pilot.wristsRaised ? 'true' : 'false');
  if (labelSimWrists) labelSimWrists.textContent = pilot.wristsRaised ? 'Pilot El Kaldır: Açık' : 'Pilot El Kaldır: Kapalı';
  btnSimWrists.blur?.();
});

btnSimWrists2?.addEventListener('click', () => {
  const stranger = state.simState?.targets?.find((t) => t.id === 'person_2');
  if (!stranger) return;
  stranger.wristsRaised = !stranger.wristsRaised;
  btnSimWrists2.setAttribute('aria-pressed', stranger.wristsRaised ? 'true' : 'false');
  if (labelSimWrists2) labelSimWrists2.textContent = stranger.wristsRaised ? 'Yabancı El Kaldır: Açık' : 'Yabancı El Kaldır: Kapalı';
  btnSimWrists2.blur?.();
});

let simLowBatteryAlerted = false;

function updateSimulationRth(now) {
  if (state.operatingMode !== 'simulator' || !state.simRthActive || state.wsStatus !== 'connected') {
    if (!state.simRthActive) simRthData = null;
    return;
  }
  if (simRthInFlight || now - simRthLastReq < 50) return;
  const dt = Math.min(0.25, Math.max(0.008, (now - (simRthLastReq || now - 50)) / 1000));
  simRthLastReq = now;
  simRthInFlight = true;
  fetch('/api/sim/rth', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action: 'step', dt }),
  })
    .then((r) => r.json())
    .then((res) => {
      simRthInFlight = false;
      if (!res?.ok) return;
      simRthData = res;
      simRthResultAt = performance.now();
      if (typeof res.pilot_locked === 'boolean') state.simPilotLocked = res.pilot_locked;
      if (res.should_stop || !res.active) {
        state.simRthActive = false;
  state.simYoloLockedId = null;
        state.simState.simRthState = res.state || 'INACTIVE';
        const reason = res.stop_reason ? ` (${res.stop_reason})` : '';
        showToast(`Simülasyon RTH tamamlandı${reason}`);
      }
    })
    .catch(() => {
      simRthInFlight = false;
    });
}

function updateSimulationController(now) {
  const box = state.simState.emaBbox || state.simState.rawBbox;
  const active = state.isTracking && state.flightMode !== 'Manual' && state.simState.trackState === 'LOCKED' && box && state.wsStatus === 'connected';
  if (!active) {
    simPdOutput = null;
    if (simPdWasActive && state.wsStatus === 'connected') wsClient.sendCommand('simulation_pd_reset', {});
    simPdWasActive = false;
    return;
  }
  simPdWasActive = true;
  if (simPdPending || now - simPdLastRequest < 50) return;
  const dt = Math.min(0.25, Math.max(0.008, (now - (simPdLastRequest || now - 50)) / 1000));
  simPdLastRequest = now;
  simPdPending = true;
  wsClient.sendCommand('simulation_pd_step', {
    cx: (box.x1 + box.x2) / 2, cy: (box.y1 + box.y2) / 2, width: box.x2 - box.x1, height: box.y2 - box.y1,
    target_height: 210 / state.followDistanceMultiplier, dt,
    mode: state.flightMode === 'Circle' ? 'CIRCLE' : state.flightMode === 'Manual' ? 'MANUAL' : 'FOLLOW',
    speed: state.maxSpeedPct / 100, orbit: state.orbitSpeedPct / 100, direction: state.orbitDirection,
  }, (ack) => {
    simPdPending = false;
    if (ack?.ok && ['yaw', 'pitch', 'roll', 'throttle'].every((key) => Number.isFinite(ack.d?.[key])) && state.operatingMode === 'simulator' && state.isTracking && state.simState.trackState === 'LOCKED') {
      simPdOutput = ack.d;
      simPdOutputAt = performance.now();
    } else {
      simPdOutput = null;
    }
  });
}

let simYoloInFlight = false;
let simYoloLastReq = 0;
let simYoloResultAt = 0;
const simInferCanvas = document.createElement('canvas');
simInferCanvas.width = 960;
simInferCanvas.height = 432;
const simInferCtx = simInferCanvas.getContext('2d');

function updateSimulationYolo(now) {
  if (state.operatingMode !== 'simulator') {
    state.simYoloActive = false;
    state.simYoloDetections = null;
    state.simYoloReason = 'inactive';
    return;
  }
  if (state.wsStatus !== 'connected') {
    state.simYoloActive = false;
    state.simYoloDetections = null;
    state.simYoloReason = 'ws_disconnected';
    return;
  }
  if (state.simYoloActive && now - simYoloResultAt > 500) {
    state.simYoloActive = false;
    state.simYoloDetections = null;
    state.simYoloReason = 'inference_stale';
  }
  if (simYoloInFlight || now - simYoloLastReq < 50 || !simInferCtx) return;
  simYoloLastReq = now;
  simYoloInFlight = true;
  if (!simulator3d?.available) { simYoloInFlight = false; state.simYoloActive = false; state.simYoloReason = '3d_unavailable'; return; }
  simInferCtx.clearRect(0, 0, simInferCanvas.width, simInferCanvas.height);
  simInferCtx.drawImage(simulator3d.canvas, 0, 0, simInferCanvas.width, simInferCanvas.height);
  simInferCanvas.toBlob(
    async (blob) => {
      if (!blob) {
        simYoloInFlight = false;
        return;
      }
      try {
        const res = await fetch('/api/sim/infer', {
          method: 'POST',
          headers: {
            'Content-Type': 'image/jpeg',
            'X-Allowed-Classes': [...state.allowedClasses].join(','),
          },
          body: blob,
        });
        if (!res.ok) {
          state.simYoloActive = false;
          state.simYoloDetections = null;
          state.simYoloReason = `http_${res.status}`;
          return;
        }
        const data = await res.json();
        if (data?.ok && state.operatingMode === 'simulator') {
          state.simYoloActive = true;
          state.simYoloDetections = Array.isArray(data.detections) ? data.detections : [];
          state.simYoloLockedId = data.locked_track_id ?? null;
          simYoloResultAt = performance.now();
          state.simYoloReason = state.simYoloDetections.length > 0 ? 'matched' : 'zero_detections';
          if (Number.isFinite(data.inf_ms)) state.simYoloInfMs = data.inf_ms;
        } else {
          state.simYoloActive = false;
          state.simYoloDetections = null;
          state.simYoloReason = data?.reason || 'not_ready';
        }
      } catch {
        state.simYoloActive = false;
        state.simYoloDetections = null;
        state.simYoloReason = 'network_error';
      } finally {
        simYoloInFlight = false;
      }
    },
    'image/jpeg',
    0.8,
  );
}

let lastBrowserEstopPressed = false;

function readSimGamepadInput() {
  if (state.simGamepad) {
    return {
      lx: state.simGamepad.lx || 0,
      ly: state.simGamepad.ly || 0,
      rx: state.simGamepad.rx || 0,
      ry: state.simGamepad.ry || 0,
      estopPressed: Boolean(state.simGamepad.estop_pressed),
    };
  }
  const pads = typeof navigator.getGamepads === 'function' ? navigator.getGamepads() : null;
  if (!pads) return null;
  for (const pad of pads) {
    if (!pad || !pad.connected || !pad.axes || pad.axes.length < 4) continue;
    const dz = (v) => (Math.abs(v) < 0.08 ? 0 : v);
    const estopNow = Boolean(pad.buttons?.[1]?.pressed);
    const estopEdge = estopNow && !lastBrowserEstopPressed;
    lastBrowserEstopPressed = estopNow;
    return {
      lx: dz(pad.axes[0]),
      ly: dz(pad.axes[1]),
      rx: dz(pad.axes[2]),
      ry: dz(pad.axes[3]),
      estopPressed: estopEdge,
    };
  }
  lastBrowserEstopPressed = false;
  return null;
}

function loop(now) {
  const dtMs = Math.max(4, Math.min(50, now - lastFrameTs));
  lastFrameTs = now;
  const dtSec = dtMs / 1000;
  state.fpsSmooth = state.fpsSmooth * 0.9 + (1000 / dtMs) * 0.1;

  if (state.operatingMode === 'simulator') {
    if (simulator3d?.available) {
      try { simulator3d.render(state.simState); } catch { simulator3d.available = false; state.isTracking = false; showToast('3D görüntü kesildi; takip durduruldu.'); }
    } else {
      if (state.isTracking || state.simRthActive) showToast('3D görüntü kullanılamıyor; simülasyon kontrolü durduruldu.');
      state.isTracking = false;
      state.simRthActive = false;
  state.simYoloLockedId = null;
    }
    updateSimulationYolo(now);
    updateSimulationController(now);
    updateSimulationRth(now);
    const gp = readSimGamepadInput();
    if (gp?.estopPressed) {
      handleEmergencyStop();
    } else if (gp) {
      const stickMoved =
        Math.abs(gp.lx) > 0.12 ||
        Math.abs(gp.ly) > 0.12 ||
        Math.abs(gp.rx) > 0.12 ||
        Math.abs(gp.ry) > 0.12;
      if (stickMoved && (state.isTracking || state.preApproachActive || state.simRthActive || state.flightMode !== 'Manual')) {
        state.isTracking = false;
        state.preApproachActive = false;
        toggleSimRth(true);
        setFlightModeUi('Manual', false);
        syncTrackingButtonUi();
        showToast('Kumanda müdahalesi: Manuel kontrole geçildi');
      }
      if (state.flightMode === 'Manual') {
        state.simState.manualStickOverride = { leftX: gp.lx, leftY: -gp.ly, rightX: gp.rx, rightY: -gp.ry };
      }
    } else if ((dragCtx.type === 'left_stick' || dragCtx.type === 'right_stick') && (state.isTracking || state.preApproachActive || state.simRthActive)) {
      state.isTracking = false;
      state.preApproachActive = false;
      toggleSimRth(true);
      setFlightModeUi('Manual', false);
      syncTrackingButtonUi();
      showToast('Sanal kol müdahalesi: Manuel kontrole geçildi');
    } else if (state.flightMode === 'Manual' && !dragCtx.type) {
      state.simState.manualStickOverride = null;
    }
    const simRthStick = (state.simRthActive && simRthData && now - simRthResultAt < 400)
      ? {
          yaw: Number(simRthData.yaw_cmd) || 0,
          pitch: Number(simRthData.pitch_cmd) || 0,
          roll: Number(simRthData.roll_cmd) || 0,
          throttle: Number(simRthData.throttle_cmd) || 0,
        }
      : null;
    const params = {
      flightMode: state.flightMode,
      profile: state.profile,
      maxSpeedPct: state.maxSpeedPct,
      followDistanceMultiplier: state.followDistanceMultiplier,
      orbitDirection: state.orbitDirection,
      orbitSpeedPct: state.orbitSpeedPct,
      isTracking: state.isTracking,
      preApproachActive: state.preApproachActive,
      allowedClasses: state.allowedClasses,
      scenario: state.simScenario,
      windMode: state.simWindMode,
      simRthActive: state.simRthActive,
      simRthState: simRthData?.state || null,
      realisticLink: true,
      lockedTrackId: state.simYoloLockedId ?? null,
      externalDetections: state.simYoloActive ? state.simYoloDetections : null,
      externalControl: simRthStick || (state.isTracking && state.simState.trackState === 'LOCKED' && now - simPdOutputAt < 250 && simPdOutput) || { yaw: 0, pitch: 0, roll: 0, throttle: 0 },
    };

    const { nextState, preApproachCompleted } = stepSimulator(
      state.simState,
      params,
      state.keys,
      dtSec,
      state.targetDragging,
    );
    if (state.simYoloActive && Number.isFinite(state.simYoloInfMs)) {
      nextState.yoloInfMs = state.simYoloInfMs;
    }
    state.simState = nextState;
    if (preApproachCompleted) state.preApproachActive = false;
    if (nextState.batteryPct < 15 && !simLowBatteryAlerted) {
      simLowBatteryAlerted = true;
      showToast('Kritik Düşük Batarya (<%15) — İniş veya RTH başlatın!');
    } else if (nextState.batteryPct >= 20) {
      simLowBatteryAlerted = false;
    }
    if (state.simRthActive && nextState.simRthState === 'COMPLETE') {
      state.simRthActive = false;
  state.simYoloLockedId = null;
      showToast('Simüle RTH tamamlandı');
    }

    const lOut = stickToPixelOffset(nextState.yaw, nextState.throttle, state.calibration.left);
    const rOut = stickToPixelOffset(nextState.roll, nextState.pitch, state.calibration.right);

    if ((state.isTracking || state.blackboxManualRecording || state.simRthActive) && now - lastBlackboxPushTs >= 16.0) {
      lastBlackboxPushTs = now;
      blackbox.push({
        timestamp_ms: Date.now(),
        dt_ms: dtMs,
        flight_mode: state.flightMode,
        track_state: nextState.trackState,
        err_x: nextState.errX,
        err_dist: nextState.errDist,
        post_slew_yaw: nextState.yaw,
        post_slew_pitch: nextState.pitch,
        post_slew_roll: nextState.roll,
        post_slew_throttle: nextState.throttle,
        cmd_jerk: nextState.cmdJerk,
        adb_left_x: lOut.dx,
        adb_left_y: lOut.dy,
        adb_right_x: rOut.dx,
        adb_right_y: rOut.dy,
        bookmark: false,
        environment: 'simulator',
        profile: state.profile || 'CINEMATIC',
        scenario: state.simScenario || 'default',
        wind_mode: state.simWindMode || 'off',
        detector: nextState.activeDetector || (state.simYoloActive ? 'YOLOv8' : '3D-Fallback'),
      });
    }
  } else {

  }

  const isSim = state.operatingMode === 'simulator';
  const trackState = isSim ? state.simState.trackState : state.liveTrackState;
  const errX = isSim ? state.simState.errX : state.liveErrX;
  const errDist = isSim ? state.simState.errDist : state.liveErrDist;
  const leftStick = isSim
    ? stickToPixelOffset(state.simState.yaw, state.simState.throttle, state.calibration.left)
    : state.liveLeftStick;
  const rightStick = isSim
    ? stickToPixelOffset(state.simState.roll, state.simState.pitch, state.calibration.right)
    : state.liveRightStick;

  const estopActive = isSim
    ? now < (state.simState.emergencyUntilMs || 0)
    : Boolean(state.liveEstopLatched);
  let flightStatusKey = 'HOVER';
  let flightStatusLabel = 'HOVER';
  if (estopActive) {
    flightStatusKey = 'ESTOP';
    flightStatusLabel = 'ACİL HOVER';
  } else if (state.flightMode === 'Manual') {
    flightStatusKey = 'MANUAL';
    flightStatusLabel = 'MANUEL';
  } else if (state.isTracking && state.flightMode === 'Circle') {
    flightStatusKey = 'CIRCLE';
    flightStatusLabel = `CIRCLE ${state.orbitDirection < 0 ? '↺' : '↻'}`;
  } else if (state.isTracking && state.flightMode === 'Follow') {
    flightStatusKey = 'FOLLOW';
    flightStatusLabel = 'FOLLOW';
  }

  renderHudCanvas(canvas, ctx, {
    operatingMode: state.operatingMode,
    viewMode: state.viewMode,
    hideBoxesInHud: state.viewMode === 'scene',
    suppressWaitingBackdrop: state.viewMode === 'scene' || (now < mjpegWarmupUntilMs),
    cropGuideVisible,
    sceneCamera: scenePrefs,
    hudZoneDraft,
    inspectorOpen: state.inspectorOpen,
    simState: state.simState,
    sim3dCanvas: simulator3d?.available ? simulator3d.canvas : null,
    simYoloActive: state.simYoloActive,
    simYoloDetections: state.simYoloDetections,
    allowedClasses: state.allowedClasses,
    liveImg: state.liveImg,
    mjpegImg: state.mjpegImg,
    mjpegReady: state.mjpegReady,
    liveDetections: state.liveDetections,
    liveLockedId: state.liveLockedId,
    livePilotCandidateBbox: state.livePilotCandidateBbox,
    liveRthCandidate: state.liveRthCandidate,
    liveBbox: state.liveBbox,
    liveEmaBbox: state.liveEmaBbox,
    liveKalmanPred: state.liveKalmanPred,
    trackState,
    flightStatusKey,
    flightStatusLabel,
    errX,
    errDist,
    leftStick,
    rightStick,
    calibration: state.calibration,
    calibrationPickMode: state.calibrationPickMode,
  });

  if (sceneViewCtrl && state.viewMode !== 'live' && !document.hidden) {
    const fw = isSim ? VIEWPORT_WIDTH : (state.liveFrameW || VIEWPORT_WIDTH);
    const fh = isSim ? VIEWPORT_HEIGHT : (state.liveFrameH || VIEWPORT_HEIGHT);
    const dets = isSim
      ? (state.simDetectorMode !== '3d_only' && state.simYoloActive && Array.isArray(state.simYoloDetections)
          ? state.simYoloDetections
          : (state.simState.targets || []).filter((t) => t.bbox && !t.occluded).map((t) => ({ track_id: t.id === 'person_1' ? 1 : t.id === 'person_2' ? 2 : 3, className: t.className, bbox: [t.bbox.x1, t.bbox.y1, t.bbox.x2, t.bbox.y2] })))
      : (state.liveDetections || []).map((d) => ({ track_id: d.track_id, label: d.label, conf: d.conf, bbox: [d.box.x1 * (fw / VIEWPORT_WIDTH), d.box.y1 * (fh / VIEWPORT_HEIGHT), d.box.x2 * (fw / VIEWPORT_WIDTH), d.box.y2 * (fh / VIEWPORT_HEIGHT)] }));
    sceneViewCtrl.updateAndRender(dets, fw, fh, scenePrefs, {
      nowMs: now,
      dtSec,
      lockedTrackId: isSim ? null : state.liveLockedId,
      lockedBox: isSim ? (state.simState.emaBbox || state.simState.rawBbox) : null,
      inspectorOpen: state.inspectorOpen,
      videoRect: computeHudTransform(window.innerWidth, window.innerHeight, state.inspectorOpen),
      dronePitchDeg: isSim ? (state.simState.dronePitchDeg || 0) : ((state.liveRightStick?.y || 0) * 18),
      droneRollDeg: isSim ? (state.simState.droneRollDeg || 0) : ((state.liveRightStick?.x || 0) * 18),
      stickYaw: isSim ? (state.simState.yaw || 0) : (state.liveLeftStick?.x || 0),
      stickPitch: isSim ? (state.simState.pitch || 0) : (state.liveRightStick?.y || 0),
      stickRoll: isSim ? (state.simState.roll || 0) : (state.liveRightStick?.x || 0),
      stickThrottle: isSim ? (state.simState.throttle || 0) : (state.liveLeftStick?.y || 0),
      landmarks: WORLD_LANDMARKS,
      dronePos: isSim ? state.simState.dronePos : null,
      droneYawRad: isSim ? state.simState.droneYawRad : 0,
      showLandmarks: isSim && scenePrefs.showLandmarks,
    });
  }

  // Update DOM tabular HUD metrics at ~20 Hz to eliminate layout thrashing
  if (now - lastHudDomSyncTs >= 50) {
    lastHudDomSyncTs = now;
    document.body.dataset.trackState = trackState;
    if (flightStatusBadge) {
      flightStatusBadge.dataset.flightStatus = flightStatusKey;
      flightStatusBadge.textContent = flightStatusLabel;
    }
    trackStateBadge.dataset.state = trackState;
    trackStateBadge.textContent = trackState;

    const bat = isSim ? state.simState.batteryPct : state.liveBatteryPct;
    const alt = isSim ? state.simState.altitudeM : state.liveAltitudeM;
    const spd = isSim ? state.simState.speedMs : state.liveSpeedMs;
    const fps = isSim ? state.fpsSmooth : state.liveFps;
    const lat = isSim ? state.simState.yoloInfMs : state.liveWsMs || state.liveYoloMs;
    const jerk = isSim ? state.simState.cmdJerk : state.liveCmdJerk;

    hudBattery.textContent = Number.isFinite(bat) ? `%${Math.round(bat)}` : '—';
    hudAltitude.textContent = Number.isFinite(alt) ? `${alt.toFixed(1)} m` : '—';
    hudSpeed.textContent = Number.isFinite(spd) ? `${spd.toFixed(1)} m/s` : '—';
    hudFps.textContent = `${Math.round(fps)} FPS`;
    hudLatency.textContent = `${Math.round(lat)} ms`;
    hudCmdJerk.textContent = `jerk ${jerk.toFixed(2)}`;
    wsLatencyBadge.textContent = `Bağlantı: ${Math.round(state.liveWsMs)} ms`;

    dockErrX.textContent = errX >= 0 ? `+${errX.toFixed(3)}` : errX.toFixed(3);
    dockErrDist.textContent = errDist >= 0 ? `+${errDist.toFixed(3)}` : errDist.toFixed(3);
    if (dockDist3d && isSim) {
      dockDist3d.textContent = `${(state.simState.distance3dM ?? 0).toFixed(1)} m`;
    }
    if (dockDetectorEl && isSim) {
      if (state.simState.activeDetector === 'YOLOv8') {
        const ms = Number.isFinite(state.simYoloInfMs) ? ` (${Math.round(state.simYoloInfMs)} ms)` : '';
        dockDetectorEl.textContent = `YOLOv8${ms}`;
      } else if (state.wsStatus !== 'connected') {
        dockDetectorEl.textContent = 'YOLO: Sunucu yok';
      } else if (state.simYoloReason === 'model_not_ready') {
        dockDetectorEl.textContent = 'YOLO: Model yok';
      } else if (state.simYoloReason === 'simulation_interlock_required') {
        dockDetectorEl.textContent = 'YOLO: Simülasyon kilidi yok';
      } else if (state.simYoloActive) {
        dockDetectorEl.textContent = 'YOLO: Hedef yok';
      } else {
        dockDetectorEl.textContent = state.simYoloReason === '3d_unavailable' ? '3D kullanılamıyor' : 'YOLO: Bekleniyor';
      }
    }
    if (isSim) {
      syncRthUi({
        enabled: true,
        active: state.simRthActive,
        ready: true,
        pilot_capture_mode: false,
        pilot_locked: Boolean(state.simPilotLocked || simRthData?.pilot_locked),
        state: simRthData?.state || state.simState.simRthState,
        scan_step: simRthData?.scan_step || 0,
        total_steps: simRthData?.total_steps || 10,
        matched_corr: simRthData?.matched_corr || 0,
        selection_reason: simRthData?.selection_reason || '',
        pilot_confirmed: Boolean(simRthData?.pilot_confirmed),
        stop_reason: simRthData?.stop_reason || '',
        candidate_bbox: simRthData?.candidate_bbox || null,
      });
    }

    readoutLeftStick.textContent = `dx ${leftStick.dx >= 0 ? `+${leftStick.dx}` : leftStick.dx} · dy ${leftStick.dy >= 0 ? `+${leftStick.dy}` : leftStick.dy}`;
    readoutRightStick.textContent = `dx ${rightStick.dx >= 0 ? `+${rightStick.dx}` : rightStick.dx} · dy ${rightStick.dy >= 0 ? `+${rightStick.dy}` : rightStick.dy}`;

    if (state.simState.occlusionRemainingSec > 0) {
      labelOcclusionTest.textContent = `Engel Geçişi (${state.simState.occlusionRemainingSec.toFixed(1)}s)`;
    } else {
      labelOcclusionTest.textContent = 'Engel Arkası Testi';
    }
  }

  window.requestAnimationFrame(loop);
}

// Boot Live WS + MJPEG stream on startup (same-origin /ws & /video)

// Initialize segmented slider pills & boot RAF loop
let wasMobileViewport = window.innerWidth <= 640;
setInspectorOpen(!wasMobileViewport);

window.addEventListener('resize', () => {
  const isMobileNow = window.innerWidth <= 640;
  if (isMobileNow !== wasMobileViewport) {
    wasMobileViewport = isMobileNow;
    setInspectorOpen(!isMobileNow);
  }
  updateAllSegmentedSliders();
  sceneViewCtrl?.renderer?.resize();
});
let tabHoverSent = false;
function triggerTabCloseHover() {
  if (tabHoverSent) return;
  tabHoverSent = true;
  state.isTracking = false;
  state.preApproachActive = false;
  state.simRthActive = false;
  state.simYoloLockedId = null;
  if (state.wsStatus === 'connected') {
    try {
      wsClient.sendCommand('emergency_stop', {});
    } catch {}
  }
  try {
    navigator.sendBeacon?.('/api/emergency_hover', '{}');
  } catch {}
}

window.addEventListener('pagehide', triggerTabCloseHover);
window.addEventListener('beforeunload', triggerTabCloseHover);
window.addEventListener('pageshow', () => {
  tabHoverSent = false;
});

async function ensureSceneViewLoaded() {
  if (sceneViewCtrl || sceneViewLoading || sceneViewDisabled) return;
  sceneViewLoading = true;
  try {
    const mod = await import('./sceneview/index.js');
    if (!mod.SCENE_VIEW_ENABLED) {
      sceneViewDisabled = true;
      if (viewModeSegment) viewModeSegment.hidden = true;
      if (sceneViewPanel) sceneViewPanel.hidden = true;
      setViewMode('live');
      return;
    }
    sceneViewCtrl = await mod.createSceneViewController(sceneViewCanvas, {
      onWarning: (msg) => showToast(msg),
    });
    if (sceneViewCtrl) {
      sceneViewCtrl.renderer.setQuality(scenePrefs.quality);
      sceneViewCtrl.renderer.camPreset = scenePrefs.camPreset;
      sceneViewCtrl.renderer.setShowGrid(scenePrefs.showGrid);
      sceneViewCtrl.renderer.setMode(state.viewMode);
    }
  } catch (err) {
    console.warn('[SceneView] Yüklenemedi:', err);
  } finally {
    sceneViewLoading = false;
  }
}

function setViewMode(mode) {
  const prev = state.viewMode;
  const next = ['live', 'hybrid', 'scene'].includes(mode) ? mode : 'live';
  state.viewMode = next;
  scenePrefs.viewMode = next;
  saveScenePrefs();

  if (viewModeSegment) {
    viewModeSegment.querySelectorAll('.seg-btn').forEach((btn) => {
      const active = btn.getAttribute('data-view-mode') === next;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    positionSegmentedSlider(viewModeSegment, viewModeSlider);
  }

  if (sceneViewCanvas) sceneViewCanvas.hidden = next === 'live';
  if (hybridVideoDimmer) {
    hybridVideoDimmer.hidden = next !== 'hybrid';
    hybridVideoDimmer.style.background = `rgba(0, 0, 0, ${(100 - scenePrefs.hybridOpacity) / 100})`;
  }
  if (sceneEstimateBadge) sceneEstimateBadge.hidden = next === 'live';
  if (sceneClickHint) sceneClickHint.hidden = next !== 'scene';

  if (next === 'scene') {
    state.mjpegReady = false;
    state.mjpegImg.removeAttribute('src');
  } else if (prev === 'scene') {
    mjpegWarmupUntilMs = performance.now() + 1500;
    connectLiveWsAndVideo();
  }

  if (next !== 'live') {
    ensureSceneViewLoaded();
  }
  sceneViewCtrl?.renderer?.setMode(next);
}

viewModeSegment?.addEventListener('click', (e) => {
  const btn = /** @type {HTMLElement | null} */ (e.target)?.closest('.seg-btn');
  const m = btn?.getAttribute('data-view-mode');
  if (m) {
    setViewMode(m);
    btn.blur();
  }
});

(() => {
  const opIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-hybrid-opacity'));
  const opVal = document.getElementById('val-hybrid-opacity');
  const hIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-scene-height'));
  const pIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-scene-pitch'));
  const fIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-scene-focal'));
  const kIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-scene-k1'));
  const sIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-scene-sync'));
  const camSel = /** @type {HTMLSelectElement | null} */ (document.getElementById('select-scene-cam-preset'));
  const qSel = /** @type {HTMLSelectElement | null} */ (document.getElementById('select-scene-quality'));
  const gChk = /** @type {HTMLInputElement | null} */ (document.getElementById('chk-scene-grid'));
  const lChk = /** @type {HTMLInputElement | null} */ (document.getElementById('chk-scene-landmarks'));
  const cxIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-crop-x'));
  const cyIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-crop-y'));
  const cwIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-crop-w'));
  const chIn = /** @type {HTMLInputElement | null} */ (document.getElementById('input-crop-h'));
  const cgChk = /** @type {HTMLInputElement | null} */ (document.getElementById('chk-crop-guide'));
  const cntEl = document.getElementById('hud-zone-count');

  if (opIn) opIn.value = String(scenePrefs.hybridOpacity);
  if (opVal) opVal.textContent = `${scenePrefs.hybridOpacity}%`;
  if (hIn) hIn.value = String(scenePrefs.camHeightM);
  if (pIn) pIn.value = String(Math.round((scenePrefs.pitchRad * 180) / Math.PI));
  if (fIn) fIn.value = String(scenePrefs.focalPx);
  if (kIn) kIn.value = String(scenePrefs.k1);
  if (sIn) sIn.value = String(scenePrefs.syncOffsetMs);
  if (camSel) camSel.value = scenePrefs.camPreset;
  if (qSel) qSel.value = scenePrefs.quality;
  if (gChk) gChk.checked = Boolean(scenePrefs.showGrid);
  if (lChk) lChk.checked = Boolean(scenePrefs.showLandmarks);
  if (cxIn) cxIn.value = String(scenePrefs.cropRect.x);
  if (cyIn) cyIn.value = String(scenePrefs.cropRect.y);
  if (cwIn) cwIn.value = String(scenePrefs.cropRect.w);
  if (chIn) chIn.value = String(scenePrefs.cropRect.h);
  if (cntEl) cntEl.textContent = String(scenePrefs.hudExclusionZones.length);

  opIn?.addEventListener('input', () => {
    scenePrefs.hybridOpacity = clamp(Number(opIn.value) || 45, 0, 100);
    if (opVal) opVal.textContent = `${scenePrefs.hybridOpacity}%`;
    if (hybridVideoDimmer && state.viewMode === 'hybrid') {
      hybridVideoDimmer.style.background = `rgba(0, 0, 0, ${(100 - scenePrefs.hybridOpacity) / 100})`;
    }
    saveScenePrefs();
  });
  document.querySelectorAll('.scene-h-preset').forEach((btn) => {
    btn.addEventListener('click', () => {
      const v = Number(btn.getAttribute('data-height')) || 3.5;
      scenePrefs.camHeightM = v;
      if (hIn) hIn.value = String(v);
      saveScenePrefs();
      /** @type {HTMLElement} */ (btn).blur();
    });
  });
  hIn?.addEventListener('change', () => { scenePrefs.camHeightM = clamp(Number(hIn.value) || 3.5, 0.5, 60); saveScenePrefs(); });
  pIn?.addEventListener('change', () => { scenePrefs.pitchRad = (clamp(Number(pIn.value) || -19, -75, 20) * Math.PI) / 180; saveScenePrefs(); });
  fIn?.addEventListener('change', () => { scenePrefs.focalPx = clamp(Number(fIn.value) || 816, 240, 2000); saveScenePrefs(); });
  kIn?.addEventListener('change', () => { scenePrefs.k1 = clamp(Number(kIn.value) || 0, -0.5, 0.5); saveScenePrefs(); });
  sIn?.addEventListener('change', () => { scenePrefs.syncOffsetMs = clamp(Number(sIn.value) || 0, -500, 500); saveScenePrefs(); });
  camSel?.addEventListener('change', () => {
    scenePrefs.camPreset = camSel.value || 'medium';
    if (sceneViewCtrl) sceneViewCtrl.renderer.camPreset = scenePrefs.camPreset;
    saveScenePrefs();
    camSel.blur();
  });
  qSel?.addEventListener('change', () => {
    scenePrefs.quality = qSel.value || 'medium';
    sceneViewCtrl?.renderer?.setQuality(scenePrefs.quality);
    saveScenePrefs();
    qSel.blur();
  });
  gChk?.addEventListener('change', () => {
    scenePrefs.showGrid = gChk.checked;
    sceneViewCtrl?.renderer?.setShowGrid(scenePrefs.showGrid);
    saveScenePrefs();
  });
  lChk?.addEventListener('change', () => { scenePrefs.showLandmarks = lChk.checked; saveScenePrefs(); });
  const syncCrop = () => {
    scenePrefs.cropRect = {
      x: clamp(Number(cxIn?.value) || 0, 0, 0.8),
      y: clamp(Number(cyIn?.value) || 0, 0, 0.8),
      w: clamp(Number(cwIn?.value) || 1, 0.2, 1),
      h: clamp(Number(chIn?.value) || 1, 0.2, 1),
    };
    saveScenePrefs();
  };
  [cxIn, cyIn, cwIn, chIn].forEach((el) => el?.addEventListener('change', syncCrop));
  cgChk?.addEventListener('change', () => { cropGuideVisible = cgChk.checked; });
  document.getElementById('btn-draw-hud-zone')?.addEventListener('click', (ev) => {
    drawingHudZone = true;
    cropGuideVisible = true;
    if (cgChk) cgChk.checked = true;
    showToast('Video üzerinde dışlanacak HUD bölgesini sürükleyip çizin');
    /** @type {HTMLElement} */ (ev.currentTarget).blur();
  });
  document.getElementById('btn-clear-hud-zones')?.addEventListener('click', (ev) => {
    scenePrefs.hudExclusionZones = [];
    saveScenePrefs();
    if (cntEl) cntEl.textContent = '0';
    showToast('HUD dışlama bölgeleri temizlendi');
    /** @type {HTMLElement} */ (ev.currentTarget).blur();
  });
  window.__neoScenePerf = () => ({
    viewMode: state.viewMode,
    fpsSmooth: Number(state.fpsSmooth.toFixed(1)),
    sceneDrawCalls: sceneViewCtrl?.renderer?.drawCalls ?? 0,
  });
})();

setViewMode(state.viewMode);
syncConnectionUi();
syncTrackingButtonUi();
connectLiveWsAndVideo();
requestAnimationFrame(() => {
  updateAllSegmentedSliders();
  window.requestAnimationFrame(loop);
});
