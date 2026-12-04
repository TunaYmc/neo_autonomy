"""Main window with 33ms QTimer, async InferenceWorker (latest-frame-wins), and FSM."""

from __future__ import annotations

import ctypes
import json
import math
import sys
import threading
import time
from pathlib import Path
from typing import Optional, Tuple

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from config import AppConfig
from core.adb_bridge import ADBBridge
from core.blackbox import BlackBoxRecorder, BlackBoxSample
from core.dualsense_guard import DualSenseGuard
from core.health_guard import Alert, HealthGuard
from core.pd_controller import PDController, PDOutput
from core.rth_controller import RTHController
from core.scrcpy_manager import ScrcpyManager
from core.vision_tracker import TrackResult, VisionTracker
from ui.settings_dialog import SettingsDialog
from ui.video_canvas import VideoCanvas
from ui.wizard_panel import WizardPanel


class CaptureWorker:
    """Dedicated background thread for non-blocking live scrcpy capture (latest-frame-wins)."""

    def __init__(self, scrcpy: ScrcpyManager, target_fps: int = 60) -> None:
        self._scrcpy = scrcpy
        self._interval = 1.0 / max(15, int(target_fps))
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._latest_ok: bool = False
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_ts: float = 0.0
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="CaptureWorkerThread", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def get_latest_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        with self._lock:
            return (self._latest_ok, self._latest_frame)

    def get_latest_frame_with_ts(self) -> Tuple[bool, Optional[np.ndarray], float]:
        with self._lock:
            return (self._latest_ok, self._latest_frame, self._latest_frame_ts)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._scrcpy.is_running or self._scrcpy.is_demo_mode:
                with self._lock:
                    self._latest_ok = False
                    self._latest_frame = None
                    self._latest_frame_ts = 0.0
                self._stop_event.wait(0.03)
                continue

            t0 = time.perf_counter()
            ok, frame = self._scrcpy.read_frame()
            now_mono = time.monotonic()
            with self._lock:
                self._latest_ok = ok
                if ok and frame is not None:
                    self._latest_frame = frame
                    self._latest_frame_ts = now_mono
                elif not ok:
                    self._latest_frame = None
                    self._latest_frame_ts = 0.0
            elapsed = time.perf_counter() - t0
            wait_sec = self._interval - elapsed
            if wait_sec > 0.001:
                self._stop_event.wait(wait_sec)


class InferenceWorker:
    """Dedicated background thread for YOLO+ByteTrack using a single latest-frame slot."""

    def __init__(self, tracker: VisionTracker) -> None:
        self._tracker = tracker
        self._lock = threading.Lock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._pending_frame: Optional[np.ndarray] = None
        self._pending_frame_ts: float = 0.0
        self._latest_result: TrackResult = TrackResult(
            detections=[], locked_target=None, target_lost=False, missing_duration_sec=0.0
        )
        self._latest_latency_ms: float = 0.0
        self._latest_result_ts: float = 0.0
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="InferenceWorkerThread", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def submit_frame(self, frame: np.ndarray, frame_ts: float = 0.0) -> None:
        """Drop any previous unprocessed frame and store only the latest frame."""
        with self._lock:
            self._pending_frame = frame
            self._pending_frame_ts = frame_ts if frame_ts > 0.0 else time.monotonic()
        self._wake_event.set()

    def get_latest_result(self) -> Tuple[TrackResult, float, float]:
        """Return (latest_result, inference_latency_ms, result_monotonic_ts)."""
        with self._lock:
            return (self._latest_result, self._latest_latency_ms, self._latest_result_ts)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.wait(timeout=0.1)
            self._wake_event.clear()
            if self._stop_event.is_set():
                break

            with self._lock:
                frame = self._pending_frame
                frame_ts = self._pending_frame_ts
                self._pending_frame = None

            if frame is None or not self._tracker.models_ready:
                continue

            t0 = time.perf_counter()
            res = self._tracker.update(frame, frame_ts=frame_ts)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            done_ts = time.monotonic()
            with self._lock:
                self._latest_result = res
                self._latest_latency_ms = latency_ms
                self._latest_result_ts = done_ts


class HealthPollWorker:
    """Background 1 Hz hardware/ADB health poller so the 33ms UI timer never blocks."""

    def __init__(
        self,
        config: AppConfig,
        adb: ADBBridge,
        dualsense: DualSenseGuard,
        health: HealthGuard,
        tracker: VisionTracker,
    ) -> None:
        self._config = config
        self._adb = adb
        self._dualsense = dualsense
        self._health = health
        self._tracker = tracker

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._is_demo_mode = False
        self._is_flying = False
        self._is_streaming = False
        self._frame_w = 0
        self._frame_h = 0
        self._adb_probed = False
        self._rot_poll_counter = 0
        self._last_logged_dev_state: Optional[str] = None

        self._latest_status: Tuple[bool, bool, bool, bool, str, bool] = (
            False,
            False,
            False,
            False,
            tracker.device,
            False,
        )
        self._latest_alert: Alert = Alert("warning", "Görüntü Bekleniyor", "scrcpy akışı henüz başlamadı.")

    def set_context(
        self,
        is_demo: bool,
        is_flying: bool,
        frame_w: int,
        frame_h: int,
        is_streaming: bool = False,
    ) -> None:
        with self._lock:
            self._is_demo_mode = is_demo
            self._is_flying = is_flying
            self._is_streaming = is_streaming
            self._frame_w = frame_w
            self._frame_h = frame_h

    def get_latest(self) -> Tuple[Tuple[bool, bool, bool, bool, str, bool], Alert]:
        with self._lock:
            return (self._latest_status, self._latest_alert)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="HealthPollThread", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                demo = self._is_demo_mode
                flying = self._is_flying
                streaming = self._is_streaming
                fw = self._frame_w
                fh = self._frame_h

            if demo:
                dev_state = "none"
                phone_ok = False
            else:
                dev_state = self._adb.get_device_state(self._adb.device_serial)
                if dev_state != self._last_logged_dev_state:
                    self._last_logged_dev_state = dev_state
                    print(f"[ADB] Cihaz durumu: {dev_state}")
                phone_ok = dev_state == "device"
                if not phone_ok:
                    self._adb_probed = False
                elif phone_ok:
                    # Publish phone_ok immediately so scrcpy starts without waiting for ADB control bridge
                    with self._lock:
                        self._latest_status = (
                            True,
                            self._dualsense.is_connected(),
                            False,
                            self._health.is_landscape(fw, fh),
                            self._tracker.device,
                            self._adb.supports_dual_touch,
                        )
                    if not self._adb_probed:
                        self._adb.query_screen_size()
                        self._adb.query_screen_rotation()
                        if self._adb.touch_device is None:
                            self._adb.query_touch_device()
                        self._adb_probed = True
                    else:
                        self._rot_poll_counter += 1
                        if self._rot_poll_counter % 3 == 0:
                            self._adb.query_screen_rotation()
                    if not self._adb.supports_dual_touch:
                        self._adb.start_scrcpy_control_bridge()
            ds_ok = self._dualsense.is_connected()
            landscape_ok = self._health.is_landscape(fw, fh)
            dual_touch = self._adb.supports_dual_touch
            status = (phone_ok or demo, ds_ok, demo, landscape_ok, self._tracker.device, dual_touch)

            alert = self._health.evaluate_device_health(
                device_state=dev_state,
                is_demo_mode=demo,
                is_flying=flying,
                frame_w=fw,
                frame_h=fh,
                is_streaming=streaming,
            )
            with self._lock:
                self._latest_status = status
                self._latest_alert = alert

            self._stop_event.wait(self._config.health_poll_interval_sec)


class MainWindow(QMainWindow):
    """Top-level Apple Pro / Linear Dark command center window."""

    thread_error_occurred = Signal(str)
    watchdog_triggered = Signal(str, str)

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        super().__init__()
        self.config = config or AppConfig()
        self.setWindowTitle("DJI Neo Autonomy")
        self.resize(1380, 820)

        self.adb = ADBBridge(device_serial=self.config.adb_device_serial)
        self.scrcpy = ScrcpyManager(
            window_title=self.config.scrcpy_window_title,
            max_size=self.config.scrcpy_max_size,
            bitrate=self.config.scrcpy_bitrate,
            max_fps=self.config.scrcpy_max_fps,
            bounds_cache_sec=self.config.scrcpy_bounds_cache_sec,
            device_serial=self.config.adb_device_serial,
        )
        self.tracker = VisionTracker(self.config, load_model=False)
        self._model_load_error: Optional[str] = None
        self._model_load_thread: Optional[threading.Thread] = None
        self.pd = PDController(self.config)
        self.health = HealthGuard(self.config)
        self.dualsense = DualSenseGuard(
            on_manual_sticks=self._on_dualsense_manual_sticks,
            deadzone=self.config.dualsense_deadzone,
            poll_hz=self.config.dualsense_poll_hz,
            triangle_button_index=self.config.dualsense_triangle_button,
            bookmark_debounce_sec=self.config.dualsense_bookmark_debounce_sec,
            estop_button_index=self.config.dualsense_estop_button,
            pilot_save_button_index=self.config.dualsense_pilot_save_button,
            rth_button_index=self.config.dualsense_rth_button,
            rth_hold_sec=self.config.dualsense_rth_hold_sec,
        )
        self.rth = RTHController(self.config)
        self.blackbox = BlackBoxRecorder(self.config)
        self._bb_stop_thread: Optional[threading.Thread] = None
        self._prev_cmd_tuple: Tuple[float, float, float] = (0.0, 0.0, 0.0)

        self._step: int = 1
        self._flight_mode: str = "FOLLOW"
        self._is_tracking: bool = False
        self._calibrating_side: Optional[str] = None
        self._joystick_center: Optional[Tuple[float, float]] = None
        self._left_joystick_center: Optional[Tuple[float, float]] = None
        self._left_radius_px: int = self.config.joystick_max_radius_px
        self._right_radius_px: int = self.config.joystick_max_radius_px
        self._has_custom_radii: bool = False
        self._loading_profile: bool = False
        self._left_center_ratio: Optional[Tuple[float, float]] = None
        self._right_center_ratio: Optional[Tuple[float, float]] = None
        self._left_radius_ratio: Optional[float] = None
        self._right_radius_ratio: Optional[float] = None
        self._flight_profile: str = "BALANCED"
        self._follow_distance_pct: int = self.config.follow_distance_pct_default
        self._max_speed_pct: int = int(self.config.safe_mode_speed_limit * 100)
        self._last_frame_w: int = 0
        self._last_frame_h: int = 0
        self._scrcpy_started: bool = False
        self._last_tick_ts: float = time.perf_counter()
        self._fps_smooth: float = 0.0
        self._last_track_seq: int = 0
        self._last_inf_frame_ts: float = 0.0
        self._ego_motion_ema_px: float = 0.0
        self._was_coasting: bool = False
        self._yaw_search_active: bool = False
        self._yaw_search_start_ts: float = 0.0
        self._yaw_search_dir: int = 1
        self._last_err_x_sign: int = 1
        self._rth_enabled: bool = bool(self.config.rth_enabled)
        self._rth_active: bool = False
        self._rth_last_inf_ts: float = 0.0
        self._rth_last_seq: int = 0
        self._rth_fps: float = 0.0
        self._rth_last_corr: float = 0.0
        self._rth_last_stop_reason: str = ""
        self._pilot_capture_mode: bool = False
        self._safe_mode_enabled: bool = bool(self.config.safe_mode_enabled_default)

        self._build_ui()
        for btn in (self.demo_btn, self.settings_btn, self.estop_btn):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._wire_signals()
        self.thread_error_occurred.connect(self._on_thread_error)
        self.watchdog_triggered.connect(self._on_watchdog_triggered)
        self.wizard.set_status_dots(False, False, False, self.tracker.device)

        self._ui_heartbeat_ts: float = time.monotonic()
        self._watchdog_stop_event = threading.Event()
        # Monitors 16ms UI tick stalls while tracking (not a hard process-crash protection)
        self._watchdog_thread = threading.Thread(
            target=self._ui_watchdog_loop, name="UIWatchdogThread", daemon=True
        )
        self._watchdog_thread.start()

        self.capture_worker = CaptureWorker(self.scrcpy, target_fps=self.config.target_fps)
        self.inference_worker = InferenceWorker(self.tracker)
        self.health_worker = HealthPollWorker(
            self.config, self.adb, self.dualsense, self.health, self.tracker
        )

        self._load_calibration_profile()

        self.dualsense.start()
        self.capture_worker.start()
        self.inference_worker.start()
        self.health_worker.start()
        self._start_model_loader_async()

        # Exactly 2 persistent QTimers in __init__: ui_timer (16ms / 60Hz) & status_timer (1000ms)
        self.ui_timer = QTimer(self)
        self.ui_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.ui_timer.setInterval(self.config.ui_timer_interval_ms)
        self.ui_timer.timeout.connect(self._on_frame_tick)
        self.ui_timer.start()

        self.status_timer = QTimer(self)
        self.status_timer.setInterval(1000)
        self.status_timer.timeout.connect(self._on_status_tick)
        self.status_timer.start()

    @property
    def _autonomy_active(self) -> bool:
        return self._is_tracking or self._rth_active

    def _start_model_loader_async(self) -> None:
        """Download/load YOLO weights in the background so the UI opens immediately."""
        if self._model_load_thread is not None and self._model_load_thread.is_alive():
            return

        def _load_and_warmup() -> None:
            try:
                self.tracker.load_model()
                self._model_load_error = None
                self.tracker.warmup_models_async()
            except Exception as exc:
                self._model_load_error = str(exc)
                self.thread_error_occurred.emit(
                    f"AI modeli indirilemedi veya yüklenemedi: {exc}"
                )

        self._model_load_thread = threading.Thread(
            target=_load_and_warmup, name="ModelLoadThread", daemon=True
        )
        self._model_load_thread.start()

    @staticmethod
    def get_win_user_handle_count() -> Optional[int]:
        """Return active Windows USER handle count via GetGuiResources(GR_USEROBJECTS=1)."""
        if sys.platform != "win32":
            return None
        try:
            from ctypes import wintypes

            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            u32 = ctypes.windll.user32  # type: ignore[attr-defined]
            k32.GetCurrentProcess.argtypes = []
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            u32.GetGuiResources.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            u32.GetGuiResources.restype = wintypes.DWORD
            proc = k32.GetCurrentProcess()
            return int(u32.GetGuiResources(proc, 1))
        except Exception:
            return None

    def _build_ui(self) -> None:
        central = QWidget(self)
        central.setStyleSheet(
            'background: #0D0E11; font-family: -apple-system, "SF Pro Text", "Segoe UI", Inter, sans-serif;'
        )
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(12, 10, 12, 12)
        main_layout.setSpacing(10)

        # --- Top Bar ---
        top_bar = QHBoxLayout()
        top_bar.setSpacing(12)

        self.demo_btn = QPushButton("Demo Video / Görsel")
        self.demo_btn.setStyleSheet(
            "QPushButton { background: #1F2229; color: #F5F5F7; "
            "border: 1px solid rgba(255,255,255,0.08); border-radius: 7px; "
            "padding: 6px 12px; font-size: 12px; font-weight: 500; }"
            "QPushButton:hover { background: #282C35; }"
        )
        self.demo_btn.clicked.connect(self._on_open_demo_video)
        top_bar.addWidget(self.demo_btn)

        self.settings_btn = QPushButton("⚙ Ayarlar")
        self.settings_btn.setStyleSheet(
            "QPushButton { background: #1F2229; color: #F5F5F7; "
            "border: 1px solid rgba(255,255,255,0.08); border-radius: 7px; "
            "padding: 6px 12px; font-size: 12px; font-weight: 500; }"
            "QPushButton:hover { background: #282C35; }"
        )
        self.settings_btn.clicked.connect(self._open_settings_dialog)
        top_bar.addWidget(self.settings_btn)
        top_bar.addStretch(1)

        self.fps_lbl = QLabel("0.0 FPS")
        self.fps_lbl.setStyleSheet(
            'font-family: Menlo, Consolas, "JetBrains Mono", monospace; color: #A1A1AA; font-size: 12px;'
        )
        self.latency_lbl = QLabel("0.0 ms")
        self.latency_lbl.setStyleSheet(
            'font-family: Menlo, Consolas, "JetBrains Mono", monospace; color: #A1A1AA; font-size: 12px;'
        )
        top_bar.addWidget(self.fps_lbl)
        top_bar.addWidget(self.latency_lbl)
        main_layout.addLayout(top_bar)

        # --- Center Split: 68% Minimal Video HUD / 32% Bento Panel ---
        body_layout = QHBoxLayout()
        body_layout.setSpacing(10)

        self.canvas = VideoCanvas(self.config)
        self.wizard = WizardPanel(self.config)

        body_layout.addWidget(self.canvas, stretch=68)
        body_layout.addWidget(self.wizard, stretch=32)
        main_layout.addLayout(body_layout, stretch=1)

        # --- Bottom Emergency Hover Bar ---
        self.estop_btn = QPushButton("Acil Durdur / Hover (ESC)")
        self.estop_btn.setMinimumHeight(40)
        self.estop_btn.setStyleSheet(
            "QPushButton { background: rgba(255, 69, 58, 0.16); color: #FF453A; "
            "border: 1px solid rgba(255, 69, 58, 0.45); border-radius: 8px; "
            "font-size: 13px; font-weight: 600; }"
            "QPushButton:hover { background: #FF453A; color: #FFFFFF; }"
        )
        self.estop_btn.clicked.connect(self.emergency_stop)
        main_layout.addWidget(self.estop_btn)

    def _wire_signals(self) -> None:
        self.canvas.canvas_clicked.connect(self._on_canvas_clicked)
        self.canvas.canvas_roi_selected.connect(self._on_canvas_roi_selected)
        self.canvas.joystick_radius_changed.connect(self._on_joystick_radius_changed)
        self.wizard.joystick_radius_changed.connect(self._on_joystick_radius_changed)
        self.wizard.calibrate_side_requested.connect(self._on_calibrate_side_requested)
        self.wizard.recalibrate_requested.connect(self._on_recalibrate)
        self.wizard.toggle_tracking_requested.connect(self._toggle_tracking)
        self.wizard.flight_mode_changed.connect(self._on_flight_mode_changed)
        self.wizard.orbit_params_changed.connect(self._on_orbit_params_changed)
        self.wizard.flight_profile_changed.connect(self._on_flight_profile_changed)
        self.wizard.follow_distance_changed.connect(self._on_follow_distance_changed)
        self.wizard.max_speed_changed.connect(self._on_max_speed_changed)
        self.wizard.rth_enabled_changed.connect(self._on_rth_enabled_changed)
        self.wizard.pilot_capture_mode_changed.connect(self._on_pilot_capture_mode_changed)
        self.wizard.pilot_save_requested.connect(self._on_pilot_save_requested)
        self.wizard.pilot_reset_requested.connect(self._on_pilot_reset_requested)
        self.wizard.rth_toggle_requested.connect(self._toggle_rth)

        self._sc_toggle_tracking = QShortcut(
            QKeySequence(self.config.key_toggle_tracking), self, self._toggle_tracking
        )
        self._sc_estop = QShortcut(
            QKeySequence(self.config.key_emergency_stop), self, self.emergency_stop
        )
        self._sc_estop.setContext(Qt.ShortcutContext.ApplicationShortcut)
        self._sc_bookmark = QShortcut(
            QKeySequence(self.config.key_blackbox_bookmark),
            self,
            lambda: self._trigger_manual_bookmark(f"Klavye {self.config.key_blackbox_bookmark} tusu"),
        )
        self._sc_rth = QShortcut(
            QKeySequence(self.config.key_rth_toggle), self, self._toggle_rth
        )
        self._apply_keybindings()

    # ------------------------------------------------------------------
    # Persistent Calibration Profile (calibration_profile.json)
    # ------------------------------------------------------------------
    def _profile_path(self) -> Path:
        return Path(__file__).resolve().parent.parent / self.config.calibration_profile_path

    def _load_calibration_profile(self) -> None:
        path = self._profile_path()
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(data, dict):
            return

        self._loading_profile = True
        try:
            try:
                left_rad = int(data.get("left_radius", self.config.joystick_max_radius_px))
                right_rad = int(data.get("right_radius", self.config.joystick_max_radius_px))
            except (ValueError, TypeError):
                left_rad = self.config.joystick_max_radius_px
                right_rad = self.config.joystick_max_radius_px
            if "left_radius" in data or "right_radius" in data:
                self._has_custom_radii = True
            self._apply_radii(left_rad, right_rad, save=False)

            lcr = data.get("left_center_ratio")
            rcr = data.get("right_center_ratio")
            if isinstance(lcr, list) and len(lcr) == 2:
                try:
                    self._left_center_ratio = (float(lcr[0]), float(lcr[1]))
                except (ValueError, TypeError):
                    self._left_center_ratio = None
            if isinstance(rcr, list) and len(rcr) == 2:
                try:
                    self._right_center_ratio = (float(rcr[0]), float(rcr[1]))
                except (ValueError, TypeError):
                    self._right_center_ratio = None
            for attr, key in (("_left_radius_ratio", "left_radius_ratio"), ("_right_radius_ratio", "right_radius_ratio")):
                val = data.get(key)
                if isinstance(val, (int, float)) and float(val) > 0.0:
                    setattr(self, attr, float(val))

            lc = data.get("left_center")
            rc = data.get("right_center")
            if isinstance(lc, list) and len(lc) == 2 and self._left_center_ratio is None:
                try:
                    self._left_joystick_center = (float(lc[0]), float(lc[1]))
                    self.canvas.set_left_joystick_center(self._left_joystick_center)
                except (ValueError, TypeError):
                    pass
            if isinstance(rc, list) and len(rc) == 2 and self._right_center_ratio is None:
                try:
                    self._joystick_center = (float(rc[0]), float(rc[1]))
                    self.canvas.set_joystick_center(self._joystick_center)
                except (ValueError, TypeError):
                    pass

            profile = str(data.get("flight_profile", "BALANCED"))
            try:
                dist_pct = int(data.get("follow_distance_pct", self.config.follow_distance_pct_default))
            except (ValueError, TypeError):
                dist_pct = self.config.follow_distance_pct_default
            try:
                speed_pct = int(data.get("max_speed_pct", int(self.config.safe_mode_speed_limit * 100)))
            except (ValueError, TypeError):
                speed_pct = int(self.config.safe_mode_speed_limit * 100)
            self._flight_profile = profile
            self._follow_distance_pct = dist_pct
            self._max_speed_pct = speed_pct
            self.wizard.apply_saved_flight_settings(profile, dist_pct, speed_pct)
            self._on_flight_profile_changed(profile, save=False)
            self.pd.set_speed_limit(speed_pct / 100.0)
            adv = data.get("advanced_settings")
            if isinstance(adv, dict):
                self._apply_settings_dict(adv, save=False)
        finally:
            self._loading_profile = False

    def _save_calibration_profile(self) -> None:
        if self._loading_profile:
            return
        if self._last_frame_w > 0 and self._last_frame_h > 0:
            if self._left_joystick_center is not None:
                self._left_center_ratio = (
                    self._left_joystick_center[0] / float(self._last_frame_w),
                    self._left_joystick_center[1] / float(self._last_frame_h),
                )
            if self._joystick_center is not None:
                self._right_center_ratio = (
                    self._joystick_center[0] / float(self._last_frame_w),
                    self._joystick_center[1] / float(self._last_frame_h),
                )
            self._left_radius_ratio = self._left_radius_px / float(self._last_frame_h)
            self._right_radius_ratio = self._right_radius_px / float(self._last_frame_h)
        payload = {
            "left_center": list(self._left_joystick_center)
            if self._left_joystick_center is not None
            else None,
            "right_center": list(self._joystick_center)
            if self._joystick_center is not None
            else None,
            "left_center_ratio": list(self._left_center_ratio)
            if self._left_center_ratio is not None
            else None,
            "right_center_ratio": list(self._right_center_ratio)
            if self._right_center_ratio is not None
            else None,
            "left_radius": self._left_radius_px,
            "right_radius": self._right_radius_px,
            "left_radius_ratio": self._left_radius_ratio,
            "right_radius_ratio": self._right_radius_ratio,
            "flight_profile": self._flight_profile,
            "follow_distance_pct": self._follow_distance_pct,
            "max_speed_pct": self._max_speed_pct,
            "advanced_settings": self._collect_settings_dict(),
        }
        try:
            self._profile_path().write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
        except OSError:
            pass

    @staticmethod
    def _clamp_frame_touch(
        x: float, y: float, fw: int, fh: int, margin: float = 10.0
    ) -> Tuple[float, float]:
        """Keep virtual touch targets at least 10 px inside the frame edges."""
        if fw <= 20 or fh <= 20:
            return (float(x), float(y))
        return (
            max(margin, min(float(fw - 1) - margin, float(x))),
            max(margin, min(float(fh - 1) - margin, float(y))),
        )

    def _apply_radii(self, left_rad: int, right_rad: int, save: bool = True) -> None:
        lo = self.config.min_joystick_radius_px
        hi = self.config.max_joystick_radius_px_limit
        left_rad = max(lo, min(hi, int(left_rad)))
        right_rad = max(lo, min(hi, int(right_rad)))
        self._left_radius_px = left_rad
        self._right_radius_px = right_rad
        self.pd.set_joystick_radii(left_rad, right_rad)
        self.canvas.set_joystick_radii(left_rad, right_rad)
        self.wizard.set_joystick_radii(left_rad, right_rad)
        if save:
            self._save_calibration_profile()

    def _on_joystick_radius_changed(self, side: str, new_radius: int) -> None:
        if side == "LEFT" and not (self.scrcpy.is_demo_mode or self.adb.supports_dual_touch):
            return
        self._has_custom_radii = True
        if side == "LEFT":
            if self._last_frame_h > 0:
                self._left_radius_ratio = new_radius / float(self._last_frame_h)
            self._apply_radii(new_radius, self._right_radius_px, save=True)
        else:
            if self._last_frame_h > 0:
                self._right_radius_ratio = new_radius / float(self._last_frame_h)
            self._apply_radii(self._left_radius_px, new_radius, save=True)

    def _sync_default_joystick_geometry(self, fw: int, fh: int) -> None:
        """Auto-align Left/Right joystick rings to Nothing Phone 3 DJI Fly ratios."""
        if fw <= 0 or fh <= 0 or fh > fw:
            return
        left_def, right_def = ADBBridge.get_normalized_joystick_centers(fw, fh)
        if self._left_center_ratio is not None:
            left_def = (self._left_center_ratio[0] * fw, self._left_center_ratio[1] * fh)
        if self._right_center_ratio is not None:
            right_def = (self._right_center_ratio[0] * fw, self._right_center_ratio[1] * fh)
        if self._left_joystick_center is None or self._left_center_ratio is not None:
            self._left_joystick_center = left_def
            self.canvas.set_left_joystick_center(left_def)
        if self._joystick_center is None or self._right_center_ratio is not None:
            self._joystick_center = right_def
            self.canvas.set_joystick_center(right_def)
        if not self._has_custom_radii:
            drag_r = max(
                self.config.min_joystick_radius_px,
                min(
                    self.config.max_joystick_radius_px_limit,
                    int(round(fh * self.config.joystick_max_drag_height_ratio)),
                ),
            )
            if drag_r != self._left_radius_px or drag_r != self._right_radius_px:
                self._apply_radii(drag_r, drag_r, save=False)
        elif self._left_radius_ratio is not None or self._right_radius_ratio is not None:
            lo = self.config.min_joystick_radius_px
            hi = self.config.max_joystick_radius_px_limit
            lr = (
                max(lo, min(hi, int(round(fh * self._left_radius_ratio))))
                if self._left_radius_ratio is not None
                else self._left_radius_px
            )
            rr = (
                max(lo, min(hi, int(round(fh * self._right_radius_ratio))))
                if self._right_radius_ratio is not None
                else self._right_radius_px
            )
            if lr != self._left_radius_px or rr != self._right_radius_px:
                self._apply_radii(lr, rr, save=False)

    # ------------------------------------------------------------------
    # 33ms (~30 FPS) Main Loop Tick
    # ------------------------------------------------------------------
    def _on_frame_tick(self) -> None:
        self._ui_heartbeat_ts = time.monotonic()
        now = time.perf_counter()
        dt = max(1e-4, now - self._last_tick_ts)
        self._last_tick_ts = now

        # Poll DualSense on Main Thread (SDL2 requirement on Windows)
        lx, ly, rx, ry, ds_active = self.dualsense.poll()
        if self.dualsense.consume_estop_event():
            if self._rth_active:
                # Circle (1) during RTH cancels cleanly WITHOUT setting _estop_latched
                self._stop_rth("USER_CANCEL", emergency=False)
            else:
                self.emergency_stop()
            return
        if self.dualsense.consume_rth_hold_event():
            if self._rth_active:
                self._stop_rth("USER_CANCEL", emergency=True)
            else:
                self._try_start_rth()
            return
        if self.dualsense.consume_disconnect_event() and self._autonomy_active:
            if self._rth_active:
                self._stop_rth("GAMEPAD_DISCONNECT", emergency=True)
            else:
                self._on_dualsense_disconnected()
            return
        if self.dualsense.consume_override_event():
            if self._rth_active:
                self._on_rth_stick_override()
            else:
                self._on_dualsense_override()
        if self.dualsense.consume_bookmark_event():
            self._trigger_manual_bookmark("DualSense Ucgen tusu")
        if self.dualsense.consume_pilot_save_event():
            self._on_pilot_save_requested()

        demo_mode = self.scrcpy.is_demo_mode
        if demo_mode:
            ok, frame = self.scrcpy.read_frame()
            frame_ts = time.monotonic()
        else:
            ok, frame, frame_ts = self.capture_worker.get_latest_frame_with_ts()

        if ok and frame is not None:
            if not self.scrcpy.last_frame_is_stale:
                self.health.mark_frame_received()
            else:
                freeze_alert = self.health.check_frame_freeze(is_flying=self._autonomy_active)
                if freeze_alert is not None and self._autonomy_active:
                    if self._rth_active:
                        self._stop_rth("FRAME_FREEZE", emergency=True)
                    else:
                        self._on_freeze_alert(freeze_alert)
                    return

            fh, fw = frame.shape[:2]
            self._last_frame_h, self._last_frame_w = fh, fw
            self._sync_default_joystick_geometry(fw, fh)

            # Non-blocking submit: overwrites older unprocessed frame
            self.inference_worker.submit_frame(frame, frame_ts=frame_ts)
            track_res, inf_ms, result_ts = self.inference_worker.get_latest_result()

            if self._yaw_search_active and (
                track_res.locked_target is not None or track_res.reacquired
            ):
                self._yaw_search_active = False
                self.tracker.set_yaw_search_active(False)
                self.pd.begin_reacquire_ramp(0.45)

            if self._is_tracking and track_res.target_lost:
                if self._yaw_search_active:
                    if (time.monotonic() - self._yaw_search_start_ts) >= self.config.yaw_search_duration_sec:
                        self._yaw_search_active = False
                        self.tracker.set_yaw_search_active(False)
                        self._on_target_lost()
                else:
                    safe_mode_off = self.pd.speed_limit_pct > (self.config.safe_mode_speed_limit + 1e-6)
                    if (
                        self.config.yaw_search_enabled
                        and safe_mode_off
                        and self.adb.supports_dual_touch
                    ):
                        self._yaw_search_active = True
                        self._yaw_search_start_ts = time.monotonic()
                        self._yaw_search_dir = (
                            (1 if track_res.target_vel_x >= 0.0 else -1)
                            if abs(track_res.target_vel_x) >= 10.0
                            else self._last_err_x_sign
                        )
                        self.tracker.set_yaw_search_active(True)
                    else:
                        self._on_target_lost()

            ref_ts = track_res.frame_ts if track_res.frame_ts > 0.0 else result_ts
            inference_stale = (
                ref_ts > 0.0
                and (time.monotonic() - ref_ts) > self.config.inference_stale_timeout_sec
            )
            has_active_target = (
                self._yaw_search_active
                or (track_res.locked_target is not None)
                or (
                    track_res.is_coasting
                    and track_res.smooth_cx is not None
                    and track_res.smooth_area is not None
                )
            )

            pd_out: Optional[PDOutput] = None
            adb_write_ms: float = 0.0
            adb_packet_sent: bool = False
            adb_right_xy: Optional[Tuple[int, int]] = None
            adb_left_xy: Optional[Tuple[int, int]] = None
            if (
                self._is_tracking
                and has_active_target
                and not inference_stale
                and self._joystick_center is not None
                and self.tracker.target_area is not None
            ):
                if fh > fw:
                    self._set_tracking(False)
                else:
                    jcx, jcy = self._joystick_center
                    ljcx, ljcy = (
                        self._left_joystick_center
                        if self._left_joystick_center is not None
                        else (None, None)
                    )
                    if self._yaw_search_active and ljcx is not None and ljcy is not None:
                        pd_out = self.pd.compute_yaw_search(
                            direction=self._yaw_search_dir,
                            speed_pct=self.config.yaw_search_speed_pct,
                            dt=dt,
                            joy_cx=jcx,
                            joy_cy=jcy,
                            left_joy_cx=ljcx,
                            left_joy_cy=ljcy,
                        )
                    elif track_res.is_coasting:
                        if not self._was_coasting:
                            self.pd.sync_slew_to_zero()
                            self._was_coasting = True
                        safe_mode_off = self.pd.speed_limit_pct > (self.config.safe_mode_speed_limit + 1e-6)
                        if (
                            self.config.coast_soft_taper_enabled
                            and safe_mode_off
                            and track_res.coast_taper > 0.0
                            and track_res.smooth_cx is not None
                        ):
                            taper_scale = min(0.5, track_res.coast_taper)
                            # Freeze target area during soft-coast so pitch does not surge
                            pd_out = self.pd.compute(
                                target_cx=track_res.smooth_cx,
                                current_area=self.tracker.target_area,
                                target_area=self.tracker.target_area,
                                frame_width=fw,
                                joy_cx=jcx,
                                joy_cy=jcy,
                                dt=dt,
                                left_joy_cx=ljcx,
                                left_joy_cy=ljcy,
                                user_lx=lx,
                                user_ly=ly,
                                speed_scale=taper_scale,
                            )
                        else:
                            # Safe hover in KALMAN_COAST: lock pitch & roll to 0.0
                            pd_out = PDOutput(
                                touch_x=int(round(jcx)),
                                touch_y=int(round(jcy)),
                                roll_offset=0.0,
                                pitch_offset=0.0,
                                err_x=0.0,
                                norm_area_err=0.0,
                                left_touch_x=int(round(ljcx)) if ljcx is not None else None,
                                left_touch_y=int(round(ljcy)) if ljcy is not None else None,
                                yaw_offset=0.0,
                            )
                    else:
                        if self._was_coasting or track_res.reacquired:
                            self._was_coasting = False
                            self.pd.begin_reacquire_ramp(0.45)

                        target_cx = (
                            track_res.smooth_cx
                            if track_res.smooth_cx is not None
                            else track_res.locked_target.cx  # type: ignore[union-attr]
                        )
                        target_area_now = (
                            track_res.smooth_area
                            if track_res.smooth_area is not None
                            else track_res.locked_target.area  # type: ignore[union-attr]
                        )
                        target_height_now = (
                            track_res.smooth_height
                            if track_res.smooth_height is not None
                            else (
                                track_res.locked_target.height
                                if track_res.locked_target is not None
                                else None
                            )
                        )
                        speed_scale = 0.5 if track_res.track_state == "VISUAL_FALLBACK" else 1.0
                        if track_res.seq != self._last_track_seq:
                            inf_dt = (
                                (track_res.frame_ts - self._last_inf_frame_ts)
                                if (self._last_inf_frame_ts > 0.0 and track_res.frame_ts > self._last_inf_frame_ts)
                                else dt
                            )
                            self._last_track_seq = track_res.seq
                            self._last_inf_frame_ts = track_res.frame_ts
                            pd_out = self.pd.compute(
                                target_cx=target_cx,
                                current_area=target_area_now,
                                target_area=self.tracker.target_area,
                                frame_width=fw,
                                joy_cx=jcx,
                                joy_cy=jcy,
                                dt=inf_dt,
                                left_joy_cx=ljcx,
                                left_joy_cy=ljcy,
                                user_lx=lx,
                                user_ly=ly,
                                current_height=target_height_now,
                                target_height=self.tracker.target_height,
                                speed_scale=speed_scale,
                            )
                            if abs(pd_out.err_x) > 1e-4:
                                self._last_err_x_sign = 1 if pd_out.err_x >= 0.0 else -1
                        else:
                            pd_out = self.pd.step_slew_only(
                                dt=dt,
                                joy_cx=jcx,
                                joy_cy=jcy,
                                left_joy_cx=ljcx,
                                left_joy_cy=ljcy,
                                user_lx=lx,
                                user_ly=ly,
                                speed_scale=speed_scale,
                            )

                    if self.config.ego_comp_enabled and pd_out is not None:
                        yaw_norm = pd_out.post_slew_yaw / max(1.0, float(self.pd.left_max_radius))
                        raw_ego = (
                            0.0
                            if abs(yaw_norm) < 0.05
                            else (-yaw_norm * self.config.ego_yaw_px_per_unit * dt)
                        )
                        self._ego_motion_ema_px = (0.4 * raw_ego) + (0.6 * self._ego_motion_ema_px)
                        self.tracker.set_ego_motion_px(self._ego_motion_ema_px)
                    else:
                        self._ego_motion_ema_px = 0.0
                        self.tracker.set_ego_motion_px(0.0)
                    if not demo_mode and self._is_tracking:
                        right_xy = self._clamp_frame_touch(
                            pd_out.touch_x, pd_out.touch_y, fw, fh
                        )
                        adb_right_xy = right_xy
                        adb_t0 = time.perf_counter()
                        if (
                            pd_out.left_touch_x is not None
                            and pd_out.left_touch_y is not None
                        ):
                            left_xy = self._clamp_frame_touch(
                                pd_out.left_touch_x, pd_out.left_touch_y, fw, fh
                            )
                            adb_left_xy = left_xy
                            if not self._is_tracking:
                                dual_ok = False
                            else:
                                dual_ok = self.adb.send_dual_touch(
                                    left_xy, right_xy, fw, fh
                                )
                            adb_packet_sent = dual_ok
                            if not dual_ok and self._is_tracking:
                                if self._flight_mode == "CIRCLE":
                                    rel_ok = self._set_tracking(False)
                                    if rel_ok:
                                        self.wizard.set_alert(
                                            Alert(
                                                severity="critical",
                                                title="Çift Joystick Bağlantısı Kesildi",
                                                instruction="Circle modunda yan savrulmayı önlemek için dron durduruldu.",
                                            )
                                        )
                                else:
                                    # Fallback to single-touch Right Stick in FOLLOW mode
                                    adb_packet_sent = self.adb.send_touch_move(
                                        right_xy[0], right_xy[1], fw, fh
                                    )
                        else:
                            if self._is_tracking:
                                adb_packet_sent = self.adb.send_touch_move(
                                    right_xy[0], right_xy[1], fw, fh
                                )
                        adb_write_ms = (time.perf_counter() - adb_t0) * 1000.0
            elif self._rth_active and not inference_stale and self._joystick_center is not None and self._left_joystick_center is not None:
                if fh > fw:
                    self._stop_rth("ORIENTATION_PORTRAIT", emergency=True)
                else:
                    if track_res.seq != self._rth_last_seq:
                        if self._rth_last_inf_ts > 0.0 and track_res.frame_ts > self._rth_last_inf_ts:
                            inst_rth_fps = 1.0 / max(1e-3, track_res.frame_ts - self._rth_last_inf_ts)
                            self._rth_fps = inst_rth_fps if self._rth_fps == 0.0 else (0.7 * self._rth_fps + 0.3 * inst_rth_fps)
                        self._rth_last_seq = track_res.seq
                        self._rth_last_inf_ts = track_res.frame_ts

                    rth_out = self.rth.step(frame, track_res.detections)
                    self._rth_last_corr = rth_out.matched_corr
                    if rth_out.finished:
                        is_ok = rth_out.stop_reason in ("PILOT_FOUND", "PILOT_REACHED")
                        self._stop_rth(rth_out.stop_reason, emergency=not is_ok)
                    else:
                        jcx, jcy = self._joystick_center
                        ljcx, ljcy = self._left_joystick_center
                        if rth_out.state == "VISUAL_APPROACH" and rth_out.matched_det is not None:
                            pd_out = self.pd.compute_approach_step(
                                target_cx=rth_out.matched_det.cx,
                                frame_width=fw,
                                pitch_pct=rth_out.pitch_pct,
                                dt=dt,
                                joy_cx=jcx,
                                joy_cy=jcy,
                                left_joy_cx=ljcx,
                                left_joy_cy=ljcy,
                            )
                        else:
                            pd_out = self.pd.apply_open_loop_slew(
                                rth_out.roll_pct,
                                rth_out.pitch_pct,
                                rth_out.yaw_pct,
                                rth_out.throttle_pct,
                                dt,
                                jcx,
                                jcy,
                                ljcx,
                                ljcy,
                            )
                        if not demo_mode and self._rth_active:
                            right_xy = self._clamp_frame_touch(pd_out.touch_x, pd_out.touch_y, fw, fh)
                            adb_right_xy = right_xy
                            adb_t0 = time.perf_counter()
                            if pd_out.left_touch_x is not None and pd_out.left_touch_y is not None:
                                left_xy = self._clamp_frame_touch(pd_out.left_touch_x, pd_out.left_touch_y, fw, fh)
                                adb_left_xy = left_xy
                                adb_packet_sent = self.adb.send_dual_touch(
                                    left_xy, right_xy, fw, fh, autonomous=True
                                )
                            else:
                                adb_packet_sent = self.adb.send_touch(
                                    right_xy[0], right_xy[1], fw, fh, autonomous=True
                                )
                            adb_write_ms = (time.perf_counter() - adb_t0) * 1000.0
            elif self._autonomy_active:
                # Immediately lift touch if inference stalled or no locked/coasting target
                self._release_touch_or_alarm()

            if self.blackbox.is_active:
                cur_cmd = (
                    (pd_out.post_slew_roll, pd_out.post_slew_pitch, pd_out.post_slew_yaw)
                    if pd_out is not None
                    else (0.0, 0.0, 0.0)
                )
                cmd_jerk = math.sqrt(
                    (cur_cmd[0] - self._prev_cmd_tuple[0]) ** 2
                    + (cur_cmd[1] - self._prev_cmd_tuple[1]) ** 2
                    + (cur_cmd[2] - self._prev_cmd_tuple[2]) ** 2
                )
                self._prev_cmd_tuple = cur_cmd
                frame_age_ms = (
                    (time.monotonic() - self.scrcpy.last_fresh_frame_ts) * 1000.0
                    if self.scrcpy.last_fresh_frame_ts > 0.0
                    else 0.0
                )
                small_frame = None
                if cv2 is not None:
                    try:
                        small_frame = cv2.resize(
                            frame,
                            (self.config.blackbox_frame_width, self.config.blackbox_frame_height),
                            interpolation=cv2.INTER_AREA,
                        )
                    except Exception:
                        small_frame = None
                bb_sample = BlackBoxSample(
                    timestamp_ms=int(time.time() * 1000),
                    dt_ms=dt * 1000.0,
                    frame_age_ms=frame_age_ms,
                    yolo_inf_ms=inf_ms,
                    adb_write_ms=adb_write_ms,
                    dropped_frames=self.scrcpy.dropped_frames,
                    track_state=track_res.track_state,
                    target_class=track_res.locked_target.label if track_res.locked_target is not None else "",
                    yolo_conf=track_res.yolo_conf,
                    hsv_score=track_res.hsv_score,
                    iou_score=track_res.iou_score,
                    raw_bbox=track_res.raw_bbox,
                    ema_bbox=track_res.ema_bbox,
                    kalman_pred=track_res.kalman_pred,
                    target_vel_x=track_res.target_vel_x,
                    target_vel_y=track_res.target_vel_y,
                    bbox_aspect_ratio=track_res.bbox_aspect_ratio,
                    reject_reason=track_res.reject_reason,
                    flight_mode=self._flight_mode,
                    orbit_dir=self.pd.orbit_direction,
                    orbit_speed=self.pd.orbit_speed_pct,
                    dist_setpoint=self.tracker.target_area or 0.0,
                    err_x=pd_out.err_x if pd_out is not None else 0.0,
                    err_dist=pd_out.norm_area_err if pd_out is not None else 0.0,
                    soft_deadzone_x=pd_out.soft_deadzone_x if pd_out is not None else 0.0,
                    soft_deadzone_dist=pd_out.soft_deadzone_dist if pd_out is not None else 0.0,
                    p_roll=pd_out.p_roll if pd_out is not None else 0.0,
                    d_roll=pd_out.d_roll if pd_out is not None else 0.0,
                    p_pitch=pd_out.p_pitch if pd_out is not None else 0.0,
                    d_pitch=pd_out.d_pitch if pd_out is not None else 0.0,
                    p_yaw=pd_out.p_yaw if pd_out is not None else 0.0,
                    d_yaw=pd_out.d_yaw if pd_out is not None else 0.0,
                    yaw_pitch_suppress=pd_out.yaw_pitch_suppress if pd_out is not None else 1.0,
                    pre_expo_roll=pd_out.pre_expo_roll if pd_out is not None else 0.0,
                    pre_expo_pitch=pd_out.pre_expo_pitch if pd_out is not None else 0.0,
                    pre_expo_yaw=pd_out.pre_expo_yaw if pd_out is not None else 0.0,
                    post_slew_roll=cur_cmd[0],
                    post_slew_pitch=cur_cmd[1],
                    post_slew_yaw=cur_cmd[2],
                    cmd_jerk=cmd_jerk,
                    saturated_axes=pd_out.saturated_axes if pd_out is not None else "",
                    adb_right_x=adb_right_xy[0] if adb_right_xy is not None else None,
                    adb_right_y=adb_right_xy[1] if adb_right_xy is not None else None,
                    adb_left_x=adb_left_xy[0] if adb_left_xy is not None else None,
                    adb_left_y=adb_left_xy[1] if adb_left_xy is not None else None,
                    adb_packet_sent=adb_packet_sent,
                    ds_lx=lx,
                    ds_ly=ly,
                    ds_rx=rx,
                    ds_ry=ry,
                    frame_w=fw,
                    frame_h=fh,
                    frame_luma=track_res.frame_luma,
                    blur_score=track_res.blur_score,
                    ego_motion_px=track_res.ego_motion_px,
                    dynamic_conf_thresh=track_res.dynamic_conf_thresh,
                    coast_taper=track_res.coast_taper,
                    search_yaw_active=self._yaw_search_active,
                    rth_state=self.rth.state if self._rth_active else "",
                    rth_scan_step=self.rth.scan_step if self._rth_active else 0,
                    rth_fps=self._rth_fps if self._rth_active else 0.0,
                    pilot_hist_corr=self._rth_last_corr if self._rth_active else 0.0,
                    rth_stop_reason=self._rth_last_stop_reason,
                )
                self.blackbox.submit_sample(bb_sample, small_frame)

            coasting_pt = (
                (track_res.smooth_cx, track_res.smooth_cy)
                if (
                    track_res.is_coasting
                    and track_res.smooth_cx is not None
                    and track_res.smooth_cy is not None
                )
                else None
            )
            inst_fps = 1.0 / dt
            self._fps_smooth = (
                inst_fps
                if self._fps_smooth == 0.0
                else (0.85 * self._fps_smooth + 0.15 * inst_fps)
            )
            if self._pilot_capture_mode:
                pilot_cand = self.tracker.get_active_pilot_candidate(
                    fw, fh, track_res.detections
                )
                _, rejected_cands = self.tracker.get_pilot_candidate_diagnostics(
                    fw, fh, track_res.detections
                )
            else:
                pilot_cand = None
                rejected_cands = []
            self.canvas.set_pilot_capture_state(
                self._pilot_capture_mode,
                pilot_cand,
                self.tracker.pilot_profile is not None,
                rejected_candidates=rejected_cands,
            )
            self.canvas.update_frame(
                frame,
                track_res.detections,
                track_res.locked_target,
                pd_out,
                inf_ms,
                coasting_pt=coasting_pt,
                track_state=track_res.track_state,
                blur_score=track_res.blur_score,
                yaw_search_active=self._yaw_search_active,
                rth_state=self.rth.state if self._rth_active else "",
                rth_scan_step=self.rth.scan_step if self._rth_active else 0,
                rth_total_steps=int(self.config.rth_step_scan_steps),
            )
            self.fps_lbl.setText(f"{self._fps_smooth:.1f} FPS")
            self.latency_lbl.setText(f"{inf_ms:.1f} ms")
        elif demo_mode:
            # Never trigger reconnect/restart/timer creation if a demo frame is None
            return
        else:
            freeze_alert = self.health.check_frame_freeze(is_flying=self._autonomy_active)
            if freeze_alert is not None and self._autonomy_active:
                if self._rth_active:
                    self._stop_rth("FRAME_FREEZE", emergency=True)
                else:
                    self._on_freeze_alert(freeze_alert)

        self.canvas.set_manual_sticks(lx, ly, rx, ry)
        self.canvas.set_manual_active(ds_active and not self._autonomy_active)

    def _on_status_tick(self) -> None:
        """1000 ms timer: update device status dots, alerts, telemetry, and Win USER handles."""
        user_handles = self.get_win_user_handle_count()
        if user_handles is not None:
            print(f"[WIN-HANDLES] USER: {user_handles}")
            if user_handles > 200:
                print(
                    f"[WIN-HANDLES] HIGH (>200): step={self._step} "
                    f"mode={self._flight_mode} tracking={self._is_tracking} "
                    f"demo={self.scrcpy.is_demo_mode}"
                )

        lx, ly, rx, ry, ds_active = self.dualsense.get_latest_sticks()
        self.wizard.set_dualsense_telemetry(lx, ly, rx, ry, ds_active)
        if ds_active and not self._autonomy_active:
            self.wizard.set_manual_flight_active(True)

        is_streaming = self._fps_smooth > 0.0 and self._last_frame_w > 0
        self.health_worker.set_context(
            self.scrcpy.is_demo_mode,
            self._autonomy_active,
            self._last_frame_w,
            self._last_frame_h,
            is_streaming=is_streaming,
        )
        (phone_ok, ds_ok, is_demo, landscape_ok, compute_dev, dual_touch), alert = (
            self.health_worker.get_latest()
        )
        left_allowed = is_demo or dual_touch
        self.wizard.set_status_dots(
            phone_ok, ds_ok, landscape_ok, compute_dev, dual_touch=dual_touch
        )
        self.wizard.set_left_joystick_enabled(left_allowed)
        self.canvas.set_left_joystick_enabled(left_allowed)
        rth_ready = (
            self._rth_active
            or (
                self._rth_enabled
                and self.tracker.models_ready
                and (self.scrcpy.is_demo_mode or self._joystick_center is not None)
            )
        )
        self.wizard.set_rth_ready(rth_ready)
        self.wizard.set_rth_active(self._rth_active)
        if self._autonomy_active and alert.severity == "critical":
            if self._rth_active:
                reason = "PHONE_BATTERY_LOW" if "Telefon Bataryası" in alert.title else "HEALTH_CRITICAL"
                self._stop_rth(reason, emergency=True)
            else:
                rel_ok = self._set_tracking(False)
                if rel_ok:
                    self.canvas.set_critical_overlay(alert.instruction)
                    self.wizard.set_alert(alert)
        elif not (ds_active and not self._autonomy_active):
            if self._model_load_error:
                self.wizard.set_alert(
                    Alert("critical", "Model Yükleme Hatası", self._model_load_error)
                )
            elif not self.tracker.models_ready:
                self.wizard.set_alert(
                    Alert(
                        "warning",
                        "Modeller Hazırlanıyor",
                        "YOLOv8n ve Pose modelleri indiriliyor / yükleniyor...",
                    )
                )
            else:
                self.wizard.set_alert(alert)

        if not phone_ok and self._scrcpy_started and not is_demo:
            self._scrcpy_started = False
            self.scrcpy.stop_live_scrcpy()
        elif phone_ok and not self._scrcpy_started and not is_demo:
            self._scrcpy_started = True
            self.scrcpy.start_live_scrcpy()

        if self._step == 1 and (is_demo or phone_ok):
            self._set_step(3 if self._joystick_center is not None else 2)

    # ------------------------------------------------------------------
    # FSM & Event Handlers
    # ------------------------------------------------------------------
    def _set_step(self, step: int) -> None:
        self._step = step
        self.canvas.set_step(step)
        self.wizard.set_step(step)

    def _on_open_demo_video(self) -> None:
        if self.scrcpy.is_demo_mode:
            self._set_tracking(False)
            self.scrcpy.stop_demo_video()
            self._scrcpy_started = False
            self._last_frame_w = 0
            self._last_frame_h = 0
            self._fps_smooth = 0.0
            self.demo_btn.setText("Demo Video / Görsel")
            self.canvas.set_critical_overlay("")
            return

        self.ui_timer.stop()
        self.status_timer.stop()
        try:
            file_path, _ = QFileDialog.getOpenFileName(
                self,
                "Demo Video veya Görsel Seç",
                "",
                "Medya Dosyaları (*.mp4 *.mov *.avi *.png *.jpg *.jpeg *.webp *.bmp);;Tüm Dosyalar (*)",
            )
            if not file_path:
                return
            if self.scrcpy.start_demo_video(file_path):
                self.demo_btn.setText("Canlı Moda Dön")
                self.canvas.set_critical_overlay("")
                if self._step == 1:
                    self._set_step(3 if self._joystick_center is not None else 2)
        finally:
            self.ui_timer.start()
            self.status_timer.start()

    def _on_calibrate_side_requested(self, side: str) -> None:
        if side == "LEFT" and not (self.scrcpy.is_demo_mode or self.adb.supports_dual_touch):
            self._calibrating_side = None
            self.canvas.set_calibrating_side(None)
            self.wizard.set_calibrating_side(None)
            return
        self._calibrating_side = side or None
        self.canvas.set_calibrating_side(self._calibrating_side)

    def _on_canvas_clicked(self, fx: float, fy: float, fw: int, fh: int) -> None:
        orient_alert = self.health.check_orientation(fw, fh)
        if orient_alert is not None:
            self.wizard.set_alert(orient_alert)
            return

        dual_allowed = self.scrcpy.is_demo_mode or self.adb.supports_dual_touch
        # Explicit Left/Right Joystick button selection works when dual-touch is supported
        if dual_allowed and (self._calibrating_side == "LEFT" or (self._step == 2 and fx < (fw * 0.5))):
            click_alert = self.health.validate_left_joystick_click(fx, fy, fw, fh)
            if click_alert is not None:
                self.wizard.set_alert(click_alert)
                return

            self._left_joystick_center = (fx, fy)
            if fw > 0 and fh > 0:
                self._left_center_ratio = (fx / float(fw), fy / float(fh))
            self.canvas.set_left_joystick_center(self._left_joystick_center)
            self._calibrating_side = None
            self.canvas.set_calibrating_side(None)
            self.wizard.set_calibrating_side(None)
            self._save_calibration_profile()
            if self._step == 2 and self._joystick_center is not None:
                self._set_step(3)
            return

        if self._calibrating_side == "RIGHT" or self._step == 2:
            click_alert = self.health.validate_joystick_click(fx, fy, fw, fh)
            if click_alert is not None:
                self.wizard.set_alert(click_alert)
                return

            self._joystick_center = (fx, fy)
            if fw > 0 and fh > 0:
                self._right_center_ratio = (fx / float(fw), fy / float(fh))
            self.canvas.set_joystick_center(self._joystick_center)
            self._calibrating_side = None
            self.canvas.set_calibrating_side(None)
            self.wizard.set_calibrating_side(None)
            self._save_calibration_profile()
            if self._step == 2 and (
                not dual_allowed
                or self._flight_mode == "FOLLOW"
                or self._left_joystick_center is not None
            ):
                self._set_step(3)
            return

        if self._pilot_capture_mode:
            # Pilot candidate selection has priority over tracking target selection
            self.tracker.select_pilot_candidate_at(fx, fy, fw, fh)
            return

        if self._step in (3, 4) and self._flight_mode != "MANUAL":
            chosen = self.tracker.select_target_at(fx, fy)
            if chosen is not None:
                self._follow_distance_pct = 0
                self.wizard.reset_distance_slider()
                self._set_step(4)

    def _on_canvas_roi_selected(
        self, x1: float, y1: float, x2: float, y2: float, fw: int, fh: int
    ) -> None:
        if self.health.check_orientation(fw, fh) is not None:
            return
        if self._pilot_capture_mode:
            # Pilot candidate selection has priority over tracking target selection
            self.tracker.select_pilot_candidate_at(fx, fy, fw, fh)
            return

        if self._step in (3, 4) and self._flight_mode != "MANUAL":
            chosen = self.tracker.select_roi(x1, y1, x2, y2)
            if chosen is not None:
                self._follow_distance_pct = 0
                self.wizard.reset_distance_slider()
                self._set_step(4)

    def _on_recalibrate(self) -> None:
        self._set_tracking(False)
        self._joystick_center = None
        self._left_joystick_center = None
        self._left_center_ratio = None
        self._right_center_ratio = None
        self._left_radius_ratio = None
        self._right_radius_ratio = None
        self.canvas.set_joystick_center(None)
        self.canvas.set_left_joystick_center(None)
        self.tracker.clear_target()
        self._follow_distance_pct = 0
        self.wizard.reset_distance_slider()
        self._save_calibration_profile()
        self._set_step(2)

    def _on_flight_mode_changed(self, mode: str) -> None:
        self._set_tracking(False)
        self._flight_mode = mode
        self.canvas.set_flight_mode(mode)
        if mode in ("FOLLOW", "CIRCLE"):
            self.pd.set_mode(mode)
        if mode == "MANUAL" and not self.dualsense.is_connected():
            self.wizard.set_alert(
                Alert(
                    severity="warning",
                    title="DualSense Bağlı Değil",
                    instruction="Manuel kontrol için DualSense bağlayın (otonom modlar kol olmadan çalışır).",
                )
            )
        if (
            (self.scrcpy.is_demo_mode or self.adb.supports_dual_touch)
            and mode in ("CIRCLE", "MANUAL")
            and self._step >= 3
            and self._left_joystick_center is None
        ):
            self._set_step(2)

    def _on_orbit_params_changed(self, direction: int, speed_pct: float) -> None:
        self.pd.set_orbit_direction(direction)
        self.pd.set_orbit_speed(speed_pct)

    def _on_flight_profile_changed(self, profile: str, save: bool = True) -> None:
        # (kp_roll, kp_yaw, expo, kd_scale, kp_pitch, alpha_pos, alpha_area, slew_rate, jerk_scale)
        presets = {
            "CINEMATIC": (0.95, 0.90, 0.70, 1.15, 180.0, 0.20, 0.10, 0.65, 0.70),
            "BALANCED": (1.25, 1.20, 0.55, 1.00, 220.0, 0.25, 0.12, 0.80, 1.00),
            "DYNAMIC": (1.60, 1.55, 0.25, 0.85, 270.0, 0.45, 0.25, 1.40, 1.60),
        }
        kp_r, kp_y, expo, kd_s, kp_p, a_pos, a_area, slew, jerk_s = presets.get(
            profile, presets["BALANCED"]
        )
        self._flight_profile = profile
        self.pd.kp_roll = kp_r
        self.pd.kp_yaw = kp_y
        self.pd.kp_pitch = kp_p
        self.pd.kd_roll = self.config.kd_roll * kd_s
        self.pd.kd_yaw = self.config.kd_yaw * kd_s
        self.pd.kd_pitch = self.config.kd_pitch * kd_s
        self.pd.set_expo_factor(expo)
        self.pd.set_slew_rate(slew)
        self.pd.set_jerk_scale(jerk_s)
        self.tracker.set_ema_alphas(a_pos, a_area)
        if save:
            self._save_calibration_profile()

    def _on_follow_distance_changed(self, offset: int) -> None:
        self._follow_distance_pct = offset
        self.tracker.set_relative_distance_offset(offset)

    def _on_max_speed_changed(self, pct: int) -> None:
        if self._safe_mode_enabled:
            limit_pct = int(round(self.config.safe_mode_speed_limit * 100))
            if pct > limit_pct:
                pct = limit_pct
                self.wizard.speed_slider.blockSignals(True)
                self.wizard.speed_slider.setValue(pct)
                self.wizard.speed_lbl.setText(f"%{pct}")
                self.wizard.speed_slider.blockSignals(False)
        self._max_speed_pct = pct
        self.pd.set_speed_limit(pct / 100.0)
        self._save_calibration_profile()

    def _on_rth_enabled_changed(self, enabled: bool) -> None:
        self._rth_enabled = bool(enabled)
        self.config.rth_enabled = self._rth_enabled
        self._save_calibration_profile()

    def _collect_settings_dict(self) -> dict:
        return {
            "safe_mode_enabled": self._safe_mode_enabled,
            "safe_mode_speed_limit": self.config.safe_mode_speed_limit,
            "ego_comp_enabled": self.config.ego_comp_enabled,
            "ego_yaw_px_per_unit": self.config.ego_yaw_px_per_unit,
            "coast_soft_taper_enabled": self.config.coast_soft_taper_enabled,
            "yaw_search_enabled": self.config.yaw_search_enabled,
            "yaw_search_duration_sec": self.config.yaw_search_duration_sec,
            "yaw_search_speed_pct": self.config.yaw_search_speed_pct,
            "orbit_auto_lead_framing": self.config.orbit_auto_lead_framing,
            "framing_offset_x_ratio": self.config.framing_offset_x_ratio,
            "framing_offset_y_ratio": self.config.framing_offset_y_ratio,
            "target_lost_timeout_sec": self.config.target_lost_timeout_sec,
            "deadzone_x_px": self.config.deadzone_x_px,
            "deadzone_area_ratio": self.config.deadzone_area_ratio,
            "blackbox_enabled": self.config.blackbox_enabled,
            "rth_enabled": self._rth_enabled,
            "rth_climb_enabled": self.config.rth_climb_enabled,
            "rth_climb_duration_sec": self.config.rth_climb_duration_sec,
            "rth_climb_throttle_pct": self.config.rth_climb_throttle_pct,
            "rth_approach_enabled": self.config.rth_approach_enabled,
            "rth_approach_speed_pct": self.config.rth_approach_speed_pct,
            "rth_stop_height_ratio": self.config.rth_stop_height_ratio,
            "rth_max_person_height_frame_ratio": self.config.rth_max_person_height_frame_ratio,
            "rth_approach_lost_max_frames": self.config.rth_approach_lost_max_frames,
            "rth_step_scan_steps": self.config.rth_step_scan_steps,
            "rth_step_scan_turn_sec": self.config.rth_step_scan_turn_sec,
            "rth_step_scan_dwell_sec": self.config.rth_step_scan_dwell_sec,
            "rth_step_scan_yaw_pct": self.config.rth_step_scan_yaw_pct,
            "rth_scan_direction": self.config.rth_scan_direction,
            "rth_wrist_hold_sec": self.config.rth_wrist_hold_sec,
            "rth_max_total_duration_sec": self.config.rth_max_total_duration_sec,
            "pilot_home_hsv_min_corr": self.config.pilot_home_hsv_min_corr,
            "pilot_aspect_tolerance": self.config.pilot_aspect_tolerance,
            "pilot_max_capture_height_ratio": self.config.pilot_max_capture_height_ratio,
            "ui_watchdog_timeout_sec": self.config.ui_watchdog_timeout_sec,
            "frame_freeze_timeout_sec": self.config.frame_freeze_timeout_sec,
            "phone_battery_critical_pct": self.config.phone_battery_critical_pct,
            "low_battery_pct": self.config.low_battery_pct,
            "dualsense_deadzone": self.config.dualsense_deadzone,
            "dualsense_rth_hold_sec": self.config.dualsense_rth_hold_sec,
            "dualsense_bookmark_debounce_sec": self.config.dualsense_bookmark_debounce_sec,
            "key_toggle_tracking": self.config.key_toggle_tracking,
            "key_emergency_stop": self.config.key_emergency_stop,
            "key_blackbox_bookmark": self.config.key_blackbox_bookmark,
            "key_rth_toggle": self.config.key_rth_toggle,
            "dualsense_estop_button": self.config.dualsense_estop_button,
            "dualsense_pilot_save_button": self.config.dualsense_pilot_save_button,
            "dualsense_triangle_button": self.config.dualsense_triangle_button,
            "dualsense_rth_button": self.config.dualsense_rth_button,
        }

    def _apply_keybindings(self) -> None:
        if hasattr(self, "_sc_toggle_tracking"):
            self._sc_toggle_tracking.setKey(QKeySequence(self.config.key_toggle_tracking))
            self._sc_estop.setKey(QKeySequence(self.config.key_emergency_stop))
            self._sc_bookmark.setKey(QKeySequence(self.config.key_blackbox_bookmark))
            self._sc_rth.setKey(QKeySequence(self.config.key_rth_toggle))
        self.wizard.set_rth_key_label(self.config.key_rth_toggle)
        self.estop_btn.setText(f"Acil Durdur / Hover ({self.config.key_emergency_stop})")

    def _apply_settings_dict(self, vals: dict, save: bool = True) -> None:
        if "safe_mode_enabled" in vals:
            self._safe_mode_enabled = bool(vals["safe_mode_enabled"])
        for key, val in vals.items():
            if key == "safe_mode_enabled":
                continue
            if hasattr(self.config, key):
                setattr(self.config, key, val)

        if float(self.config.pilot_max_capture_height_ratio) >= 0.75:
            self.config.rth_approach_enabled = False

        self._rth_enabled = bool(self.config.rth_enabled)
        self.wizard.set_rth_enabled(self._rth_enabled)

        self.pd.deadzone_x_px = float(self.config.deadzone_x_px)
        self.pd.deadzone_area_ratio = float(self.config.deadzone_area_ratio)
        limit_pct = int(round(self.config.safe_mode_speed_limit * 100))
        if self._safe_mode_enabled:
            new_speed = min(self._max_speed_pct, limit_pct)
        else:
            new_speed = max(self._max_speed_pct, 80) if self._max_speed_pct <= limit_pct else self._max_speed_pct
        self._max_speed_pct = max(20, min(100, new_speed))
        self.wizard.speed_slider.blockSignals(True)
        self.wizard.speed_slider.setValue(self._max_speed_pct)
        self.wizard.speed_lbl.setText(f"%{self._max_speed_pct}")
        self.wizard.speed_slider.blockSignals(False)
        self.pd.set_speed_limit(self._max_speed_pct / 100.0)

        self.dualsense.deadzone = float(self.config.dualsense_deadzone)
        self.dualsense.rth_hold_sec = float(self.config.dualsense_rth_hold_sec)
        self.dualsense.bookmark_debounce_sec = float(self.config.dualsense_bookmark_debounce_sec)
        self.dualsense.estop_button_index = int(self.config.dualsense_estop_button)
        self.dualsense.pilot_save_button_index = int(self.config.dualsense_pilot_save_button)
        self.dualsense.triangle_button_index = int(self.config.dualsense_triangle_button)
        self.dualsense.rth_button_index = int(self.config.dualsense_rth_button)

        self._apply_keybindings()
        if save:
            self._save_calibration_profile()

    def _open_settings_dialog(self) -> None:
        dlg = SettingsDialog(self._collect_settings_dict(), parent=self)
        if dlg.exec():
            self._apply_settings_dict(dlg.get_values(), save=True)
            self.wizard.set_alert(
                Alert(
                    severity="ok",
                    title="Ayarlar Güncellendi",
                    instruction="Gelişmiş uçuş ayarları ve tuş atamaları uygulandı.",
                )
            )

    def _on_pilot_capture_mode_changed(self, active: bool) -> None:
        self._pilot_capture_mode = bool(active)
        self.tracker.set_pilot_capture_mode(self._pilot_capture_mode)

    def _on_pilot_save_requested(self) -> None:
        prof, err_msg = self.tracker.capture_pilot_profile()
        if prof is None:
            self.wizard.set_alert(
                Alert(
                    severity="warning",
                    title="Pilot Kaydedilemedi",
                    instruction=err_msg or "Uygun pilot adayı seçilemedi.",
                )
            )
            return
        self._pilot_capture_mode = False
        self.tracker.set_pilot_capture_mode(False)
        self.wizard.set_pilot_capture_mode(False)
        self.wizard.set_pilot_profile_locked(True)
        self.canvas.set_pilot_capture_state(False, None, True, flash_saved=True)
        self.wizard.set_alert(
            Alert(
                severity="ok",
                title="HOME LOCKED",
                instruction="Pilot profili belleğe kaydedildi.",
            )
        )

    def _on_pilot_reset_requested(self) -> None:
        self.tracker.clear_pilot_profile()
        self.wizard.set_pilot_profile_locked(False)
        self.canvas.set_pilot_capture_state(self._pilot_capture_mode, None, False)

    def _trigger_manual_bookmark(self, source: str = "DualSense Ucgen tusu") -> None:
        if not self.blackbox.is_active:
            return
        self.blackbox.trigger_incident("MANUAL_BOOKMARK", source)
        self.wizard.set_alert(
            Alert(
                severity="info",
                title="KARA KUTU KAYDEDİLDİ",
                instruction=f"{source}: son 10 sn + sonraki 2 sn incidents/ klasörüne kaydediliyor.",
            )
        )

    def _toggle_tracking(self) -> None:
        if self._step != 4 or self._flight_mode == "MANUAL":
            return
        self._set_tracking(not self._is_tracking)

    def _release_touch_or_alarm(self, emergency: bool = False) -> bool:
        """Release virtual touch and raise a critical alarm if all retries fail."""
        ok = self.adb.release_touch(emergency=emergency)
        if not ok:
            alarm = Alert(
                severity="critical",
                title="Sanal Joystick Bırakılamadı! Kontrolü Devralın",
                instruction="Sanal joystick bırakma komutu başarısız oldu! Kontrolü derhal devralın.",
            )
            self.canvas.set_critical_overlay(alarm.instruction)
            self.wizard.set_alert(alarm)
        return ok

    def _wait_blackbox_stop(self) -> None:
        if self._bb_stop_thread is not None and self._bb_stop_thread.is_alive():
            self._bb_stop_thread.join(timeout=5.0)
        self._bb_stop_thread = None

    def _stop_blackbox_async(self) -> None:
        if not self.blackbox.is_active:
            return
        self._wait_blackbox_stop()
        t = threading.Thread(
            target=self.blackbox.stop_session,
            name="BlackBoxStopThread",
            daemon=True,
        )
        self._bb_stop_thread = t
        t.start()

    def _ui_watchdog_loop(self) -> None:
        """Watch 16ms UI tick heartbeat while autonomous flight active; NOT hard process-crash protection."""
        while not self._watchdog_stop_event.wait(0.05):
            if not self._autonomy_active:
                continue
            elapsed = time.monotonic() - self._ui_heartbeat_ts
            if elapsed > self.config.ui_watchdog_timeout_sec:
                was_rth = self._rth_active
                self._is_tracking = False
                self._rth_active = False
                ok = self.adb.release_touch(emergency=True)
                if was_rth:
                    if ok:
                        self.watchdog_triggered.emit(
                            "RTH Başarısız/İptal",
                            "RTH Başarısız/İptal — Dron Havada Sabit, Kontrolü Devralın",
                        )
                    else:
                        self.watchdog_triggered.emit(
                            "Sanal Joystick Bırakılamadı! Kontrolü Devralın",
                            "Sanal Joystick Bırakılamadı! Kontrolü Devralın",
                        )
                elif ok:
                    self.watchdog_triggered.emit(
                        "UI Donması Algılandı (Watchdog)",
                        f"Arayüz {elapsed:.2f} sn yanıt vermedi. Güvenlik için joystick bırakıldı.",
                    )
                else:
                    self.watchdog_triggered.emit(
                        "Sanal Joystick Bırakılamadı! Kontrolü Devralın",
                        "UI donması sonrası sanal joystick bırakma komutu başarısız oldu!",
                    )

    def _on_watchdog_triggered(self, title: str, instruction: str) -> None:
        if self._rth_active or self.tracker.active_model_mode == "pose":
            self._stop_rth("WATCHDOG", emergency=True)
        else:
            self._set_tracking(False, emergency=True)
        self.canvas.set_critical_overlay(instruction)
        self.wizard.set_alert(Alert(severity="critical", title=title, instruction=instruction))

    def _toggle_rth(self) -> None:
        if self._rth_active:
            self._stop_rth("USER_CANCEL", emergency=True)
        else:
            self._try_start_rth(notify_if_blocked=True)

    def _try_start_rth(self, notify_if_blocked: bool = False) -> bool:
        """Start Hybrid RTH; pilot profile and dual-touch are optional."""
        prof = self.tracker.pilot_profile
        missing_reason = ""
        if not self._rth_enabled:
            missing_reason = "Önce 'Hibrit RTH Aktif' anahtarını açın."
        elif not self.tracker.models_ready:
            missing_reason = "AI modelleri henüz yükleniyor, birkaç saniye bekleyin."
        elif not self.scrcpy.is_demo_mode and self._joystick_center is None:
            missing_reason = "Sağ joystick merkezini kalibre edin."

        if missing_reason:
            if notify_if_blocked:
                self.wizard.set_alert(
                    Alert(severity="warning", title="RTH Başlatılamadı", instruction=missing_reason)
                )
            return False

        self._wait_blackbox_stop()
        # Quietly release tracking without calling _set_tracking(False) so BlackBox/watchdog stay intact
        self._is_tracking = False
        self._yaw_search_active = False
        self._was_coasting = False
        self.tracker.set_yaw_search_active(False)
        self.tracker.set_ego_motion_px(0.0)
        self.tracker.clear_target()
        self.adb.clear_estop_latch()
        self.tracker.set_active_model_mode("pose")
        self._ui_heartbeat_ts = time.monotonic()
        self._rth_active = True
        self._rth_last_inf_ts = 0.0
        self._rth_last_seq = 0
        self._rth_fps = 0.0
        self._rth_last_corr = 0.0
        self._rth_last_stop_reason = ""
        self.dualsense.set_autonomous_active(True)
        self.health.mark_frame_received()
        self.pd.reset()
        self._prev_cmd_tuple = (0.0, 0.0, 0.0)
        if not self.blackbox.is_active:
            self.blackbox.start_session(
                {
                    "profile": self._flight_profile,
                    "flight_mode": "RTH",
                    "demo_mode": self.scrcpy.is_demo_mode,
                    "speed_limit_pct": self.pd.speed_limit_pct,
                }
            )
        safe_mode_active = self.pd.speed_limit_pct <= (self.config.safe_mode_speed_limit + 1e-6)
        self.rth.start(prof, safe_mode_active=safe_mode_active)
        self.canvas.set_tracking_active(False)
        self.wizard.set_tracking_active(False)
        self.wizard.set_rth_active(True)
        self.wizard.set_rth_ready(True)
        self.canvas.set_critical_overlay("")
        return True

    def _stop_rth(self, stop_reason: str, emergency: bool) -> bool:
        self._rth_last_stop_reason = stop_reason
        if self.rth.is_active:
            self.rth.cancel(stop_reason, is_emergency=emergency)
        rel_ok = self._release_touch_or_alarm(emergency=emergency)
        self._rth_active = False
        self.wizard.set_rth_active(False)
        self.dualsense.set_autonomous_active(False)
        self.tracker.set_active_model_mode("det")
        self._stop_blackbox_async()
        if stop_reason in ("PILOT_FOUND", "PILOT_REACHED"):
            if rel_ok:
                self.wizard.set_alert(
                    Alert(
                        severity="ok",
                        title="Pilot Bulundu",
                        instruction="Pilot onaylandı, dron havada sabit.",
                    )
                )
        elif rel_ok:
            msg = "RTH Başarısız/İptal — Dron Havada Sabit, Kontrolü Devralın"
            self.canvas.set_critical_overlay(msg)
            self.wizard.set_alert(
                Alert(severity="critical", title=f"RTH ({stop_reason})", instruction=msg)
            )
        return rel_ok

    def _on_rth_stick_override(self) -> None:
        if self._rth_active:
            if self.blackbox.is_active:
                self.blackbox.trigger_incident("PILOT_OVERRIDE", "RTH sag cubuk mudahalesi")
            self._stop_rth("STICK_OVERRIDE", emergency=True)
            self._flight_mode = "MANUAL"
            self.wizard.set_flight_mode("MANUAL")
            self.canvas.set_flight_mode("MANUAL")

    def _on_dualsense_disconnected(self) -> None:
        rel_ok = self._set_tracking(False, emergency=True)
        if rel_ok:
            msg = "Uçuş sırasında DualSense bağlantısı kesildi! Otonomi durduruldu."
            self.canvas.set_critical_overlay(msg)
            self.wizard.set_alert(
                Alert(severity="critical", title="DualSense Bağlantısı Koptu!", instruction=msg)
            )

    def _set_tracking(self, active: bool, emergency: bool = False) -> bool:
        if active:
            self._wait_blackbox_stop()
            self.adb.clear_estop_latch()
            self._ui_heartbeat_ts = time.monotonic()
            self._last_track_seq = 0
            self._last_inf_frame_ts = 0.0
            self._ego_motion_ema_px = 0.0
            self._was_coasting = False
            self._yaw_search_active = False
            self.tracker.set_yaw_search_active(False)
            self.tracker.set_ego_motion_px(0.0)
            self._is_tracking = True
            self.dualsense.set_autonomous_active(True)
            self.health.mark_frame_received()
            self.pd.reset()
            self._prev_cmd_tuple = (0.0, 0.0, 0.0)
            self.blackbox.start_session(
                {
                    "profile": self._flight_profile,
                    "flight_mode": self._flight_mode,
                    "demo_mode": self.scrcpy.is_demo_mode,
                    "speed_limit_pct": self.pd.speed_limit_pct,
                    "orbit_speed_pct": self.pd.orbit_speed_pct,
                    "orbit_direction": self.pd.orbit_direction,
                    "pd_gains": {
                        "kp_roll": self.pd.kp_roll,
                        "kd_roll": self.pd.kd_roll,
                        "kp_pitch": self.pd.kp_pitch,
                        "kd_pitch": self.pd.kd_pitch,
                        "kp_yaw": self.pd.kp_yaw,
                        "kd_yaw": self.pd.kd_yaw,
                    },
                    "left_radius_px": self._left_radius_px,
                    "right_radius_px": self._right_radius_px,
                    "frame_w": self._last_frame_w,
                    "frame_h": self._last_frame_h,
                }
            )
            self.canvas.set_tracking_active(True)
            self.wizard.set_tracking_active(True)
            self.wizard.set_manual_flight_active(False)
            self.canvas.set_manual_active(False)
            self.canvas.set_critical_overlay("")
            return True

        release_ok = self._release_touch_or_alarm(emergency=emergency)
        self._is_tracking = False
        self._yaw_search_active = False
        self._was_coasting = False
        self.tracker.set_yaw_search_active(False)
        self.tracker.set_ego_motion_px(0.0)
        self.dualsense.set_autonomous_active(False)
        self._stop_blackbox_async()
        self.canvas.set_tracking_active(False)
        self.wizard.set_tracking_active(False)
        return release_ok

    def _on_dualsense_manual_sticks(
        self, lx: float, ly: float, rx: float, ry: float, is_active: bool
    ) -> None:
        if self.scrcpy.is_demo_mode:
            return
        fw, fh = self._last_frame_w, self._last_frame_h
        if fw <= 0 or fh <= 0 or fh >= fw or self._joystick_center is None:
            if fh >= fw and fh > 0:
                self._release_touch_or_alarm()
            return

        if not is_active:
            self._release_touch_or_alarm()
            return

        rjx, rjy = self._joystick_center
        right_xy = self._clamp_frame_touch(
            rjx + rx * self._right_radius_px,
            rjy + ry * self._right_radius_px,
            fw,
            fh,
        )

        if self._left_joystick_center is not None:
            ljx, ljy = self._left_joystick_center
        else:
            ljx = fw * self.config.ghost_left_joystick_center_ratio[0]
            ljy = fh * self.config.ghost_left_joystick_center_ratio[1]
        left_xy = self._clamp_frame_touch(
            ljx + lx * self._left_radius_px,
            ljy + ly * self._left_radius_px,
            fw,
            fh,
        )

        if self.adb.supports_dual_touch:
            self.adb.send_dual_touch(left_xy, right_xy, fw, fh, autonomous=False)
        else:
            self.adb.send_touch_move(right_xy[0], right_xy[1], fw, fh, autonomous=False)

    def _on_dualsense_override(self) -> None:
        if self._is_tracking:
            if self.blackbox.is_active:
                self.blackbox.trigger_incident(
                    "PILOT_OVERRIDE", "DualSense sag cubuk mudahalesi"
                )
            rel_ok = self._set_tracking(False)
            self._flight_mode = "MANUAL"
            self.wizard.set_flight_mode("MANUAL")
            self.canvas.set_flight_mode("MANUAL")
            if rel_ok:
                self.wizard.set_alert(
                    Alert(
                        severity="info",
                        title="MANUAL",
                        instruction="Sağ çubuk müdahalesi algılandı. Kontrol sizde.",
                    )
                )

    def _on_target_lost(self) -> None:
        self._yaw_search_active = False
        self.tracker.set_yaw_search_active(False)
        rel_ok = self._set_tracking(False)
        self.pd.reset()
        self.tracker.clear_target()
        self._follow_distance_pct = 0
        self.wizard.reset_distance_slider()
        if rel_ok:
            self.wizard.set_alert(
                Alert(
                    severity="warning",
                    title="Hedef Kayboldu",
                    instruction="Hedef 1.2 sn bulunamadı. Dron sabitlendi.",
                )
            )
        self._set_step(3)

    def _on_freeze_alert(self, alert: Alert) -> None:
        rel_ok = self._set_tracking(False)
        if rel_ok:
            self.canvas.set_critical_overlay(alert.instruction)
            self.wizard.set_alert(alert)

    def _on_thread_error(self, message: str) -> None:
        rel_ok = self._set_tracking(False)
        if rel_ok:
            self.canvas.set_critical_overlay(message)
            self.wizard.set_alert(Alert("critical", "Arka Plan Hatası", message))

    def emergency_stop(self) -> None:
        if self._rth_active:
            self._stop_rth("USER_CANCEL", emergency=True)
            return
        self._yaw_search_active = False
        self.tracker.set_yaw_search_active(False)
        rel_ok = self._set_tracking(False, emergency=True)
        if rel_ok:
            self.wizard.set_alert(
                Alert(
                    severity="warning",
                    title="HOVER",
                    instruction="Acil durdurma aktif. Dron havada sabit.",
                )
            )

    def closeEvent(self, event) -> None:  # noqa: ANN001
        self.adb.release_touch(emergency=True)
        self._watchdog_stop_event.set()
        self.ui_timer.stop()
        self.status_timer.stop()
        self._save_calibration_profile()
        self._wait_blackbox_stop()
        self.blackbox.stop_session()
        self.capture_worker.stop()
        self.inference_worker.stop()
        self.health_worker.stop()
        self.dualsense.stop()
        self.scrcpy.close()
        self.adb.close()
        super().closeEvent(event)
