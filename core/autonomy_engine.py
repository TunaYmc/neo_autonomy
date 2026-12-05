"""PySide6-free, thread-safe AutonomyEngine shared by Desktop UI and Headless Web UI."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import AppConfig
from core.adb_bridge import ADBBridge
from core.blackbox import BlackBoxRecorder, BlackBoxSample
from core.dualsense_guard import DualSenseGuard
from core.health_guard import Alert, HealthGuard
from core.pd_controller import PDController, PDOutput
from core.rth_controller import RTHController
from core.scrcpy_manager import ScrcpyManager
from core.vision_tracker import Detection, TrackResult, VisionTracker


class CaptureWorker:
    """Dedicated background thread for scrcpy frame capture."""

    def __init__(self, scrcpy: ScrcpyManager, target_fps: int = 60) -> None:
        self._scrcpy = scrcpy
        self._interval = 1.0 / max(10, target_fps)
        self._lock = threading.Lock()
        self._latest_ok: bool = False
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_ts: float = 0.0
        self._stop_event = threading.Event()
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
        with self._lock:
            self._pending_frame = frame
            self._pending_frame_ts = frame_ts if frame_ts > 0.0 else time.monotonic()
        self._wake_event.set()

    def get_latest_result(self) -> Tuple[TrackResult, float, float]:
        with self._lock:
            return (self._latest_result, self._latest_latency_ms, self._latest_result_ts)

    def clear_latest_result(self) -> None:
        """Drop any pending frame and stale cached detections (e.g. on det <-> pose switch)."""
        with self._lock:
            self._pending_frame = None
            self._pending_frame_ts = 0.0
            self._latest_result = TrackResult(
                detections=[], locked_target=None, target_lost=False, missing_duration_sec=0.0
            )
            self._latest_latency_ms = 0.0
            self._latest_result_ts = 0.0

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
    """Background 1 Hz hardware/ADB health poller."""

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
        self._latest_alert: Alert = Alert("warning", "Görüntü Bekleniyor", "Akış henüz başlamadı.")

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

            dev_state = self._adb.get_device_state()
            phone_ok = dev_state == "device"
            if dev_state != self._last_logged_dev_state:
                self._last_logged_dev_state = dev_state
                print(f"[ADB-DURUM] Cihaz durumu: {dev_state}")
            if phone_ok and not self._adb_probed:
                with self._lock:
                    self._latest_status = (
                        True,
                        self._dualsense.is_connected(),
                        demo,
                        self._health.is_landscape(
                            fw, fh, device_serial=self._config.adb_device_serial
                        ),
                        self._tracker.device,
                        self._adb.supports_dual_touch,
                    )
                touch_dev = self._adb.query_touch_device()
                if touch_dev is None:
                    self._adb.start_scrcpy_control_bridge()
                self._adb.query_screen_size()
                self._adb.query_screen_rotation()
                self._adb_probed = True
            elif phone_ok:
                self._rot_poll_counter += 1
                if self._rot_poll_counter >= 2:
                    self._rot_poll_counter = 0
                    self._adb.query_screen_rotation()
            elif not phone_ok:
                self._adb_probed = False
                self._rot_poll_counter = 0
            ds_ok = self._dualsense.is_connected()
            landscape_ok = self._health.is_landscape(
                fw, fh, device_serial=self._config.adb_device_serial
            )
            status = (
                phone_ok,
                ds_ok,
                demo,
                landscape_ok,
                self._tracker.device,
                self._adb.supports_dual_touch,
            )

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


class AutonomyEngine:
    """Thread-safe core autonomy engine decoupled from PySide6 for Desktop & Headless Web."""

    PROFILE_PATH = Path(__file__).resolve().parent.parent / "calibration_profile.json"

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        *,
        load_models_sync: bool = False,
        on_thread_error: Optional[Callable[[str], None]] = None,
        on_watchdog_triggered: Optional[Callable[[str, str], None]] = None,
        on_alert: Optional[Callable[[Alert], None]] = None,
    ) -> None:
        self.config = config or AppConfig()
        self._state_lock = threading.RLock()
        self._frame_lock = threading.Lock()

        self._on_thread_error = on_thread_error
        self._on_watchdog_triggered = on_watchdog_triggered
        self._on_alert = on_alert

        self.adb = ADBBridge(device_serial=self.config.adb_device_serial)
        self.scrcpy = ScrcpyManager(
            window_title=self.config.scrcpy_window_title,
            max_size=self.config.scrcpy_max_size,
            bitrate=self.config.scrcpy_bitrate,
            max_fps=self.config.scrcpy_max_fps,
            bounds_cache_sec=self.config.scrcpy_bounds_cache_sec,
            device_serial=self.config.adb_device_serial,
            headless_mode=self.config.headless_mode,
            stream_rotation_deg=self.config.stream_rotation_deg,
        )
        self.tracker = VisionTracker(self.config, load_model=load_models_sync)
        self.pd = PDController(self.config)
        self.health = HealthGuard(self.config)
        self.dualsense = DualSenseGuard(
            deadzone=self.config.dualsense_deadzone,
            poll_hz=self.config.dualsense_poll_hz,
            triangle_button_index=self.config.dualsense_triangle_button,
            bookmark_debounce_sec=self.config.dualsense_bookmark_debounce_sec,
            estop_button_index=self.config.dualsense_estop_button,
            pilot_save_button_index=self.config.dualsense_pilot_save_button,
            rth_button_index=self.config.dualsense_rth_button,
            rth_hold_sec=self.config.dualsense_rth_hold_sec,
            headless_mode=self.config.headless_mode,
        )
        self.rth = RTHController(self.config)
        self.blackbox = BlackBoxRecorder(self.config)

        self._bb_stop_thread: Optional[threading.Thread] = None
        self._model_load_error: Optional[str] = None
        self._model_load_thread: Optional[threading.Thread] = None
        self._prev_cmd_tuple: Tuple[float, float, float] = (0.0, 0.0, 0.0)

        self._flight_mode: str = "FOLLOW"
        self._flight_profile: str = "BALANCED"
        self._follow_distance_pct: int = self.config.follow_distance_pct_default
        self._max_speed_pct: int = int(self.config.safe_mode_speed_limit * 100)
        self._safe_mode_enabled: bool = bool(self.config.safe_mode_enabled_default)
        self._is_tracking: bool = False
        self._rth_enabled: bool = bool(self.config.rth_enabled)
        self._rth_active: bool = False
        self._pilot_capture_mode: bool = False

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
        self._rth_last_inf_ts: float = 0.0
        self._rth_last_seq: int = 0
        self._rth_fps: float = 0.0
        self._rth_last_corr: float = 0.0
        self._rth_last_stop_reason: str = ""

        self._latest_alert: Alert = Alert("warning", "Hazırlanıyor", "Sistem başlatılıyor...")
        self._latest_raw_frame: Optional[np.ndarray] = None
        self._latest_track_res: Optional[TrackResult] = None
        self._latest_pilot_cand: Optional[Detection] = None
        self._latest_rejected_cands: List[Tuple[Detection, str]] = []
        self._latest_jpeg: Optional[bytes] = None
        self._latest_jpeg_ts: float = 0.0

        self._ui_heartbeat_ts: float = time.monotonic()
        self._watchdog_stop_event = threading.Event()
        self._watchdog_thread: Optional[threading.Thread] = None
        self._loop_stop_event = threading.Event()
        self._loop_thread: Optional[threading.Thread] = None
        self._started: bool = False

        self.capture_worker = CaptureWorker(self.scrcpy, target_fps=self.config.target_fps)
        self.inference_worker = InferenceWorker(self.tracker)
        self.health_worker = HealthPollWorker(
            self.config, self.adb, self.dualsense, self.health, self.tracker
        )

        self.load_calibration_profile()

    @property
    def _autonomy_active(self) -> bool:
        return self._is_tracking or self._rth_active

    @property
    def autonomy_active(self) -> bool:
        return self._autonomy_active

    def start(self, start_loop_thread: bool = False) -> None:
        """Start background capture, inference, health, watchdog, and optional headless loop."""
        if self._started:
            return
        self._started = True
        self._ui_heartbeat_ts = time.monotonic()
        self._watchdog_stop_event.clear()
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop, name="EngineWatchdogThread", daemon=True
        )
        self._watchdog_thread.start()

        self.dualsense.start()
        self.capture_worker.start()
        self.inference_worker.start()
        self.health_worker.start()
        self.start_model_loader_async()

        if start_loop_thread:
            self._loop_stop_event.clear()
            self._loop_thread = threading.Thread(
                target=self._headless_tick_loop, name="EngineTickThread", daemon=True
            )
            self._loop_thread.start()

    def stop(self) -> None:
        """Stop all workers, release virtual touch, and close BlackBox cleanly."""
        self._started = False
        self._loop_stop_event.set()
        if self._loop_thread is not None:
            self._loop_thread.join(timeout=2.0)
            self._loop_thread = None

        self._watchdog_stop_event.set()
        if self._watchdog_thread is not None:
            self._watchdog_thread.join(timeout=1.5)
            self._watchdog_thread = None

        try:
            self.adb.release_touch(emergency=True)
        except Exception:
            pass

        self._is_tracking = False
        self._rth_active = False
        self.dualsense.stop()
        self.capture_worker.stop()
        self.inference_worker.stop()
        self.health_worker.stop()
        self.scrcpy.close()
        self.blackbox.stop_session()

    def start_model_loader_async(self) -> None:
        if self.tracker.models_ready:
            self.tracker.warmup_models_async()
            return
        if self._model_load_thread is not None and self._model_load_thread.is_alive():
            return

        def _load_and_warmup() -> None:
            try:
                if self.config.headless_mode:
                    # Wait briefly for scrcpy first frame so Pi 4B CPU isn't saturated during initial decode
                    deadline = time.monotonic() + 5.0
                    while (
                        not self._loop_stop_event.is_set()
                        and self.scrcpy.last_fresh_frame_ts <= 0.0
                        and time.monotonic() < deadline
                    ):
                        time.sleep(0.05)
                self.tracker.load_model()
                self._model_load_error = None
                self.tracker.warmup_models_async()
            except Exception as exc:
                self._model_load_error = str(exc)
                if self._on_thread_error is not None:
                    self._on_thread_error(f"Yapay zeka modeli yüklenemedi: {exc}")

        self._model_load_thread = threading.Thread(
            target=_load_and_warmup, name="ModelLoadThread", daemon=True
        )
        self._model_load_thread.start()

    def _watchdog_loop(self) -> None:
        while not self._watchdog_stop_event.is_set():
            self._watchdog_stop_event.wait(0.05)
            if self._watchdog_stop_event.is_set():
                break
            if self._autonomy_active:
                stall = time.monotonic() - self._ui_heartbeat_ts
                if stall > self.config.ui_watchdog_timeout_sec:
                    try:
                        self.adb.release_touch(emergency=True)
                    except Exception:
                        pass
                    was_rth = self._rth_active
                    self._is_tracking = False
                    self._rth_active = False
                    self.dualsense.set_autonomous_active(False)
                    if self._on_watchdog_triggered is not None:
                        if was_rth:
                            self._on_watchdog_triggered(
                                "RTH Başarısız/İptal — Dron Havada Sabit, Kontrolü Devralın",
                                "Sistem tepki süresi aşıldı, güvenlik için durduruldu.",
                            )
                        else:
                            self._on_watchdog_triggered(
                                "Acil Hover — Kontrol Gecikmesi",
                                "Sistem tepki süresi aşıldı, sanal çubuklar bırakıldı.",
                            )

    def _headless_tick_loop(self) -> None:
        interval = 1.0 / max(10, int(self.config.target_fps))
        status_acc = 1.0  # trigger immediate initial status poll to launch scrcpy right away
        while not self._loop_stop_event.is_set():
            t0 = time.perf_counter()
            self.step_tick()
            elapsed = time.perf_counter() - t0
            status_acc += max(elapsed, interval)
            if status_acc >= 1.0:
                status_acc = 0.0
                self.poll_status_tick()
            wait_sec = interval - elapsed
            if wait_sec > 0.001:
                self._loop_stop_event.wait(wait_sec)

    # ------------------------------------------------------------------
    # Settings & Calibration Persistence (Backward Compatible)
    # ------------------------------------------------------------------
    def collect_settings_dict(self) -> dict:
        with self._state_lock:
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
                "use_ncnn_models": self.config.use_ncnn_models,
                "inference_imgsz": self.config.inference_imgsz,
                "stream_rotation_deg": self.config.stream_rotation_deg,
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

    def apply_settings_dict(self, vals: dict, save: bool = True) -> None:
        with self._state_lock:
            if "safe_mode_enabled" in vals:
                self._safe_mode_enabled = bool(vals["safe_mode_enabled"])
            for key, val in vals.items():
                if key == "safe_mode_enabled":
                    continue
                if hasattr(self.config, key):
                    cur = getattr(self.config, key)
                    try:
                        if isinstance(cur, bool):
                            cast_val: Any = bool(val)
                        elif isinstance(cur, int):
                            cast_val = int(val)
                        elif isinstance(cur, float):
                            cast_val = float(val)
                        elif isinstance(cur, str):
                            cast_val = str(val)
                        else:
                            cast_val = val
                    except (TypeError, ValueError):
                        cast_val = val
                    setattr(self.config, key, cast_val)

            if float(self.config.pilot_max_capture_height_ratio) >= 0.75:
                self.config.rth_approach_enabled = False

            self._rth_enabled = bool(self.config.rth_enabled)
            self.pd.deadzone_x_px = float(self.config.deadzone_x_px)
            self.pd.deadzone_area_ratio = float(self.config.deadzone_area_ratio)

            limit_pct = int(round(self.config.safe_mode_speed_limit * 100))
            if self._safe_mode_enabled:
                new_speed = min(self._max_speed_pct, limit_pct)
            else:
                new_speed = (
                    max(self._max_speed_pct, 80)
                    if self._max_speed_pct <= limit_pct
                    else self._max_speed_pct
                )
            self._max_speed_pct = max(20, min(100, new_speed))
            self.pd.set_speed_limit(self._max_speed_pct / 100.0)

            self.dualsense.deadzone = float(self.config.dualsense_deadzone)
            self.dualsense.rth_hold_sec = float(self.config.dualsense_rth_hold_sec)
            self.dualsense.bookmark_debounce_sec = float(self.config.dualsense_bookmark_debounce_sec)
            self.dualsense.estop_button_index = int(self.config.dualsense_estop_button)
            self.dualsense.pilot_save_button_index = int(self.config.dualsense_pilot_save_button)
            self.dualsense.triangle_button_index = int(self.config.dualsense_triangle_button)
            self.dualsense.rth_button_index = int(self.config.dualsense_rth_button)
            self.scrcpy.set_stream_rotation(int(self.config.stream_rotation_deg))

            if save:
                self.save_calibration_profile()

    def load_calibration_profile(self, path: Optional[Path] = None) -> None:
        prof_path = path or self.PROFILE_PATH
        if not prof_path.is_file():
            return
        self._loading_profile = True
        try:
            data = json.loads(prof_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return
            if "left_center_ratio" in data and len(data["left_center_ratio"]) == 2:
                self._left_center_ratio = (
                    float(data["left_center_ratio"][0]),
                    float(data["left_center_ratio"][1]),
                )
            if "right_center_ratio" in data and len(data["right_center_ratio"]) == 2:
                self._right_center_ratio = (
                    float(data["right_center_ratio"][0]),
                    float(data["right_center_ratio"][1]),
                )
            if "left_radius_ratio" in data:
                self._left_radius_ratio = float(data["left_radius_ratio"])
                self._has_custom_radii = True
            if "right_radius_ratio" in data:
                self._right_radius_ratio = float(data["right_radius_ratio"])
                self._has_custom_radii = True
            adv = data.get("advanced_settings")
            if isinstance(adv, dict):
                self.apply_settings_dict(adv, save=False)
            speed_pct = int(
                data.get("max_speed_pct", int(self.config.safe_mode_speed_limit * 100))
            )
            if self._safe_mode_enabled:
                speed_pct = min(speed_pct, int(self.config.safe_mode_speed_limit * 100))
            self._max_speed_pct = max(20, min(100, speed_pct))
            self.pd.set_speed_limit(self._max_speed_pct / 100.0)
        except Exception as exc:
            print(f"[PROFILE-LOAD] Okuma hatasi (varsayilanlar korunuyor): {exc}")
        finally:
            self._loading_profile = False

    def save_calibration_profile(self, path: Optional[Path] = None) -> None:
        if self._loading_profile:
            return
        prof_path = path or self.PROFILE_PATH
        data: Dict[str, Any] = {
            "max_speed_pct": self._max_speed_pct,
            "advanced_settings": self.collect_settings_dict(),
        }
        if self._left_center_ratio is not None:
            data["left_center_ratio"] = list(self._left_center_ratio)
        if self._right_center_ratio is not None:
            data["right_center_ratio"] = list(self._right_center_ratio)
        if self._has_custom_radii and self._left_radius_ratio is not None:
            data["left_radius_ratio"] = self._left_radius_ratio
        if self._has_custom_radii and self._right_radius_ratio is not None:
            data["right_radius_ratio"] = self._right_radius_ratio
        try:
            prof_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception as exc:
            print(f"[PROFILE-SAVE] Kayit hatasi: {exc}")

    # ------------------------------------------------------------------
    # Control Actions (used by both Desktop UI & Web UI)
    # ------------------------------------------------------------------
    def _wait_blackbox_stop(self) -> None:
        if self._bb_stop_thread is not None and self._bb_stop_thread.is_alive():
            self._bb_stop_thread.join(timeout=2.0)
        self._bb_stop_thread = None

    def _stop_blackbox_async(self) -> None:
        if not self.blackbox.is_active:
            return
        if self._bb_stop_thread is not None and self._bb_stop_thread.is_alive():
            return

        def _finish() -> None:
            self.blackbox.stop_session()

        self._bb_stop_thread = threading.Thread(
            target=_finish, name="BlackBoxStopThread", daemon=True
        )
        self._bb_stop_thread.start()

    def set_pilot_capture_mode(self, active: bool) -> None:
        with self._state_lock:
            self._pilot_capture_mode = bool(active)
            self.tracker.set_pilot_capture_mode(self._pilot_capture_mode)

    def rotate_stream(self) -> int:
        """Rotate stream by +90 degrees, restart headless pipeline, and persist in profile."""
        with self._state_lock:
            deg = self.scrcpy.rotate_stream_90()
            self.config.stream_rotation_deg = deg
            self.save_calibration_profile()
            return deg

    def get_calibration(self) -> dict:
        with self._state_lock:
            return {
                "left_center_ratio": list(
                    self._left_center_ratio or self.config.ghost_left_joystick_center_ratio
                ),
                "right_center_ratio": list(
                    self._right_center_ratio or self.config.ghost_joystick_center_ratio
                ),
                "left_radius_px": int(self._left_radius_px),
                "right_radius_px": int(self._right_radius_px),
                "left_active": self._left_center_ratio is not None,
                "right_active": self._right_center_ratio is not None,
                "stream_rotation_deg": int(self.config.stream_rotation_deg),
                "frame_w": int(self._last_frame_w),
                "frame_h": int(self._last_frame_h),
            }

    def update_calibration(self, payload: Dict[str, Any]) -> dict:
        with self._state_lock:
            if "left_center_ratio" in payload and len(payload["left_center_ratio"]) == 2:
                self._left_center_ratio = (
                    max(0.05, min(0.95, float(payload["left_center_ratio"][0]))),
                    max(0.05, min(0.95, float(payload["left_center_ratio"][1]))),
                )
            if "right_center_ratio" in payload and len(payload["right_center_ratio"]) == 2:
                self._right_center_ratio = (
                    max(0.05, min(0.95, float(payload["right_center_ratio"][0]))),
                    max(0.05, min(0.95, float(payload["right_center_ratio"][1]))),
                )
            if "left_radius_px" in payload:
                self._left_radius_px = max(10, min(400, int(payload["left_radius_px"])))
                self._has_custom_radii = True
            if "right_radius_px" in payload:
                self._right_radius_px = max(10, min(400, int(payload["right_radius_px"])))
                self._has_custom_radii = True
            if "stream_rotation_deg" in payload:
                deg = self.scrcpy.set_stream_rotation(int(payload["stream_rotation_deg"]))
                self.config.stream_rotation_deg = deg
            self.save_calibration_profile()
            return self.get_calibration()

    def lock_pilot(self) -> Tuple[bool, str]:
        with self._state_lock:
            prof, err_msg = self.tracker.capture_pilot_profile()
            if prof is None:
                return (False, err_msg or "Uygun pilot adayı bulunamadı.")
            self._pilot_capture_mode = False
            self.tracker.set_pilot_capture_mode(False)
            self._latest_alert = Alert("ok", "Pilot Kaydedildi", "Pilot profili belleğe kilitlendi.")
            return (True, "Pilot profili belleğe kilitlendi.")

    def reset_pilot(self) -> None:
        with self._state_lock:
            self.tracker.clear_pilot_profile()

    def set_tracking(self, active: bool) -> Tuple[bool, str]:
        with self._state_lock:
            if active:
                if self._rth_active:
                    return (False, "Eve dönüş etkinken takip başlatılamaz.")
                self._wait_blackbox_stop()
                self.adb.clear_estop_latch()
                self.pd.reset()
                self._prev_cmd_tuple = (0.0, 0.0, 0.0)
                self._ui_heartbeat_ts = time.monotonic()
                self._is_tracking = True
                self.dualsense.set_autonomous_active(True)
                if not self.blackbox.is_active and self.config.blackbox_enabled:
                    self.blackbox.start_session(
                        {
                            "profile": self._flight_profile,
                            "flight_mode": self._flight_mode,
                            "demo_mode": self.scrcpy.is_demo_mode,
                            "speed_limit_pct": self.pd.speed_limit_pct,
                        }
                    )
                return (True, "Takip başlatıldı.")

            self._is_tracking = False
            self.dualsense.set_autonomous_active(False)
            ok = self.adb.release_touch(emergency=False)
            if not self._autonomy_active:
                self._stop_blackbox_async()
            return (ok, "Takip durduruldu." if ok else "Sanal çubuklar bırakılamadı!")

    def toggle_tracking(self) -> Tuple[bool, str]:
        return self.set_tracking(not self._is_tracking)

    def trigger_rth(self) -> Tuple[bool, str]:
        with self._state_lock:
            if self._rth_active:
                return (True, "Eve dönüş zaten aktif.")
            if not self._rth_enabled:
                return (False, "Önce ayarlardan Hibrit Eve Dönüş özelliğini açın.")
            if not self.tracker.models_ready:
                return (False, "Yapay zeka modelleri henüz hazırlanıyor, biraz bekleyin.")
            if not self.scrcpy.is_demo_mode and self._joystick_center is None:
                return (False, "Sağ kontrol çubuğu merkezi henüz ayarlanmadı.")

            self._wait_blackbox_stop()
            self._is_tracking = False
            self._yaw_search_active = False
            self._was_coasting = False
            self.tracker.set_yaw_search_active(False)
            self.tracker.set_ego_motion_px(0.0)
            self.tracker.clear_target()
            self.adb.clear_estop_latch()
            self.tracker.set_active_model_mode("pose")
            self.inference_worker.clear_latest_result()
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
            if not self.blackbox.is_active and self.config.blackbox_enabled:
                self.blackbox.start_session(
                    {
                        "profile": self._flight_profile,
                        "flight_mode": "RTH",
                        "demo_mode": self.scrcpy.is_demo_mode,
                        "speed_limit_pct": self.pd.speed_limit_pct,
                    }
                )
            safe_mode_active = self.pd.speed_limit_pct <= (
                self.config.safe_mode_speed_limit + 1e-6
            )
            self.rth.start(self.tracker.pilot_profile, safe_mode_active=safe_mode_active)
            return (True, "Eve dönüş başlatıldı.")

    def cancel_rth(self, stop_reason: str = "USER_CANCEL", emergency: bool = False) -> Tuple[bool, str]:
        with self._state_lock:
            self._rth_last_stop_reason = stop_reason
            if self.rth.is_active:
                self.rth.cancel(stop_reason, is_emergency=emergency)
            rel_ok = self.adb.release_touch(emergency=emergency)
            self._rth_active = False
            self.dualsense.set_autonomous_active(False)
            self.tracker.set_active_model_mode("det")
            self.inference_worker.clear_latest_result()
            if not self._autonomy_active:
                self._stop_blackbox_async()
            if stop_reason in ("PILOT_FOUND", "PILOT_REACHED"):
                self._latest_alert = Alert(
                    "ok", "Pilot Bulundu", "Pilot onaylandı, dron havada sabit."
                )
            else:
                self._latest_alert = Alert(
                    "critical",
                    "RTH Başarısız/İptal — Dron Havada Sabit, Kontrolü Devralın",
                    "Eve dönüş durduruldu, kontrolü devralın.",
                )
            return (rel_ok, "Eve dönüş durduruldu.")

    def emergency_stop(self) -> Tuple[bool, str]:
        with self._state_lock:
            if self._rth_active:
                return self.cancel_rth("USER_CANCEL", emergency=True)
            self._is_tracking = False
            self.dualsense.set_autonomous_active(False)
            ok = self.adb.release_touch(emergency=True)
            self._stop_blackbox_async()
            self._latest_alert = Alert(
                "critical",
                "Acil Durdurma Etkin",
                "Tüm sanal çubuklar bırakıldı, dron havada sabit.",
            )
            return (ok, "Acil durdurma uygulandı.")

    def shutdown_system(
        self, shutdown_executor: Optional[Callable[[], Any]] = None
    ) -> dict:
        """Stop autonomy, flush/close BlackBox CSV safely, and invoke OS shutdown."""
        self.emergency_stop()
        self._wait_blackbox_stop()
        self.blackbox.stop_session()
        self.stop()

        if shutdown_executor is not None:
            shutdown_executor()
        elif sys.platform.startswith("linux"):
            subprocess.Popen(["sudo", "shutdown", "-h", "now"])
        return {"ok": True, "message": "Yer istasyonu güvenli şekilde kapatılıyor."}

    # ------------------------------------------------------------------
    # Tick & Snapshot / Annotated MJPEG
    # ------------------------------------------------------------------
    def _sync_default_joystick_geometry(self, fw: int, fh: int) -> None:
        if fw <= 0 or fh <= 0:
            return
        if self._right_center_ratio is not None:
            self._joystick_center = (
                self._right_center_ratio[0] * fw,
                self._right_center_ratio[1] * fh,
            )
        elif self._joystick_center is None:
            self._joystick_center = (
                self.config.ghost_joystick_center_ratio[0] * fw,
                self.config.ghost_joystick_center_ratio[1] * fh,
            )
        if self._left_center_ratio is not None:
            self._left_joystick_center = (
                self._left_center_ratio[0] * fw,
                self._left_center_ratio[1] * fh,
            )
        elif self._left_joystick_center is None:
            self._left_joystick_center = (
                self.config.ghost_left_joystick_center_ratio[0] * fw,
                self.config.ghost_left_joystick_center_ratio[1] * fh,
            )

    def poll_status_tick(self) -> None:
        is_streaming = self._fps_smooth > 0.0 and self._last_frame_w > 0
        self.health_worker.set_context(
            self.scrcpy.is_demo_mode,
            self._autonomy_active,
            self._last_frame_w,
            self._last_frame_h,
            is_streaming=is_streaming,
        )
        (phone_ok, _ds_ok, is_demo, _landscape_ok, _dev, _dual), alert = (
            self.health_worker.get_latest()
        )
        if self._model_load_error:
            self._latest_alert = Alert("critical", "Model Yükleme Hatası", self._model_load_error)
        elif not self.tracker.models_ready and phone_ok and is_streaming and alert.severity != "critical":
            self._latest_alert = Alert(
                "warning", "Modeller Hazırlanıyor", "Yapay zeka modelleri yükleniyor..."
            )
        else:
            self._latest_alert = alert

        if not phone_ok and self._scrcpy_started and not is_demo:
            self._scrcpy_started = False
            self.scrcpy.stop_live_scrcpy()
        elif phone_ok and not self._scrcpy_started and not is_demo:
            self._scrcpy_started = True
            self.scrcpy.start_live_scrcpy()

    def step_tick(self) -> None:
        self._ui_heartbeat_ts = time.monotonic()
        now = time.perf_counter()
        dt = max(1e-4, now - self._last_tick_ts)
        self._last_tick_ts = now

        _lx, _ly, _rx, _ry, _ds_active = self.dualsense.poll()
        if self.dualsense.consume_estop_event():
            if self._rth_active:
                self.cancel_rth("USER_CANCEL", emergency=False)
            else:
                self.emergency_stop()
            return
        if self.dualsense.consume_rth_hold_event():
            if self._rth_active:
                self.cancel_rth("USER_CANCEL", emergency=True)
            else:
                self.trigger_rth()
            return
        if self.dualsense.consume_disconnect_event() and self._autonomy_active:
            if self._rth_active:
                self.cancel_rth("GAMEPAD_DISCONNECT", emergency=True)
            else:
                self.emergency_stop()
            return
        if self.dualsense.consume_override_event():
            if self._rth_active:
                self.cancel_rth("STICK_OVERRIDE", emergency=True)
            elif self._is_tracking:
                self.set_tracking(False)
        if self.dualsense.consume_bookmark_event() and self.blackbox.is_active:
            self.blackbox.trigger_incident("MANUAL_BOOKMARK", "DualSense Ucgen tusu")
        if self.dualsense.consume_pilot_save_event():
            self.lock_pilot()

        demo_mode = self.scrcpy.is_demo_mode
        if demo_mode:
            ok, frame = self.scrcpy.read_frame()
            frame_ts = time.monotonic()
        else:
            ok, frame, frame_ts = self.capture_worker.get_latest_frame_with_ts()

        if not ok or frame is None:
            return

        fh, fw = frame.shape[:2]
        self._last_frame_h, self._last_frame_w = fh, fw
        self._sync_default_joystick_geometry(fw, fh)

        need_ai = self._is_tracking or self._rth_active or self._pilot_capture_mode
        if need_ai:
            self.inference_worker.submit_frame(frame, frame_ts=frame_ts)
            track_res, inf_ms, result_ts = self.inference_worker.get_latest_result()
        else:
            track_res = TrackResult(
                detections=[], locked_target=None, target_lost=False, missing_duration_sec=0.0
            )
            inf_ms = 0.0
            result_ts = 0.0

        pilot_cand = None
        rejected_cands: List[Tuple[Detection, str]] = []
        if self._pilot_capture_mode:
            pilot_cand = self.tracker.get_active_pilot_candidate(
                fw, fh, track_res.detections
            )
            _, rejected_cands = self.tracker.get_pilot_candidate_diagnostics(
                fw, fh, track_res.detections
            )

        inst_fps = 1.0 / dt
        self._fps_smooth = (
            inst_fps if self._fps_smooth == 0.0 else (0.85 * self._fps_smooth + 0.15 * inst_fps)
        )

        # Headless RTH / Tracking control execution
        ref_ts = track_res.frame_ts if track_res.frame_ts > 0.0 else result_ts
        inference_stale = (
            ref_ts > 0.0
            and (time.monotonic() - ref_ts) > self.config.inference_stale_timeout_sec
        )
        if (
            self._is_tracking
            and not inference_stale
            and track_res.locked_target is not None
            and self.tracker.target_area
            and self._joystick_center is not None
        ):
            jcx, jcy = self._joystick_center
            ljcx, ljcy = (
                self._left_joystick_center
                if self._left_joystick_center is not None
                else (None, None)
            )
            tgt = track_res.locked_target
            pd_out = self.pd.compute(
                target_cx=tgt.cx,
                current_area=tgt.area,
                target_area=self.tracker.target_area,
                frame_width=fw,
                joy_cx=jcx,
                joy_cy=jcy,
                dt=dt,
                left_joy_cx=ljcx,
                left_joy_cy=ljcy,
                current_height=tgt.height,
                target_height=self.tracker.target_height,
            )
            if not demo_mode:
                rx = max(0.0, min(float(fw - 1), pd_out.touch_x))
                ry = max(0.0, min(float(fh - 1), pd_out.touch_y))
                if pd_out.left_touch_x is not None and pd_out.left_touch_y is not None:
                    lx_pt = max(0.0, min(float(fw - 1), pd_out.left_touch_x))
                    ly_pt = max(0.0, min(float(fh - 1), pd_out.left_touch_y))
                    self.adb.send_dual_touch((lx_pt, ly_pt), (rx, ry), fw, fh, autonomous=True)
                else:
                    self.adb.send_touch_move(rx, ry, fw, fh)
        elif self._rth_active and not inference_stale and self._joystick_center is not None:
            rth_out = self.rth.step(frame, track_res.detections)
            self._rth_last_corr = rth_out.matched_corr
            if rth_out.finished:
                is_ok = rth_out.stop_reason in ("PILOT_FOUND", "PILOT_REACHED")
                self.cancel_rth(rth_out.stop_reason, emergency=not is_ok)
            else:
                jcx, jcy = self._joystick_center
                ljcx, ljcy = (
                    self._left_joystick_center
                    if self._left_joystick_center is not None
                    else (None, None)
                )
                if rth_out.state == "VISUAL_APPROACH" and rth_out.matched_det is not None:
                    pd_out = self.pd.compute_approach_step(
                        target_cx=rth_out.matched_det.cx,
                        frame_width=fw,
                        pitch_pct=rth_out.pitch_pct,
                        dt=dt,
                        joystick_center_x=jcx,
                        joystick_center_y=jcy,
                        left_center_x=ljcx,
                        left_center_y=ljcy,
                    )
                else:
                    pd_out = self.pd.apply_open_loop_slew(
                        0.0,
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
                    rx = max(0.0, min(float(fw - 1), pd_out.touch_x))
                    ry = max(0.0, min(float(fh - 1), pd_out.touch_y))
                    if pd_out.left_touch_x is not None and pd_out.left_touch_y is not None:
                        lx_pt = max(0.0, min(float(fw - 1), pd_out.left_touch_x))
                        ly_pt = max(0.0, min(float(fh - 1), pd_out.left_touch_y))
                        self.adb.send_dual_touch((lx_pt, ly_pt), (rx, ry), fw, fh, autonomous=True)
                    else:
                        self.adb.send_touch_move(rx, ry, fw, fh, autonomous=True)

        if self.blackbox.is_active:
            bb_sample = BlackBoxSample(
                timestamp_ms=int(time.time() * 1000),
                dt_ms=dt * 1000.0,
                frame_age_ms=0.0,
                yolo_inf_ms=inf_ms,
                adb_write_ms=0.0,
                dropped_frames=self.scrcpy.dropped_frames,
                track_state=track_res.track_state,
                rth_state=self.rth.state if self._rth_active else "",
                rth_fps=self._rth_fps if self._rth_active else 0.0,
                pilot_hist_corr=self._rth_last_corr if self._rth_active else 0.0,
                rth_stop_reason=self._rth_last_stop_reason,
            )
            self.blackbox.submit_sample(bb_sample, None)

        with self._frame_lock:
            self._latest_raw_frame = frame
            self._latest_track_res = track_res
            self._latest_pilot_cand = pilot_cand
            self._latest_rejected_cands = rejected_cands

    def get_latest_jpeg(self, quality: int = 75) -> Optional[bytes]:
        """Return JPEG bytes; passthrough raw MJPEG without re-encoding when idle."""
        need_overlay = (
            self._is_tracking
            or self._rth_active
            or self._pilot_capture_mode
            or self.tracker.pilot_profile is not None
        )
        if not need_overlay:
            raw_jpg = self.scrcpy.get_latest_raw_jpeg()
            if raw_jpg is not None:
                return raw_jpg

        with self._frame_lock:
            frame = self._latest_raw_frame
            track_res = self._latest_track_res
            pilot_cand = self._latest_pilot_cand
            rejected = list(self._latest_rejected_cands)

        if frame is None:
            return None

        canvas = frame.copy()
        if track_res is not None:
            locked_id = (
                track_res.locked_target.track_id
                if track_res.locked_target is not None
                else None
            )
            for det in track_res.detections:
                is_locked = locked_id is not None and det.track_id == locked_id
                color = (48, 209, 88) if is_locked else (255, 160, 10)
                cv2.rectangle(
                    canvas,
                    (int(det.x1), int(det.y1)),
                    (int(det.x2), int(det.y2)),
                    color,
                    2,
                )

        if self._pilot_capture_mode:
            for rc, reason in rejected:
                x1, y1, x2, y2 = int(rc.x1), int(rc.y1), int(rc.x2), int(rc.y2)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (10, 159, 255), 2)
                cv2.putText(
                    canvas,
                    reason,
                    (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (10, 159, 255),
                    2,
                )
            if pilot_cand is not None:
                x1, y1, x2, y2 = (
                    int(pilot_cand.x1),
                    int(pilot_cand.y1),
                    int(pilot_cand.x2),
                    int(pilot_cand.y2),
                )
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (10, 214, 255), 3)
                pct = int(round(float(getattr(pilot_cand, "conf", 0.0)) * 100))
                cv2.putText(
                    canvas,
                    f"PILOT ADAYI (%{pct})",
                    (x1, max(18, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (10, 214, 255),
                    2,
                )

        if self.tracker.pilot_profile is not None:
            cv2.rectangle(canvas, (12, 12), (190, 42), (48, 209, 88), -1)
            cv2.putText(
                canvas,
                "PILOT KILITLI",
                (22, 33),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (15, 15, 18),
                2,
            )

        ok, enc = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            return None
        return bytes(enc)

    def get_status_snapshot(self) -> dict:
        """Return non-technical plain-Turkish status dictionary for Web UI."""
        (phone_ok, ds_ok, is_demo, _landscape_ok, _dev, _dual), _health_alert = (
            self.health_worker.get_latest()
        )
        bat = self.health._cached_battery
        if self._rth_active:
            phase = "Eve Dönüş Etkin"
        elif self._is_tracking:
            phase = "Otomatik Takip Etkin"
        elif self._pilot_capture_mode:
            phase = "Pilot Kayıt Modu Açık"
        else:
            phase = "Hazır — Beklemede"

        alert = self._latest_alert
        return {
            "phone_connected": bool(phone_ok),
            "demo_mode": bool(is_demo),
            "gamepad_connected": bool(ds_ok),
            "phone_battery_pct": bat,
            "flight_phase": phase,
            "is_tracking": bool(self._is_tracking),
            "rth_active": bool(self._rth_active),
            "rth_enabled": bool(self._rth_enabled),
            "pilot_locked": self.tracker.pilot_profile is not None,
            "pilot_capture_mode": bool(self._pilot_capture_mode),
            "safe_mode_enabled": bool(self._safe_mode_enabled),
            "models_ready": bool(self.tracker.models_ready),
            "stream_rotation_deg": int(self.config.stream_rotation_deg),
            "frame_w": int(self._last_frame_w),
            "frame_h": int(self._last_frame_h),
            "stream_rate": round(
                float(
                    self.scrcpy._headless_stream_fps
                    if self.scrcpy._headless_stream_fps > 0.0
                    else self._fps_smooth
                ),
                1,
            ),
            "stream_ms": round(float(self.scrcpy._headless_frame_ms), 1),
            "is_landscape": bool(_landscape_ok),
            "alert_severity": alert.severity,
            "alert_title": alert.title,
            "alert_message": alert.instruction,
        }
