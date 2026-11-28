"""Main window, QThread vision/control loop, calibration profile persistence, and FSM."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional, Tuple

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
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
from core.dualsense_guard import DualSenseGuard
from core.health_guard import Alert, HealthGuard
from core.pd_controller import PDController, PDOutput
from core.scrcpy_manager import ScrcpyManager
from core.tts_narrator import TTSNarrator
from core.vision_tracker import Detection, VisionTracker
from ui.video_canvas import VideoCanvas
from ui.wizard_panel import WizardPanel


class AutonomyWorker(QThread):
    """Background worker running capture -> YOLO+ByteTrack -> PD -> ADB at up to 60 FPS."""

    frame_ready = Signal(object, list, object, object, float, float)
    hardware_status = Signal(bool, bool, bool, bool, str)  # phone, ds, demo, landscape, device
    health_alert = Signal(object)
    target_lost_triggered = Signal()
    freeze_triggered = Signal(object)

    def __init__(
        self,
        config: AppConfig,
        adb: ADBBridge,
        scrcpy: ScrcpyManager,
        tracker: VisionTracker,
        pd: PDController,
        dualsense: DualSenseGuard,
        health: HealthGuard,
    ) -> None:
        super().__init__()
        self.config = config
        self.adb = adb
        self.scrcpy = scrcpy
        self.tracker = tracker
        self.pd = pd
        self.dualsense = dualsense
        self.health = health

        self._running = True
        self._is_tracking = False
        self._joystick_center: Optional[Tuple[float, float]] = None
        self._left_joystick_center: Optional[Tuple[float, float]] = None
        self._last_frame_w = 0
        self._last_frame_h = 0

    def set_tracking(self, active: bool) -> None:
        self._is_tracking = active
        if active:
            self.pd.reset()
        else:
            self.adb.release_touch()

    def set_joystick_center(self, center: Optional[Tuple[float, float]]) -> None:
        self._joystick_center = center

    def set_left_joystick_center(self, center: Optional[Tuple[float, float]]) -> None:
        self._left_joystick_center = center

    def stop_worker(self) -> None:
        self._running = False
        self.set_tracking(False)

    def run(self) -> None:
        last_health_check = 0.0
        last_loop_ts = time.perf_counter()
        fps_smooth = 0.0
        target_interval = 1.0 / max(1, self.config.target_fps)

        while self._running:
            loop_start = time.perf_counter()
            dt = max(1e-4, loop_start - last_loop_ts)
            last_loop_ts = loop_start

            demo_mode = self.scrcpy.is_demo_mode
            ok, frame = self.scrcpy.read_frame()

            if ok and frame is not None:
                self.health.mark_frame_received()
                fh, fw = frame.shape[:2]
                self._last_frame_w = fw
                self._last_frame_h = fh

                track_res = self.tracker.update(frame)
                pd_out: Optional[PDOutput] = None

                if self._is_tracking and track_res.target_lost:
                    self._is_tracking = False
                    self.adb.release_touch()
                    self.target_lost_triggered.emit()

                if (
                    self._is_tracking
                    and track_res.locked_target is not None
                    and self._joystick_center is not None
                    and self.tracker.target_area is not None
                ):
                    if fh > fw:
                        self._is_tracking = False
                        self.adb.release_touch()
                    else:
                        jcx, jcy = self._joystick_center
                        ljcx, ljcy = (
                            self._left_joystick_center
                            if self._left_joystick_center is not None
                            else (None, None)
                        )
                        target_cx = (
                            track_res.smooth_cx
                            if track_res.smooth_cx is not None
                            else track_res.locked_target.cx
                        )
                        target_area_now = (
                            track_res.smooth_area
                            if track_res.smooth_area is not None
                            else track_res.locked_target.area
                        )
                        pd_out = self.pd.compute(
                            target_cx=target_cx,
                            current_area=target_area_now,
                            target_area=self.tracker.target_area,
                            frame_width=fw,
                            joy_cx=jcx,
                            joy_cy=jcy,
                            dt=dt,
                            left_joy_cx=ljcx,
                            left_joy_cy=ljcy,
                        )
                        if not demo_mode:
                            if (
                                self.pd.mode == "CIRCLE"
                                and pd_out.left_touch_x is not None
                                and pd_out.left_touch_y is not None
                            ):
                                self.adb.send_dual_touch(
                                    (pd_out.left_touch_x, pd_out.left_touch_y),
                                    (pd_out.touch_x, pd_out.touch_y),
                                    fw,
                                    fh,
                                )
                            else:
                                self.adb.send_touch_move(
                                    pd_out.touch_x, pd_out.touch_y, fw, fh
                                )

                latency_ms = (time.perf_counter() - loop_start) * 1000.0
                inst_fps = 1.0 / max(dt, 1e-4)
                fps_smooth = (
                    inst_fps if fps_smooth == 0.0 else (0.85 * fps_smooth + 0.15 * inst_fps)
                )
                self.frame_ready.emit(
                    frame,
                    track_res.detections,
                    track_res.locked_target,
                    pd_out,
                    fps_smooth,
                    latency_ms,
                )
            else:
                freeze_alert = self.health.check_frame_freeze(is_flying=self._is_tracking)
                if freeze_alert is not None and self._is_tracking:
                    self._is_tracking = False
                    self.adb.release_touch()
                    self.freeze_triggered.emit(freeze_alert)

            now_mono = time.monotonic()
            if (now_mono - last_health_check) >= self.config.health_poll_interval_sec:
                last_health_check = now_mono
                dev_state = self.adb.get_device_state()
                phone_ok = dev_state == "device"
                if phone_ok:
                    self.adb.query_screen_size()
                    if self.adb.touch_device is None:
                        self.adb.query_touch_device()
                ds_ok = self.dualsense.is_connected()
                landscape_ok = (
                    self._last_frame_w >= self._last_frame_h
                    if self._last_frame_w > 0
                    else True
                )
                self.hardware_status.emit(
                    phone_ok or demo_mode, ds_ok, demo_mode, landscape_ok, self.tracker.device
                )

                alert = self.health.evaluate_device_health(
                    device_state=dev_state,
                    is_demo_mode=demo_mode,
                    is_flying=self._is_tracking,
                    frame_w=self._last_frame_w,
                    frame_h=self._last_frame_h,
                )
                self.health_alert.emit(alert)

            elapsed = time.perf_counter() - loop_start
            if elapsed < target_interval:
                time.sleep(target_interval - elapsed)


class MainWindow(QMainWindow):
    """Top-level Apple Pro / Linear Dark command center window."""

    dualsense_override_signal = Signal()
    manual_flight_signal = Signal(bool)

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        super().__init__()
        self.config = config or AppConfig()
        self.setWindowTitle("DJI Neo Autonomy")
        self.resize(1380, 820)

        self.adb = ADBBridge()
        self.scrcpy = ScrcpyManager(
            window_title=self.config.scrcpy_window_title,
            max_size=self.config.scrcpy_max_size,
            bitrate=self.config.scrcpy_bitrate,
        )
        self.tracker = VisionTracker(self.config, load_model=True)
        self.pd = PDController(self.config)
        self.health = HealthGuard(self.config)
        self.tts = TTSNarrator(enabled=True, cooldown_sec=self.config.tts_cooldown_sec)
        self.dualsense = DualSenseGuard(
            on_override_triggered=self.dualsense_override_signal.emit,
            on_manual_sticks=self._on_dualsense_manual_sticks,
            deadzone=self.config.dualsense_deadzone,
            poll_hz=self.config.dualsense_poll_hz,
        )

        self._step: int = 1
        self._flight_mode: str = "FOLLOW"
        self._is_tracking: bool = False
        self._joystick_center: Optional[Tuple[float, float]] = None
        self._left_joystick_center: Optional[Tuple[float, float]] = None
        self._left_radius_px: int = self.config.joystick_max_radius_px
        self._right_radius_px: int = self.config.joystick_max_radius_px
        self._last_frame_w: int = 0
        self._last_frame_h: int = 0
        self._phone_announced: bool = False
        self._last_voice_alert: str = ""

        self._build_ui()
        self._wire_signals()

        self.dualsense.start()
        self.worker = AutonomyWorker(
            self.config,
            self.adb,
            self.scrcpy,
            self.tracker,
            self.pd,
            self.dualsense,
            self.health,
        )
        self.worker.frame_ready.connect(self._on_frame_ready)
        self.worker.hardware_status.connect(self._on_hardware_status)
        self.worker.health_alert.connect(self._on_health_alert)
        self.worker.target_lost_triggered.connect(self._on_target_lost)
        self.worker.freeze_triggered.connect(self._on_freeze_alert)

        self._load_calibration_profile()
        self.worker.start()

    def _build_ui(self) -> None:
        central = QWidget()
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

        self.demo_btn = QPushButton("Demo Video (.mp4)")
        self.demo_btn.setStyleSheet(
            "QPushButton { background: #1F2229; color: #F5F5F7; "
            "border: 1px solid rgba(255,255,255,0.08); border-radius: 7px; "
            "padding: 6px 12px; font-size: 12px; font-weight: 500; }"
            "QPushButton:hover { background: #282C35; }"
        )
        self.demo_btn.clicked.connect(self._on_open_demo_video)
        top_bar.addWidget(self.demo_btn)

        self.tts_cb = QCheckBox("Sesli Rehber")
        self.tts_cb.setChecked(True)
        self.tts_cb.setStyleSheet("QCheckBox { color: #A1A1AA; font-size: 12px; font-weight: 500; }")
        self.tts_cb.toggled.connect(self.tts.set_enabled)
        top_bar.addWidget(self.tts_cb)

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
        self.canvas.joystick_radius_changed.connect(self._on_joystick_radius_changed)
        self.wizard.joystick_radius_changed.connect(self._on_joystick_radius_changed)
        self.wizard.recalibrate_requested.connect(self._on_recalibrate)
        self.wizard.toggle_tracking_requested.connect(self._toggle_tracking)
        self.wizard.pd_params_changed.connect(self._on_pd_params_changed)
        self.wizard.flight_mode_changed.connect(self._on_flight_mode_changed)
        self.wizard.orbit_params_changed.connect(self._on_orbit_params_changed)
        self.wizard.flight_profile_changed.connect(self._on_flight_profile_changed)
        self.wizard.expo_changed.connect(self.pd.set_expo_factor)
        self.dualsense_override_signal.connect(self._on_dualsense_override)
        self.manual_flight_signal.connect(self._on_manual_flight_ui)

        QShortcut(QKeySequence(Qt.Key.Key_Space), self, self._toggle_tracking)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, self.emergency_stop)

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

        left_rad = int(data.get("left_radius", self.config.joystick_max_radius_px))
        right_rad = int(data.get("right_radius", self.config.joystick_max_radius_px))
        self._apply_radii(left_rad, right_rad, save=False)

        lc = data.get("left_center")
        rc = data.get("right_center")
        if isinstance(lc, list) and len(lc) == 2:
            self._left_joystick_center = (float(lc[0]), float(lc[1]))
            self.canvas.set_left_joystick_center(self._left_joystick_center)
            self.worker.set_left_joystick_center(self._left_joystick_center)
        if isinstance(rc, list) and len(rc) == 2:
            self._joystick_center = (float(rc[0]), float(rc[1]))
            self.canvas.set_joystick_center(self._joystick_center)
            self.worker.set_joystick_center(self._joystick_center)

    def _save_calibration_profile(self) -> None:
        payload = {
            "left_center": list(self._left_joystick_center)
            if self._left_joystick_center is not None
            else None,
            "right_center": list(self._joystick_center)
            if self._joystick_center is not None
            else None,
            "left_radius": self._left_radius_px,
            "right_radius": self._right_radius_px,
        }
        try:
            self._profile_path().write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
        except OSError:
            pass

    def _apply_radii(self, left_rad: int, right_rad: int, save: bool = True) -> None:
        self._left_radius_px = left_rad
        self._right_radius_px = right_rad
        self.pd.set_joystick_radii(left_rad, right_rad)
        self.canvas.set_joystick_radii(left_rad, right_rad)
        self.wizard.set_joystick_radii(left_rad, right_rad)
        if save:
            self._save_calibration_profile()

    def _on_joystick_radius_changed(self, side: str, new_radius: int) -> None:
        if side == "LEFT":
            self._apply_radii(new_radius, self._right_radius_px, save=True)
        else:
            self._apply_radii(self._left_radius_px, new_radius, save=True)

    # ------------------------------------------------------------------
    # FSM & Event Handlers
    # ------------------------------------------------------------------
    def _set_step(self, step: int) -> None:
        self._step = step
        self.canvas.set_step(step)
        self.wizard.set_step(step)

    def _on_open_demo_video(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Demo Video Seç (.mp4 / .mov)",
            "",
            "Video Dosyaları (*.mp4 *.mov *.avi);;Tüm Dosyalar (*)",
        )
        if not file_path:
            return
        if self.scrcpy.start_demo_video(file_path):
            self.canvas.set_critical_overlay("")
            self.tts.speak("Demo video modu aktif.")
            if self._step == 1:
                self._set_step(3 if self._joystick_center is not None else 2)

    def _on_hardware_status(
        self,
        phone_ok: bool,
        ds_ok: bool,
        demo_mode: bool,
        landscape_ok: bool,
        compute_device: str,
    ) -> None:
        self.wizard.set_status_dots(phone_ok, ds_ok, landscape_ok, compute_device)

        if phone_ok and not self._phone_announced and not demo_mode:
            self._phone_announced = True
            self.scrcpy.start_live_scrcpy()
            if not ds_ok:
                self.tts.speak("Telefon bağlandı, şimdi DualSense kontrolcüsünü bağlayın")

        if self._step == 1 and (demo_mode or (phone_ok and ds_ok)):
            next_step = 3 if self._joystick_center is not None else 2
            self._set_step(next_step)

    def _on_health_alert(self, alert: Alert) -> None:
        self.wizard.set_alert(alert)
        if alert.severity == "critical":
            if alert.voice_msg and alert.voice_msg != self._last_voice_alert:
                self._last_voice_alert = alert.voice_msg
                self.tts.speak(alert.voice_msg)
        else:
            self._last_voice_alert = ""

    def _on_canvas_clicked(self, fx: float, fy: float, fw: int, fh: int) -> None:
        orient_alert = self.health.check_orientation(fw, fh)
        if orient_alert is not None:
            self.wizard.set_alert(orient_alert)
            self.tts.speak(orient_alert.voice_msg, force=True)
            return

        if self._step == 2:
            if self._flight_mode in ("CIRCLE", "MANUAL") and fx < (fw * 0.5):
                click_alert = self.health.validate_left_joystick_click(fx, fy, fw, fh)
                if click_alert is not None:
                    self.wizard.set_alert(click_alert)
                    self.tts.speak(click_alert.voice_msg, force=True)
                    return

                self._left_joystick_center = (fx, fy)
                self.canvas.set_left_joystick_center(self._left_joystick_center)
                self.worker.set_left_joystick_center(self._left_joystick_center)
                self._save_calibration_profile()
                if self._joystick_center is not None:
                    self._set_step(3)
                    self.tts.speak("Joystickler kalibre edildi")
                return

            click_alert = self.health.validate_joystick_click(fx, fy, fw, fh)
            if click_alert is not None:
                self.wizard.set_alert(click_alert)
                self.tts.speak(click_alert.voice_msg, force=True)
                return

            self._joystick_center = (fx, fy)
            self.canvas.set_joystick_center(self._joystick_center)
            self.worker.set_joystick_center(self._joystick_center)
            self._save_calibration_profile()
            if self._flight_mode == "FOLLOW" or self._left_joystick_center is not None:
                self._set_step(3)
                self.tts.speak("Joystick kalibre edildi")

        elif self._step in (3, 4) and self._flight_mode != "MANUAL":
            chosen = self.tracker.select_target_at(fx, fy)
            if chosen is not None:
                self._set_step(4)
                self.tts.speak("Hedef kilitlendi")

    def _on_recalibrate(self) -> None:
        self._set_tracking(False)
        self._joystick_center = None
        self._left_joystick_center = None
        self.canvas.set_joystick_center(None)
        self.canvas.set_left_joystick_center(None)
        self.worker.set_joystick_center(None)
        self.worker.set_left_joystick_center(None)
        self.tracker.clear_target()
        self._save_calibration_profile()
        self._set_step(2)

    def _on_flight_mode_changed(self, mode: str) -> None:
        self._set_tracking(False)
        self._flight_mode = mode
        self.canvas.set_flight_mode(mode)
        if mode in ("FOLLOW", "CIRCLE"):
            self.pd.set_mode(mode)
        if mode in ("CIRCLE", "MANUAL") and self._step >= 3 and self._left_joystick_center is None:
            self._set_step(2)

    def _on_orbit_params_changed(self, direction: int, speed_pct: float) -> None:
        self.pd.set_orbit_direction(direction)
        self.pd.set_orbit_speed(speed_pct)

    def _on_flight_profile_changed(self, profile: str) -> None:
        presets = {
            "CINEMATIC": (0.20, 0.10, 0.55, 0.65),
            "BALANCED": (0.25, 0.12, 0.45, 0.80),
            "DYNAMIC": (0.45, 0.25, 0.20, 1.40),
        }
        a_pos, a_area, expo, slew = presets.get(profile, presets["CINEMATIC"])
        self.tracker.set_ema_alphas(a_pos, a_area)
        self.pd.set_expo_factor(expo)
        self.pd.set_slew_rate(slew)

    def _toggle_tracking(self) -> None:
        if self._step != 4 or self._flight_mode == "MANUAL":
            return
        self._set_tracking(not self._is_tracking)

    def _set_tracking(self, active: bool) -> None:
        self._is_tracking = active
        self.dualsense.set_autonomous_active(active)
        self.worker.set_tracking(active)
        self.canvas.set_tracking_active(active)
        self.wizard.set_tracking_active(active)
        if active:
            self.wizard.set_manual_flight_active(False)
            self.canvas.set_manual_active(False)
            self.canvas.set_critical_overlay("")
            self.tts.speak("Otonom takip başladı", force=True)

    def _on_manual_flight_ui(self, active: bool) -> None:
        self.wizard.set_manual_flight_active(active)
        self.canvas.set_manual_active(active)

    def _on_dualsense_manual_sticks(
        self, lx: float, ly: float, rx: float, ry: float, is_active: bool
    ) -> None:
        self.manual_flight_signal.emit(is_active)
        if self.scrcpy.is_demo_mode:
            return
        fw, fh = self._last_frame_w, self._last_frame_h
        if fw <= 0 or fh <= 0 or self._joystick_center is None:
            return

        if not is_active:
            self.adb.release_touch()
            return

        rjx, rjy = self._joystick_center
        right_xy = (rjx + rx * self._right_radius_px, rjy + ry * self._right_radius_px)

        if self._left_joystick_center is not None:
            ljx, ljy = self._left_joystick_center
        else:
            ljx = fw * self.config.ghost_left_joystick_center_ratio[0]
            ljy = fh * self.config.ghost_left_joystick_center_ratio[1]
        left_xy = (ljx + lx * self._left_radius_px, ljy + ly * self._left_radius_px)

        if self.adb.touch_device is not None:
            self.adb.send_dual_touch(left_xy, right_xy, fw, fh)
        else:
            self.adb.send_touch_move(right_xy[0], right_xy[1], fw, fh)

    def _on_dualsense_override(self) -> None:
        if self._is_tracking:
            self._set_tracking(False)
            self.adb.release_touch()
            self.wizard.set_alert(
                Alert(
                    severity="info",
                    title="OVERRIDE",
                    instruction="DualSense müdahalesi algılandı. Kontrol sizde.",
                )
            )
            self.tts.speak("Kontrol sizde", force=True)

    def _on_target_lost(self) -> None:
        self._set_tracking(False)
        self.wizard.set_alert(
            Alert(
                severity="warning",
                title="Hedef Kayboldu",
                instruction="Hedef 0.4 sn bulunamadı. Dron sabitlendi.",
            )
        )
        self.tts.speak("Dikkat, hedef kayboldu", force=True)
        self._set_step(3)

    def _on_freeze_alert(self, alert: Alert) -> None:
        self._set_tracking(False)
        self.canvas.set_critical_overlay(alert.instruction)
        self.wizard.set_alert(alert)
        self.tts.speak(alert.voice_msg, force=True)

    def _on_pd_params_changed(
        self, kp_roll: float, kp_pitch: float, kd_scale: float, speed_pct: float
    ) -> None:
        self.pd.kp_roll = kp_roll
        self.pd.kp_pitch = kp_pitch
        self.pd.kd_roll = self.config.kd_roll * kd_scale
        self.pd.kd_pitch = self.config.kd_pitch * kd_scale
        self.pd.set_speed_limit(speed_pct)

    def _on_frame_ready(
        self,
        frame,
        detections: list[Detection],
        locked_target: Optional[Detection],
        pd_output: Optional[PDOutput],
        fps: float,
        latency_ms: float,
    ) -> None:
        if frame is not None and frame.size > 0:
            self._last_frame_h, self._last_frame_w = frame.shape[:2]
        self.canvas.update_frame(frame, detections, locked_target, pd_output, latency_ms)
        self.fps_lbl.setText(f"{fps:.1f} FPS")
        self.latency_lbl.setText(f"{latency_ms:.1f} ms")

    def emergency_stop(self) -> None:
        self._set_tracking(False)
        self.adb.release_touch()
        self.wizard.set_alert(
            Alert(
                severity="warning",
                title="HOVER",
                instruction="Acil durdurma aktif. Dron havada sabit.",
            )
        )
        self.tts.speak("Kontrol sizde", force=True)

    def closeEvent(self, event) -> None:  # noqa: ANN001
        self._save_calibration_profile()
        self.worker.stop_worker()
        self.worker.wait(2000)
        self.dualsense.stop()
        self.scrcpy.close()
        self.adb.close()
        self.tts.stop_current()
        super().closeEvent(event)
