"""Main window, QThread vision/control loop, and 4-stage guided FSM."""

from __future__ import annotations

import time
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
    hardware_status = Signal(bool, bool, bool)  # phone_ok, dualsense_ok, demo_mode
    health_alert = Signal(object)  # Alert
    target_lost_triggered = Signal()
    freeze_triggered = Signal(object)  # Alert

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

                # Failsafe: 0.4s target lost -> immediate hover
                if self._is_tracking and track_res.target_lost:
                    self._is_tracking = False
                    self.adb.release_touch()
                    self.target_lost_triggered.emit()

                # Active closed-loop PD + ADB motionevent
                if (
                    self._is_tracking
                    and track_res.locked_target is not None
                    and self._joystick_center is not None
                    and self.tracker.target_area is not None
                ):
                    if fh > fw:
                        # Portrait lock safety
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
                # Check freeze / disconnect while flying
                freeze_alert = self.health.check_frame_freeze(is_flying=self._is_tracking)
                if freeze_alert is not None and self._is_tracking:
                    self._is_tracking = False
                    self.adb.release_touch()
                    self.freeze_triggered.emit(freeze_alert)

            # Periodic hardware & health polling (~1 Hz)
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
                self.hardware_status.emit(phone_ok, ds_ok, demo_mode)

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
    """Top-level command center window coordinating FSM, worker thread, and safety."""

    dualsense_override_signal = Signal()

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        super().__init__()
        self.config = config or AppConfig()

        self.setWindowTitle("DJI Neo 1 — Akıllı Uçuş Rehberi ve Otonom Takip Komuta Merkezi")
        self.resize(1380, 820)

        # Core modules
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
            deadzone=self.config.dualsense_deadzone,
            poll_hz=self.config.dualsense_poll_hz,
        )

        # FSM state
        self._step: int = 1
        self._flight_mode: str = "FOLLOW"
        self._is_tracking: bool = False
        self._joystick_center: Optional[Tuple[float, float]] = None
        self._left_joystick_center: Optional[Tuple[float, float]] = None
        self._phone_announced: bool = False
        self._last_voice_alert: str = ""

        self._build_ui()
        self._wire_signals()

        # Background threads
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
        self.worker.start()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(8)

        # --- Top macOS Unified Toolbar ---
        top_bar = QHBoxLayout()
        top_bar.setSpacing(10)

        self.demo_btn = QPushButton("Demo Modu (Video / Görsel Aç)")
        self.demo_btn.setStyleSheet(
            "QPushButton { background: #0A84FF; color: #FFFFFF; font-weight: 600; "
            "padding: 7px 14px; border-radius: 8px; border: none; font-size: 12.5px; }"
            "QPushButton:hover { background: #0070E0; }"
        )
        self.demo_btn.clicked.connect(self._on_open_demo_video)
        top_bar.addWidget(self.demo_btn)

        self.tts_cb = QCheckBox("Sesli Rehber")
        self.tts_cb.setChecked(True)
        self.tts_cb.setStyleSheet(
            "QCheckBox { color: #E5E5EA; font-weight: 500; font-size: 12.5px; padding-left: 6px; }"
        )
        self.tts_cb.toggled.connect(self.tts.set_enabled)
        top_bar.addWidget(self.tts_cb)

        top_bar.addStretch(1)

        pill_css = (
            "background: #1C1C1E; border: 1px solid #2C2C2E; border-radius: 7px; "
            "padding: 4px 10px; font-weight: 600; font-size: 12px;"
        )
        self.fps_lbl = QLabel("FPS: 0.0")
        self.fps_lbl.setStyleSheet(f"color: #0A84FF; {pill_css}")
        self.latency_lbl = QLabel("Gecikme: 0.0 ms")
        self.latency_lbl.setStyleSheet(f"color: #30D158; {pill_css}")
        top_bar.addWidget(self.fps_lbl)
        top_bar.addWidget(self.latency_lbl)
        main_layout.addLayout(top_bar)

        # --- Center Split: 68% Video Canvas / 32% Wizard Inspector ---
        body_layout = QHBoxLayout()
        body_layout.setSpacing(12)

        self.canvas = VideoCanvas(self.config)
        self.wizard = WizardPanel(self.config)

        body_layout.addWidget(self.canvas, stretch=68)
        body_layout.addWidget(self.wizard, stretch=32)
        main_layout.addLayout(body_layout, stretch=1)

        # --- Bottom Emergency Stop Bar ---
        self.estop_btn = QPushButton("Acil Durdur · Havada Sabit Kal (ESC)")
        self.estop_btn.setMinimumHeight(46)
        self.estop_btn.setStyleSheet(
            "QPushButton { background: #FF453A; color: #FFFFFF; font-size: 14px; "
            "font-weight: 700; border-radius: 10px; border: none; }"
            "QPushButton:hover { background: #E0352B; }"
        )
        self.estop_btn.clicked.connect(self.emergency_stop)
        main_layout.addWidget(self.estop_btn)

    def _wire_signals(self) -> None:
        self.canvas.canvas_clicked.connect(self._on_canvas_clicked)
        self.wizard.recalibrate_requested.connect(self._on_recalibrate)
        self.wizard.toggle_tracking_requested.connect(self._toggle_tracking)
        self.wizard.pd_params_changed.connect(self._on_pd_params_changed)
        self.wizard.flight_mode_changed.connect(self._on_flight_mode_changed)
        self.wizard.orbit_params_changed.connect(self._on_orbit_params_changed)
        self.wizard.flight_profile_changed.connect(self._on_flight_profile_changed)
        self.wizard.expo_changed.connect(self.pd.set_expo_factor)
        self.dualsense_override_signal.connect(self._on_dualsense_override)

        QShortcut(QKeySequence(Qt.Key.Key_Space), self, self._toggle_tracking)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, self.emergency_stop)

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
            "Demo Video veya Görsel Seç",
            "",
            "Medya Dosyaları (*.mp4 *.mov *.avi *.mkv *.jpg *.jpeg *.png *.webp);;"
            "Video (*.mp4 *.mov *.avi *.mkv);;"
            "Görsel (*.jpg *.jpeg *.png *.webp);;"
            "Tüm Dosyalar (*)",
        )
        if not file_path:
            return
        if self.scrcpy.start_demo_media(file_path):
            self.canvas.set_critical_overlay("")
            self.tts.speak("Demo modu aktif. Joystick kalibrasyonu yapabilirsiniz.")
            if self._step == 1:
                self._set_step(2)

    def _on_hardware_status(
        self, phone_ok: bool, dualsense_ok: bool, demo_mode: bool
    ) -> None:
        self.wizard.set_hardware_badges(phone_ok, dualsense_ok, demo_mode)

        if phone_ok and not self._phone_announced and not demo_mode:
            self._phone_announced = True
            self.scrcpy.start_live_scrcpy()
            if not dualsense_ok:
                self.tts.speak("Telefon bağlandı, şimdi DualSense kontrolcüsünü bağlayın")

        # Auto-advance Step 1 -> Step 2 when hardware is ready (or demo mode active)
        if self._step == 1 and (demo_mode or (phone_ok and dualsense_ok)):
            self._set_step(2)
            self.tts.speak("Donanım hazır. Sağ joystick merkezine tıklayın")

    def _on_health_alert(self, alert: Alert) -> None:
        self.wizard.set_alert(alert)
        if alert.severity == "critical":
            if alert.voice_msg and alert.voice_msg != self._last_voice_alert:
                self._last_voice_alert = alert.voice_msg
                self.tts.speak(alert.voice_msg)
        else:
            self._last_voice_alert = ""

    def _on_canvas_clicked(
        self, fx: float, fy: float, fw: int, fh: int
    ) -> None:
        # Block clicks if phone is held vertically
        orient_alert = self.health.check_orientation(fw, fh)
        if orient_alert is not None:
            self.wizard.set_alert(orient_alert)
            self.tts.speak(orient_alert.voice_msg, force=True)
            return

        if self._step == 2:
            if self._flight_mode == "CIRCLE" and fx < (fw * 0.5):
                click_alert = self.health.validate_left_joystick_click(fx, fy, fw, fh)
                if click_alert is not None:
                    self.wizard.set_alert(click_alert)
                    self.tts.speak(click_alert.voice_msg, force=True)
                    return

                self._left_joystick_center = (fx, fy)
                self.canvas.set_left_joystick_center(self._left_joystick_center)
                self.worker.set_left_joystick_center(self._left_joystick_center)
                if self._joystick_center is not None:
                    self._set_step(3)
                    self.tts.speak("Joystickler kalibre edildi")
                else:
                    self.tts.speak("Sol joystick kalibre edildi, şimdi sağ joystick merkezine tıklayın")
                return

            click_alert = self.health.validate_joystick_click(fx, fy, fw, fh)
            if click_alert is not None:
                self.wizard.set_alert(click_alert)
                self.tts.speak(click_alert.voice_msg, force=True)
                return

            self._joystick_center = (fx, fy)
            self.canvas.set_joystick_center(self._joystick_center)
            self.worker.set_joystick_center(self._joystick_center)
            if self._flight_mode == "FOLLOW" or self._left_joystick_center is not None:
                self._set_step(3)
                self.tts.speak("Joystick kalibre edildi")
            else:
                self.tts.speak("Sağ joystick kalibre edildi, şimdi sol joystick merkezine tıklayın")

        elif self._step in (3, 4):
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
        self._set_step(2)

    def _on_flight_mode_changed(self, mode: str) -> None:
        self._set_tracking(False)
        self._flight_mode = mode
        self.pd.set_mode(mode)
        self.canvas.set_flight_mode(mode)
        if mode == "CIRCLE" and self._step >= 3 and self._left_joystick_center is None:
            self._set_step(2)
            self.tts.speak("Circle modu seçildi. Lütfen sol joystick merkezine tıklayın")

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
        if self._step != 4:
            return
        self._set_tracking(not self._is_tracking)

    def _set_tracking(self, active: bool) -> None:
        self._is_tracking = active
        self.worker.set_tracking(active)
        self.canvas.set_tracking_active(active)
        self.wizard.set_tracking_active(active)
        if active:
            self.canvas.set_critical_overlay("")
            self.tts.speak("Otonom takip başladı", force=True)

    def _on_dualsense_override(self) -> None:
        if self._is_tracking:
            self._set_tracking(False)
            self.adb.release_touch()
            self.wizard.set_alert(
                Alert(
                    severity="info",
                    title="DualSense Müdahalesi Algılandı",
                    instruction="Otonom takip durduruldu. Kontrol tamamen sizde.",
                )
            )
            self.tts.speak("Kontrol sizde", force=True)

    def _on_target_lost(self) -> None:
        self._set_tracking(False)
        self.wizard.set_alert(
            Alert(
                severity="warning",
                title="Hedef Kayboldu (0.4 sn)",
                instruction="Hedef kadrajdan çıktı. Dron havada sabitlendi. Yeni hedef seçin.",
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
        self.canvas.update_frame(frame, detections, locked_target, pd_output)
        self.fps_lbl.setText(f"FPS: {fps:.1f}")
        self.latency_lbl.setText(f"Gecikme: {latency_ms:.1f} ms")

    def emergency_stop(self) -> None:
        """Immediately halt autonomous tracking and send motionevent UP to hover."""
        self._set_tracking(False)
        self.adb.release_touch()
        self.wizard.set_alert(
            Alert(
                severity="warning",
                title="ACİL DURDURMA / HOVER",
                instruction="Dokunma bırakıldı. Dron havada sabit (Hover) konumda.",
            )
        )
        self.tts.speak("Kontrol sizde", force=True)

    def closeEvent(self, event) -> None:  # noqa: ANN001
        self.worker.stop_worker()
        self.worker.wait(2000)
        self.dualsense.stop()
        self.scrcpy.close()
        self.adb.close()
        self.tts.stop_current()
        super().closeEvent(event)
