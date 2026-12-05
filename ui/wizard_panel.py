"""Apple Pro / Linear Dark 4-card Bento control panel (simplified Flight Feel + 2 sliders)."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsOpacityEffect,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from config import AppConfig
from core.health_guard import Alert

_PANEL_QSS = """
QWidget {
    font-family: -apple-system, "SF Pro Text", "Segoe UI", Inter, sans-serif;
    color: #F5F5F7;
}
QFrame#BentoCard {
    background: rgba(24, 26, 31, 0.88);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 10px;
}
QFrame#SegmentedBar {
    background: #14161A;
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 8px;
}
QPushButton#SegBtn {
    background: transparent;
    color: #A1A1AA;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 11px;
    font-weight: 500;
}
QPushButton#SegBtn:hover {
    background: rgba(255, 255, 255, 0.05);
    color: #E4E4E7;
}
QPushButton#SegBtn:checked {
    background: rgba(10, 132, 255, 0.22);
    color: #FFFFFF;
    border: 1px solid rgba(10, 132, 255, 0.65);
    font-weight: 600;
}
QPushButton#ActionBtn {
    background: #1F2229;
    color: #F5F5F7;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 7px;
    padding: 6px 10px;
    font-size: 11.5px;
    font-weight: 500;
}
QPushButton#ActionBtn:hover { background: #282C35; }
QPushButton#ActionBtn:disabled { color: #52525B; background: #14161A; }
QPushButton#PrimaryBtn {
    background: #0A84FF;
    color: #FFFFFF;
    border: none;
    border-radius: 7px;
    padding: 8px 12px;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#PrimaryBtn:hover { background: #1E8FFF; }
QPushButton#PrimaryBtn:disabled { background: #1F2229; color: #52525B; }
QPushButton#StepStepBtn {
    background: #1F2229;
    color: #F5F5F7;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 5px;
    font-family: Menlo, Consolas, "JetBrains Mono", monospace;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#StepStepBtn:hover { background: #282C35; }
QPushButton#StepStepBtn:disabled {
    color: #52525B;
    background: #14161A;
    border-color: rgba(255, 255, 255, 0.04);
}
QSlider::groove:horizontal {
    height: 3px;
    background: rgba(255, 255, 255, 0.12);
    border-radius: 1px;
}
QSlider::handle:horizontal {
    background: #F5F5F7;
    width: 12px;
    height: 12px;
    margin: -5px 0;
    border-radius: 6px;
}
QSlider::sub-page:horizontal {
    background: #0A84FF;
    border-radius: 1px;
}
"""


class WizardPanel(QWidget):
    """4-card Bento control panel with 3 Flight Feel presets and 2 core sliders."""

    recalibrate_requested = Signal()
    toggle_tracking_requested = Signal()
    flight_mode_changed = Signal(str)  # "FOLLOW", "CIRCLE", "MANUAL"
    orbit_params_changed = Signal(int, float)
    flight_profile_changed = Signal(str)  # "CINEMATIC", "BALANCED", "DYNAMIC"
    follow_distance_changed = Signal(int)  # 5 .. 30 (%)
    max_speed_changed = Signal(int)  # 20 .. 100 (%)
    joystick_radius_changed = Signal(str, int)  # "LEFT" or "RIGHT", radius_px
    calibrate_side_requested = Signal(str)  # "LEFT", "RIGHT", or ""
    rth_enabled_changed = Signal(bool)
    pilot_capture_mode_changed = Signal(bool)
    pilot_save_requested = Signal()
    pilot_reset_requested = Signal()
    rth_toggle_requested = Signal()

    _STEP_TEXT = {
        1: "Nothing Phone 3'ü bağlayın (DualSense opsiyonel).",
        2: "Video üzerinde çubuk merkezine tıklayın ve tekerlekle çapı eşleyin.",
        3: "Dronu 3-4 m kaldırın ve ekrandaki aracın üzerine tıklayın.",
        4: "Takibi başlatmak için SPACE, devralmak için çubuğa dokunun.",
    }

    _PROFILE_DESC = {
        "CINEMATIC": "Akıcı, sarsıntısız ve yumuşak kamera takibi.",
        "BALANCED": "Günlük takip ve sabit hızlı araçlar için dengeli tepki.",
        "DYNAMIC": "Keskin viraj ve ani manevralar için hızlı tepki.",
    }

    def __init__(
        self, config: Optional[AppConfig] = None, parent: Optional[QWidget] = None
    ) -> None:
        super().__init__(parent)
        self.config = config or AppConfig()
        self._current_step: int = 1
        self._flight_mode: str = "FOLLOW"
        self._left_radius_px: int = self.config.joystick_max_radius_px
        self._right_radius_px: int = self.config.joystick_max_radius_px
        self._left_rad_controls: tuple[QPushButton, QPushButton] | tuple[()] = ()
        self._last_alert_key: Optional[tuple[str, str, str]] = None

        self.setStyleSheet(_PANEL_QSS)
        self._build_ui()
        for btn in self.findChildren(QPushButton):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.set_step(1)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        # --- Card 1: Status Card ---
        status_card = QFrame(self)
        status_card.setObjectName("BentoCard")
        s_layout = QVBoxLayout(status_card)
        s_layout.setContentsMargins(12, 10, 12, 10)
        s_layout.setSpacing(5)

        dots_grid = QGridLayout()
        dots_grid.setContentsMargins(0, 0, 0, 0)
        dots_grid.setHorizontalSpacing(10)
        dots_grid.setVerticalSpacing(4)

        def _wrap_dot(w_dot: QLabel, w_lbl: QLabel) -> QWidget:
            box = QWidget()
            hl = QHBoxLayout(box)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.setSpacing(5)
            hl.addWidget(w_dot)
            hl.addWidget(w_lbl)
            hl.addStretch(1)
            return box

        row_tmp = QHBoxLayout()
        self.dot_phone, lbl_phone = self._make_dot_item_with_label(row_tmp, "Telefon")
        self.dot_ds, lbl_ds = self._make_dot_item_with_label(row_tmp, "DualSense")
        self.dot_orient, lbl_orient = self._make_dot_item_with_label(row_tmp, "Yatay")
        self.dot_compute, self.lbl_compute = self._make_dot_item_with_label(row_tmp, "GPU")
        self.dot_touch, self.lbl_touch = self._make_dot_item_with_label(row_tmp, "Tek Joy.")

        dots_grid.addWidget(_wrap_dot(self.dot_phone, lbl_phone), 0, 0)
        dots_grid.addWidget(_wrap_dot(self.dot_ds, lbl_ds), 0, 1)
        dots_grid.addWidget(_wrap_dot(self.dot_orient, lbl_orient), 0, 2)
        dots_grid.addWidget(_wrap_dot(self.dot_compute, self.lbl_compute), 1, 0)
        dots_grid.addWidget(_wrap_dot(self.dot_touch, self.lbl_touch), 1, 1)
        s_layout.addLayout(dots_grid)

        self.alert_line = QLabel("Sistem hazır.")
        self.alert_line.setWordWrap(True)
        self.alert_line.setStyleSheet("font-size: 11px; color: #A1A1AA; border: none;")
        self._alert_fx = QGraphicsOpacityEffect(self.alert_line)
        self._alert_fx.setOpacity(1.0)
        self.alert_line.setGraphicsEffect(self._alert_fx)
        self._alert_anim = QPropertyAnimation(self._alert_fx, b"opacity", self)
        self._alert_anim.setDuration(160)
        self._alert_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        s_layout.addWidget(self.alert_line)

        self.ds_telemetry_lbl = QLabel("DS4/DS5: L(0.00, 0.00) R(0.00, 0.00)")
        self.ds_telemetry_lbl.setStyleSheet(
            'font-family: Menlo, Consolas, "JetBrains Mono", monospace; font-size: 11px; color: #71717A; border: none;'
        )
        s_layout.addWidget(self.ds_telemetry_lbl)
        root.addWidget(status_card)

        # --- Card 2: Stepper Card ---
        step_card = QFrame(self)
        step_card.setObjectName("BentoCard")
        st_layout = QVBoxLayout(step_card)
        st_layout.setContentsMargins(12, 10, 12, 10)
        st_layout.setSpacing(8)

        stepper_row = QHBoxLayout()
        stepper_row.setSpacing(6)
        self._step_pills: list[QLabel] = []
        for idx, name in enumerate(("1 Bağlantı", "2 Kalibre", "3 Hedef", "4 Uçuş"), start=1):
            pill = QLabel(name)
            pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pill.setFixedHeight(24)
            stepper_row.addWidget(pill, stretch=1)
            self._step_pills.append(pill)
        st_layout.addLayout(stepper_row)

        self.step_instruction = QLabel(self._STEP_TEXT[1])
        self.step_instruction.setWordWrap(True)
        self.step_instruction.setStyleSheet("font-size: 12px; color: #E4E4E7; border: none;")
        st_layout.addWidget(self.step_instruction)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.recalibrate_btn = QPushButton("Kalibrasyonu Sıfırla")
        self.recalibrate_btn.setObjectName("ActionBtn")
        self.recalibrate_btn.clicked.connect(self.recalibrate_requested.emit)
        self.start_tracking_btn = QPushButton("Takibi Başlat (SPACE)")
        self.start_tracking_btn.setObjectName("PrimaryBtn")
        self.start_tracking_btn.clicked.connect(self.toggle_tracking_requested.emit)
        btn_row.addWidget(self.recalibrate_btn)
        btn_row.addWidget(self.start_tracking_btn, stretch=1)
        st_layout.addLayout(btn_row)
        root.addWidget(step_card)

        # --- Card 3: Flight Mode, Flight Feel & 2 Core Sliders ---
        mode_card = QFrame(self)
        mode_card.setObjectName("BentoCard")
        m_layout = QVBoxLayout(mode_card)
        m_layout.setContentsMargins(12, 10, 12, 10)
        m_layout.setSpacing(8)

        mode_seg = QFrame()
        mode_seg.setObjectName("SegmentedBar")
        ms_l = QHBoxLayout(mode_seg)
        ms_l.setContentsMargins(3, 3, 3, 3)
        ms_l.setSpacing(2)
        self.follow_mode_btn = self._make_seg_btn("Follow", True)
        self.circle_mode_btn = self._make_seg_btn("Circle", False)
        self.manual_mode_btn = self._make_seg_btn("Manual", False)
        self.follow_mode_btn.clicked.connect(lambda: self._select_flight_mode("FOLLOW"))
        self.circle_mode_btn.clicked.connect(lambda: self._select_flight_mode("CIRCLE"))
        self.manual_mode_btn.clicked.connect(lambda: self._select_flight_mode("MANUAL"))
        ms_l.addWidget(self.follow_mode_btn, stretch=1)
        ms_l.addWidget(self.circle_mode_btn, stretch=1)
        ms_l.addWidget(self.manual_mode_btn, stretch=1)
        m_layout.addWidget(mode_seg)

        # Circle sub-row
        self.orbit_controls = QWidget(mode_card)
        self.orbit_controls.setVisible(False)
        oc_l = QHBoxLayout(self.orbit_controls)
        oc_l.setContentsMargins(0, 0, 0, 0)
        oc_l.setSpacing(6)
        self.orbit_left_btn = self._make_seg_btn("↺ Sola", False)
        self.orbit_right_btn = self._make_seg_btn("Sağa ↻", True)
        self.orbit_left_btn.clicked.connect(lambda: self._select_orbit_dir(-1))
        self.orbit_right_btn.clicked.connect(lambda: self._select_orbit_dir(1))
        oc_l.addWidget(self.orbit_left_btn)
        oc_l.addWidget(self.orbit_right_btn)

        self.orbit_speed_lbl = QLabel("25%")
        self.orbit_speed_lbl.setStyleSheet(
            'font-family: Menlo, Consolas, "JetBrains Mono", monospace; font-size: 11px; border: none;'
        )
        self.orbit_speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.orbit_speed_slider.setRange(
            int(self.config.orbit_min_speed_pct * 100),
            int(self.config.orbit_max_speed_pct * 100),
        )
        self.orbit_speed_slider.setValue(int(self.config.orbit_speed_pct_default * 100))
        self.orbit_speed_slider.valueChanged.connect(self._emit_orbit_params)
        oc_l.addWidget(self.orbit_speed_slider, stretch=1)
        oc_l.addWidget(self.orbit_speed_lbl)
        m_layout.addWidget(self.orbit_controls)

        feel_hdr = QLabel("Uçuş Karakteri")
        feel_hdr.setStyleSheet("font-size: 11px; font-weight: 600; color: #A1A1AA; border: none;")
        m_layout.addWidget(feel_hdr)

        prof_seg = QFrame()
        prof_seg.setObjectName("SegmentedBar")
        ps_l = QHBoxLayout(prof_seg)
        ps_l.setContentsMargins(3, 3, 3, 3)
        ps_l.setSpacing(2)
        self.prof_cinematic_btn = self._make_seg_btn("Sinematik", False)
        self.prof_balanced_btn = self._make_seg_btn("Dengeli", True)
        self.prof_dynamic_btn = self._make_seg_btn("Dinamik", False)
        self.prof_cinematic_btn.clicked.connect(lambda: self._select_flight_profile("CINEMATIC"))
        self.prof_balanced_btn.clicked.connect(lambda: self._select_flight_profile("BALANCED"))
        self.prof_dynamic_btn.clicked.connect(lambda: self._select_flight_profile("DYNAMIC"))
        ps_l.addWidget(self.prof_cinematic_btn, stretch=1)
        ps_l.addWidget(self.prof_balanced_btn, stretch=1)
        ps_l.addWidget(self.prof_dynamic_btn, stretch=1)
        m_layout.addWidget(prof_seg)

        self.profile_desc_lbl = QLabel(self._PROFILE_DESC["BALANCED"])
        self.profile_desc_lbl.setStyleSheet("font-size: 11px; color: #71717A; border: none;")
        m_layout.addWidget(self.profile_desc_lbl)

        # 2 Core Sliders: Takip Mesafesi (-50..+50, center 0=X) & Maksimum Hız (20..100%)
        self.distance_slider, self.distance_lbl = self._add_slider(
            m_layout,
            "Takip Mesafesi",
            -50,
            50,
            0,
            self._format_distance_label(0),
        )
        self.distance_slider.valueChanged.connect(self._on_distance_changed)

        init_speed = int(self.config.safe_mode_speed_limit * 100)
        self.speed_slider, self.speed_lbl = self._add_slider(
            m_layout,
            "Maksimum Hız",
            20,
            100,
            init_speed,
            f"%{init_speed}",
        )
        self.speed_slider.valueChanged.connect(self._on_speed_changed)

        # --- Hybrid RTH & Pilot Profile Controls ---
        rth_hdr = QLabel("Hibrit RTH & Pilot Profili")
        rth_hdr.setStyleSheet("font-size: 11px; font-weight: 600; color: #A1A1AA; border: none;")
        m_layout.addWidget(rth_hdr)

        rth_row1 = QHBoxLayout()
        rth_row1.setSpacing(6)
        self.rth_toggle_btn = QPushButton(
            "Hibrit RTH Aktif: AÇIK" if self.config.rth_enabled else "Hibrit RTH Aktif: KAPALI"
        )
        self.rth_toggle_btn.setObjectName("ActionBtn")
        self.rth_toggle_btn.setCheckable(True)
        self.rth_toggle_btn.setChecked(bool(self.config.rth_enabled))
        self.rth_toggle_btn.clicked.connect(self._on_rth_toggled)

        self.pilot_capture_btn = QPushButton("Pilot Kayıt Modu")
        self.pilot_capture_btn.setObjectName("ActionBtn")
        self.pilot_capture_btn.setCheckable(True)
        self.pilot_capture_btn.clicked.connect(self._on_pilot_capture_toggled)
        rth_row1.addWidget(self.rth_toggle_btn, stretch=1)
        rth_row1.addWidget(self.pilot_capture_btn, stretch=1)
        m_layout.addLayout(rth_row1)

        rth_row2 = QHBoxLayout()
        rth_row2.setSpacing(6)
        self.pilot_save_btn = QPushButton("Pilotu Kaydet")
        self.pilot_save_btn.setObjectName("ActionBtn")
        self.pilot_save_btn.clicked.connect(self.pilot_save_requested.emit)

        self.pilot_reset_btn = QPushButton("Profili Sıfırla")
        self.pilot_reset_btn.setObjectName("ActionBtn")
        self.pilot_reset_btn.setEnabled(False)
        self.pilot_reset_btn.clicked.connect(self.pilot_reset_requested.emit)
        rth_row2.addWidget(self.pilot_save_btn, stretch=1)
        rth_row2.addWidget(self.pilot_reset_btn, stretch=1)
        m_layout.addLayout(rth_row2)

        self.pilot_colors_lbl = QLabel("Pilot profili kaydedilmedi")
        self.pilot_colors_lbl.setWordWrap(True)
        self.pilot_colors_lbl.setStyleSheet("font-size: 11px; color: #A1A1AA; border: none;")
        m_layout.addWidget(self.pilot_colors_lbl)

        self.rth_start_btn = QPushButton("RTH Başlat (R)")
        self.rth_start_btn.setObjectName("PrimaryBtn")
        self.rth_start_btn.setEnabled(False)
        self.rth_start_btn.clicked.connect(self.rth_toggle_requested.emit)
        m_layout.addWidget(self.rth_start_btn)

        root.addWidget(mode_card)

        # --- Card 4: Joystick Calibration Card ---
        cal_card = QFrame(self)
        cal_card.setObjectName("BentoCard")
        c_layout = QVBoxLayout(cal_card)
        c_layout.setContentsMargins(12, 10, 12, 10)
        c_layout.setSpacing(7)

        c_hdr = QLabel("Joystick Kalibrasyonu")
        c_hdr.setStyleSheet("font-size: 11px; font-weight: 600; color: #A1A1AA; border: none;")
        c_layout.addWidget(c_hdr)

        cal_btn_row = QHBoxLayout()
        cal_btn_row.setSpacing(6)
        self.cal_left_btn = QPushButton("Sol Joystick Merkezi Seç")
        self.cal_right_btn = QPushButton("Sağ Joystick Merkezi Seç")
        for btn, side in ((self.cal_left_btn, "LEFT"), (self.cal_right_btn, "RIGHT")):
            btn.setCheckable(True)
            btn.setObjectName("ActionBtn")
            btn.clicked.connect(lambda _=False, s=side: self._toggle_cal_side(s))
            cal_btn_row.addWidget(btn, stretch=1)
        c_layout.addLayout(cal_btn_row)

        self.left_rad_lbl = self._add_radius_stepper(
            c_layout, "Sol Çubuk Çapı", "LEFT", self._left_radius_px
        )
        self.right_rad_lbl = self._add_radius_stepper(
            c_layout, "Sağ Çubuk Çapı", "RIGHT", self._right_radius_px
        )

        root.addWidget(cal_card)
        root.addStretch(1)

    @staticmethod
    def _format_distance_label(offset: int) -> str:
        if offset == 0:
            return "Sabit (X)"
        if offset > 0:
            return f"Yakın (+{offset})"
        return f"Uzak ({offset})"

    @staticmethod
    def _make_seg_btn(label: str, checked: bool) -> QPushButton:
        btn = QPushButton(label)
        btn.setObjectName("SegBtn")
        btn.setCheckable(True)
        btn.setChecked(checked)
        return btn

    @staticmethod
    def _make_dot_item_with_label(
        parent_layout: QHBoxLayout, text: str
    ) -> tuple[QLabel, QLabel]:
        dot = QLabel()
        dot.setFixedSize(8, 8)
        dot.setStyleSheet("background: #52525B; border-radius: 4px; border: none;")
        lbl = QLabel(text)
        lbl.setStyleSheet("font-size: 11px; color: #A1A1AA; border: none;")
        parent_layout.addWidget(dot)
        parent_layout.addWidget(lbl)
        return dot, lbl

    @staticmethod
    def _make_dot_item(parent_layout: QHBoxLayout, text: str) -> QLabel:
        dot, _ = WizardPanel._make_dot_item_with_label(parent_layout, text)
        return dot

    def _add_radius_stepper(
        self, layout: QVBoxLayout, title: str, side: str, init_px: int
    ) -> QLabel:
        row = QHBoxLayout()
        row.setSpacing(6)
        lbl = QLabel(title)
        lbl.setStyleSheet("font-size: 11.5px; color: #E4E4E7; border: none;")
        val_lbl = QLabel(f"{init_px} px")
        val_lbl.setStyleSheet(
            'font-family: Menlo, Consolas, "JetBrains Mono", monospace; font-size: 11.5px; color: #A1A1AA; border: none;'
        )
        minus_btn = QPushButton("-")
        minus_btn.setObjectName("StepStepBtn")
        minus_btn.setFixedSize(24, 22)
        plus_btn = QPushButton("+")
        plus_btn.setObjectName("StepStepBtn")
        plus_btn.setFixedSize(24, 22)
        minus_btn.clicked.connect(lambda: self._step_radius(side, -4))
        plus_btn.clicked.connect(lambda: self._step_radius(side, 4))

        row.addWidget(lbl)
        row.addStretch(1)
        row.addWidget(minus_btn)
        row.addWidget(val_lbl)
        row.addWidget(plus_btn)
        layout.addLayout(row)
        if side == "LEFT":
            self._left_rad_controls = (minus_btn, plus_btn)
        return val_lbl

    def _add_slider(
        self, layout: QVBoxLayout, name: str, min_v: int, max_v: int, init_v: int, init_text: str
    ) -> tuple[QSlider, QLabel]:
        row = QHBoxLayout()
        title = QLabel(name)
        title.setStyleSheet("font-size: 11.5px; color: #E4E4E7; border: none;")
        val = QLabel(init_text)
        val.setStyleSheet(
            'font-family: Menlo, Consolas, "JetBrains Mono", monospace; font-size: 11px; color: #F5F5F7; border: none;'
        )
        row.addWidget(title)
        row.addStretch(1)
        row.addWidget(val)
        layout.addLayout(row)

        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(min_v, max_v)
        slider.setValue(init_v)
        layout.addWidget(slider)
        return slider, val

    # ------------------------------------------------------------------
    # Public State Updaters
    # ------------------------------------------------------------------
    def set_status_dots(
        self,
        phone_ok: bool,
        dualsense_ok: bool,
        landscape_ok: bool,
        compute_device: str,
        dual_touch: bool = False,
    ) -> None:
        self._set_dot(self.dot_phone, "#30D158" if phone_ok else "#FF453A")
        self._set_dot(self.dot_ds, "#30D158" if dualsense_ok else "#71717A")
        self._set_dot(self.dot_orient, "#30D158" if landscape_ok else "#FF9F0A")
        dev_upper = compute_device.upper()
        self.lbl_compute.setText(dev_upper)
        self._set_dot(self.dot_compute, "#30D158" if dev_upper in ("MPS", "CUDA") else "#FF9F0A")
        if dual_touch:
            self.lbl_touch.setText("Çift Joy.")
            self._set_dot(self.dot_touch, "#30D158")
        elif phone_ok:
            self.lbl_touch.setText("Tek Joy.")
            self._set_dot(self.dot_touch, "#FF9F0A")
        else:
            self.lbl_touch.setText("Tek Joy.")
            self._set_dot(self.dot_touch, "#71717A")

    def set_left_joystick_enabled(self, enabled: bool) -> None:
        """Enable or lock Left Joystick calibration/radius controls (single vs dual touch)."""
        self.cal_left_btn.setEnabled(enabled)
        for btn in self._left_rad_controls:
            btn.setEnabled(enabled)
        if not enabled and self.cal_left_btn.isChecked():
            self.cal_left_btn.setChecked(False)
            self.set_calibrating_side(None)

    @staticmethod
    def _set_dot(dot: QLabel, color_hex: str) -> None:
        if dot.property("dotColor") == color_hex:
            return
        dot.setProperty("dotColor", color_hex)
        dot.setStyleSheet(f"background: {color_hex}; border-radius: 4px; border: none;")

    def set_alert(self, alert: Alert) -> None:
        key = (alert.severity, alert.title, alert.instruction)
        if key == self._last_alert_key:
            return
        self._last_alert_key = key
        color_map = {
            "ok": "#A1A1AA",
            "info": "#0A84FF",
            "warning": "#FF9F0A",
            "critical": "#FF453A",
        }
        c = color_map.get(alert.severity, "#A1A1AA")
        self.alert_line.setStyleSheet(f"font-size: 11px; color: {c}; border: none;")
        self.alert_line.setText(f"{alert.title}: {alert.instruction}")
        self._alert_anim.stop()
        self._alert_anim.setStartValue(0.35)
        self._alert_anim.setEndValue(1.0)
        self._alert_anim.start()

    def set_manual_flight_active(self, active: bool) -> None:
        if active:
            self.alert_line.setStyleSheet("font-size: 11px; color: #FF9F0A; border: none;")
            self.alert_line.setText("MANUAL: DualSense kontrolü aktif.")

    def set_dualsense_telemetry(
        self, lx: float, ly: float, rx: float, ry: float, is_active: bool
    ) -> None:
        color = "#0A84FF" if is_active else "#71717A"
        if self.ds_telemetry_lbl.property("telColor") != color:
            self.ds_telemetry_lbl.setProperty("telColor", color)
            self.ds_telemetry_lbl.setStyleSheet(
                f'font-family: Menlo, Consolas, "JetBrains Mono", monospace; font-size: 11px; color: {color}; border: none;'
            )
        self.ds_telemetry_lbl.setText(
            f"DS4/DS5: L({lx:+.2f}, {ly:+.2f}) R({rx:+.2f}, {ry:+.2f})"
        )

    def set_calibrating_side(self, side: Optional[str]) -> None:
        self.cal_left_btn.setChecked(side == "LEFT")
        self.cal_right_btn.setChecked(side == "RIGHT")
        active_css = (
            "background: #0A84FF; color: #FFFFFF; border: none; border-radius: 7px; "
            "padding: 6px 10px; font-size: 11.5px; font-weight: 600;"
        )
        self.cal_left_btn.setStyleSheet(active_css if side == "LEFT" else "")
        self.cal_right_btn.setStyleSheet(active_css if side == "RIGHT" else "")

    def set_step(self, step: int) -> None:
        self._current_step = step
        for idx, pill in enumerate(self._step_pills, start=1):
            if idx < step:
                pill.setStyleSheet(
                    "background: rgba(48, 209, 88, 0.16); color: #30D158; "
                    "border: 1px solid rgba(48, 209, 88, 0.35); border-radius: 6px; "
                    "font-size: 10.5px; font-weight: 600;"
                )
            elif idx == step:
                pill.setStyleSheet(
                    "background: rgba(10, 132, 255, 0.20); color: #0A84FF; "
                    "border: 1px solid #0A84FF; border-radius: 6px; "
                    "font-size: 10.5px; font-weight: 600;"
                )
            else:
                pill.setStyleSheet(
                    "background: #14161A; color: #52525B; "
                    "border: 1px solid rgba(255, 255, 255, 0.06); border-radius: 6px; "
                    "font-size: 10.5px; font-weight: 500;"
                )

        self.step_instruction.setText(self._STEP_TEXT.get(step, ""))
        self.recalibrate_btn.setEnabled(step >= 2)
        self.start_tracking_btn.setEnabled(step == 4 and self._flight_mode != "MANUAL")

    def set_tracking_active(self, active: bool) -> None:
        if active:
            self.start_tracking_btn.setText("Takibi Durdur (SPACE)")
            self.start_tracking_btn.setStyleSheet(
                "background: #FF9F0A; color: #0D0E11; border: none; border-radius: 7px; "
                "padding: 8px 12px; font-size: 12px; font-weight: 600;"
            )
        else:
            self.start_tracking_btn.setText("Takibi Başlat (SPACE)")
            self.start_tracking_btn.setStyleSheet("")

    def set_joystick_radii(self, left_radius: int, right_radius: int) -> None:
        self._left_radius_px = left_radius
        self._right_radius_px = right_radius
        self.left_rad_lbl.setText(f"{left_radius} px")
        self.right_rad_lbl.setText(f"{right_radius} px")

    def reset_distance_slider(self) -> None:
        """Center distance slider to 0 without emitting a spurious change signal."""
        self.distance_slider.blockSignals(True)
        self.distance_slider.setValue(0)
        self.distance_slider.blockSignals(False)
        self.distance_lbl.setText(self._format_distance_label(0))

    def apply_saved_flight_settings(
        self, profile: str, distance_pct: int, max_speed_pct: int
    ) -> None:
        """Restore persisted Flight Feel and Maksimum Hız; keep distance slider centered at 0."""
        self.reset_distance_slider()
        self.speed_slider.setValue(max(20, min(100, int(max_speed_pct))))
        self._select_flight_profile(profile if profile in self._PROFILE_DESC else "BALANCED")

    # ------------------------------------------------------------------
    # Internal Slots
    # ------------------------------------------------------------------
    def _toggle_cal_side(self, side: str) -> None:
        btn = self.cal_left_btn if side == "LEFT" else self.cal_right_btn
        chosen = side if btn.isChecked() else ""
        self.set_calibrating_side(chosen or None)
        self.calibrate_side_requested.emit(chosen)

    def _step_radius(self, side: str, delta: int) -> None:
        cur = self._left_radius_px if side == "LEFT" else self._right_radius_px
        new_r = max(
            self.config.min_joystick_radius_px,
            min(self.config.max_joystick_radius_px_limit, cur + delta),
        )
        if side == "LEFT":
            self._left_radius_px = new_r
            self.left_rad_lbl.setText(f"{new_r} px")
        else:
            self._right_radius_px = new_r
            self.right_rad_lbl.setText(f"{new_r} px")
        self.joystick_radius_changed.emit(side, new_r)

    def set_flight_mode(self, mode: str) -> None:
        self._flight_mode = mode
        self.follow_mode_btn.setChecked(mode == "FOLLOW")
        self.circle_mode_btn.setChecked(mode == "CIRCLE")
        self.manual_mode_btn.setChecked(mode == "MANUAL")
        self.orbit_controls.setVisible(mode == "CIRCLE")
        self.start_tracking_btn.setEnabled(self._current_step == 4 and mode != "MANUAL")

    def _select_flight_mode(self, mode: str) -> None:
        self.set_flight_mode(mode)
        self.flight_mode_changed.emit(mode)

    def _select_orbit_dir(self, direction: int) -> None:
        self.orbit_left_btn.setChecked(direction < 0)
        self.orbit_right_btn.setChecked(direction >= 0)
        self._emit_orbit_params()

    def _emit_orbit_params(self) -> None:
        direction = 1 if self.orbit_right_btn.isChecked() else -1
        pct = self.orbit_speed_slider.value() / 100.0
        self.orbit_speed_lbl.setText(f"{self.orbit_speed_slider.value()}%")
        self.orbit_params_changed.emit(direction, pct)

    def _select_flight_profile(self, profile: str) -> None:
        self.prof_cinematic_btn.setChecked(profile == "CINEMATIC")
        self.prof_balanced_btn.setChecked(profile == "BALANCED")
        self.prof_dynamic_btn.setChecked(profile == "DYNAMIC")
        self.profile_desc_lbl.setText(self._PROFILE_DESC.get(profile, ""))
        self.flight_profile_changed.emit(profile)

    def _on_distance_changed(self, value: int) -> None:
        self.distance_lbl.setText(self._format_distance_label(value))
        self.follow_distance_changed.emit(value)

    def _on_speed_changed(self, value: int) -> None:
        self.speed_lbl.setText(f"%{value}")
        self.max_speed_changed.emit(value)

    def _on_rth_toggled(self, checked: bool) -> None:
        self.rth_toggle_btn.setText(
            "Hibrit RTH Aktif: AÇIK" if checked else "Hibrit RTH Aktif: KAPALI"
        )
        self.rth_enabled_changed.emit(checked)

    def _on_pilot_capture_toggled(self, checked: bool) -> None:
        self.pilot_capture_mode_changed.emit(checked)

    def set_pilot_capture_mode(self, active: bool) -> None:
        self.pilot_capture_btn.blockSignals(True)
        self.pilot_capture_btn.setChecked(active)
        self.pilot_capture_btn.blockSignals(False)

    def set_pilot_profile_locked(self, locked: bool) -> None:
        self.pilot_reset_btn.setEnabled(locked)

    def set_pilot_colors(self, colors, locked: bool = True) -> None:
        if not locked:
            self.pilot_colors_lbl.setText("Pilot profili kaydedilmedi")
            return
        palette = {"Siyah": "#333333", "Beyaz": "#ffffff", "Gri": "#999999", "Kırmızı": "#ef4444", "Turuncu": "#f97316", "Sarı": "#eab308", "Yeşil": "#22c55e", "Camgöbeği": "#06b6d4", "Mavi": "#3b82f6", "Mor": "#a855f7", "Pembe": "#ec4899", "Diğer": "#a1a1aa"}
        items = [f'<span style="color:{palette.get(name, "#a1a1aa")}">●</span> {name} %{percent:.1f}' for name, percent in colors]
        summary = " · ".join(items) if items else "Renk bilgisi kullanılamıyor"
        self.pilot_colors_lbl.setText("Kayıtlı pilotun görüntüsündeki renkler:<br>" + summary + "<br>Kıyafet, cilt ve arka planı içerebilir.")

    def set_rth_ready(self, ready: bool) -> None:
        self.rth_start_btn.setEnabled(bool(ready))

    def set_rth_enabled(self, enabled: bool) -> None:
        self.rth_toggle_btn.blockSignals(True)
        self.rth_toggle_btn.setChecked(bool(enabled))
        self.rth_toggle_btn.setText(
            "Hibrit RTH Aktif: AÇIK" if enabled else "Hibrit RTH Aktif: KAPALI"
        )
        self.rth_toggle_btn.blockSignals(False)

    def set_rth_key_label(self, key_str: str) -> None:
        self._rth_key_str = key_str or "R"
        self.set_rth_active(self.rth_start_btn.text().startswith("RTH İptal"))

    def set_rth_active(self, active: bool) -> None:
        k_lbl = getattr(self, "_rth_key_str", "R")
        if active:
            self.rth_start_btn.setText(f"RTH İptal ({k_lbl})")
            self.rth_start_btn.setStyleSheet(
                "background: #FF453A; color: #FFFFFF; border: none; border-radius: 7px; "
                "padding: 8px 12px; font-size: 12px; font-weight: 600;"
            )
        else:
            self.rth_start_btn.setText(f"RTH Başlat ({k_lbl})")
            self.rth_start_btn.setStyleSheet("")
